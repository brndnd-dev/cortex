"""Training and query-grouped cross-validation for pointwise rerankers.

Protocol (spec section 7.3):

1. Fit on sampled rows (all positives + up to N presumed negatives per query).
2. Score *all* candidates of each held-out query and sort by model score.
3. Compute per-query metrics and macro-average them.

Folds are split by query, so no query contributes rows to both sides.
"""

from __future__ import annotations

import itertools
import logging
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from cortex.evaluation.metrics import evaluate_run
from cortex.ml.features import CandidateSet

logger = logging.getLogger(__name__)

MODEL_NAMES = ("logistic_regression", "hist_gradient_boosting")
MODEL_LABELS = {"logistic_regression": "RRF + LR", "hist_gradient_boosting": "RRF + HGB"}

DEFAULT_GRIDS: dict[str, dict[str, list[Any]]] = {
    "logistic_regression": {"C": [0.1, 1.0, 10.0]},
    "hist_gradient_boosting": {"learning_rate": [0.05, 0.1], "max_depth": [3, 0], "max_iter": [100, 300]},
}


def make_model(name: str, params: Mapping[str, Any], seed: int) -> Any:
    """Construct an unfitted model. Feature scaling lives inside the pipeline (fit on training rows only)."""
    if name == "logistic_regression":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(C=float(params.get("C", 1.0)), class_weight="balanced", max_iter=2000),
        )
    if name == "hist_gradient_boosting":
        depth = params.get("max_depth", 3)
        return HistGradientBoostingClassifier(
            learning_rate=float(params.get("learning_rate", 0.1)),
            max_depth=None if not depth else int(depth),  # 0 in TOML means unlimited
            max_iter=int(params.get("max_iter", 100)),
            class_weight="balanced",
            random_state=seed,
        )
    raise ValueError(f"Unknown model {name!r}; expected one of {MODEL_NAMES}")


def param_grid(name: str, ranking_cfg: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
    """Expand the config grid (``[ranking.<name>]``) into a list of parameter dicts."""
    grid = dict(DEFAULT_GRIDS[name])
    if ranking_cfg and isinstance(ranking_cfg.get(name), Mapping):
        grid.update({k: list(v) if isinstance(v, list) else [v] for k, v in ranking_cfg[name].items()})
    keys = sorted(grid)
    return [dict(zip(keys, values, strict=True)) for values in itertools.product(*(grid[k] for k in keys))]


def sample_training_rows(cands: CandidateSet, negatives_per_query: int, seed: int) -> np.ndarray:
    """All positive rows plus up to ``negatives_per_query`` random presumed negatives per query."""
    rng = np.random.default_rng(seed)
    selected: list[np.ndarray] = []
    for qi in range(len(cands.query_ids)):
        idx = np.arange(cands.offsets[qi], cands.offsets[qi + 1])
        labels = cands.y[idx]
        pos, neg = idx[labels == 1], idx[labels == 0]
        if len(neg) > negatives_per_query:
            neg = np.sort(rng.choice(neg, size=negatives_per_query, replace=False))
        selected += [pos, neg]
    return np.sort(np.concatenate(selected)) if selected else np.empty(0, dtype=np.int64)


def model_scores(model: Any, X: np.ndarray) -> np.ndarray:
    """Relevance scores (positive-class probability; a ranking score, not calibrated)."""
    return np.asarray(model.predict_proba(X)[:, 1], dtype=np.float64)


def rerank_run(
    cands: CandidateSet, scores: np.ndarray, query_indices: Sequence[int] | np.ndarray | None = None
) -> dict[str, list[str]]:
    """Sort each query's candidates by ``scores`` (descending); ties keep RRF order."""
    run: dict[str, list[str]] = {}
    indices = range(len(cands.query_ids)) if query_indices is None else query_indices
    for qi in indices:
        sl = cands.rows(qi)
        order = np.lexsort((cands.rrf_rank[sl], -scores[sl]))
        run[cands.query_ids[qi]] = list(cands.row_doc[sl][order])
    return run


def rrf_run(
    cands: CandidateSet, query_indices: Sequence[int] | np.ndarray | None = None
) -> dict[str, list[str]]:
    """The unmodified RRF ordering of the candidates."""
    return rerank_run(cands, np.zeros(cands.n_rows), query_indices)


CV_GROUPINGS = ("query", "document")


def document_groups(query_ids: Sequence[str], qrels: Mapping[str, Mapping[str, int]]) -> np.ndarray:
    """Group label per query: queries sharing any relevant document land in the same group.

    Connected components of the query-document relevance graph (union-find). Used so that
    cross-validation never puts a relevant document on both sides of a fold.
    """
    parent = list(range(len(query_ids)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    owner: dict[str, int] = {}
    for qi, qid in enumerate(query_ids):
        for doc, rel in qrels.get(qid, {}).items():
            if rel <= 0:
                continue
            if doc in owner:
                ra, rb = find(qi), find(owner[doc])
                if ra != rb:
                    parent[max(ra, rb)] = min(ra, rb)
            else:
                owner[doc] = qi
    roots = [find(i) for i in range(len(query_ids))]
    _, labels = np.unique(roots, return_inverse=True)
    return labels.astype(np.int64)


def query_folds(
    n_queries: int, n_splits: int, seed: int, groups: np.ndarray | None = None
) -> list[tuple[np.ndarray, np.ndarray]]:
    """K-fold split over query indices.

    ``groups=None``: shuffled KFold, each query its own group. With ``groups``, whole groups are
    shuffled, then assigned largest-first to the currently smallest fold, so folds stay balanced
    and no group is split.
    """
    if groups is None:
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
        return list(kf.split(np.arange(n_queries)))
    labels = np.asarray(groups)
    if labels.shape != (n_queries,):
        raise ValueError("groups must have one label per query")
    unique = np.unique(labels)
    if len(unique) < n_splits:
        raise ValueError(f"Only {len(unique)} groups for {n_splits} folds")
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(unique).tolist()
    sizes = {int(g): int((labels == g).sum()) for g in unique}
    order = sorted(shuffled, key=lambda g: -sizes[g])  # stable: shuffled order breaks size ties
    fold_of: dict[int, int] = {}
    fold_sizes = [0] * n_splits
    for g in order:
        target = min(range(n_splits), key=lambda f: (fold_sizes[f], f))
        fold_of[g] = target
        fold_sizes[target] += sizes[g]
    assignment = np.array([fold_of[int(g)] for g in labels])
    all_idx = np.arange(n_queries)
    return [(all_idx[assignment != f], all_idx[assignment == f]) for f in range(n_splits)]


def group_summary(groups: np.ndarray) -> dict[str, int]:
    _, counts = np.unique(groups, return_counts=True)
    return {
        "groups": int(len(counts)),
        "largest_group": int(counts.max()),
        "singletons": int((counts == 1).sum()),
    }


def cross_validate(
    cands: CandidateSet,
    qrels: Mapping[str, Mapping[str, int]],
    name: str,
    grid: Sequence[Mapping[str, Any]],
    *,
    n_splits: int = 5,
    negatives_per_query: int = 20,
    seed: int = 42,
    metric: str = "ndcg@10",
    grouping: str = "query",
) -> list[dict[str, Any]]:
    """Evaluate every grid point with grouped CV. Returns one record per grid point.

    ``grouping="query"`` keeps each query on one side; ``grouping="document"`` also keeps
    queries that share a relevant document together (see :func:`document_groups`). Each record
    also includes the RRF baseline on the same validation folds.
    """
    sampled = sample_training_rows(cands, negatives_per_query, seed)
    sampled_mask = np.zeros(cands.n_rows, dtype=bool)
    sampled_mask[sampled] = True
    if grouping not in CV_GROUPINGS:
        raise ValueError(f"Unknown CV grouping {grouping!r}; expected one of {CV_GROUPINGS}")
    groups = document_groups(cands.query_ids, qrels) if grouping == "document" else None
    folds = query_folds(len(cands.query_ids), n_splits, seed, groups)

    rrf_fold_scores = []
    for _, val_q in folds:
        val_qrels = {cands.query_ids[i]: qrels.get(cands.query_ids[i], {}) for i in val_q}
        rrf_fold_scores.append(evaluate_run(rrf_run(cands, val_q), val_qrels, [metric])[1][metric])

    records = []
    for params in grid:
        fold_scores = []
        for train_q, val_q in folds:
            train_rows = cands.rows_for(train_q)
            train_rows = train_rows[sampled_mask[train_rows]]
            model = make_model(name, params, seed).fit(cands.X[train_rows], cands.y[train_rows])
            val_rows = cands.rows_for(val_q)
            scores = np.zeros(cands.n_rows)
            scores[val_rows] = model_scores(model, cands.X[val_rows])
            val_qrels = {cands.query_ids[i]: qrels.get(cands.query_ids[i], {}) for i in val_q}
            fold_scores.append(evaluate_run(rerank_run(cands, scores, val_q), val_qrels, [metric])[1][metric])
        records.append(
            {
                "model": name,
                "params": dict(params),
                "metric": metric,
                "grouping": grouping,
                "fold_scores": [round(s, 6) for s in fold_scores],
                "mean": float(np.mean(fold_scores)),
                "std": float(np.std(fold_scores)),
                "rrf_fold_scores": [round(s, 6) for s in rrf_fold_scores],
                "rrf_mean": float(np.mean(rrf_fold_scores)),
            }
        )
        logger.info("CV %s %s: %s=%.4f ± %.4f", name, params, metric, records[-1]["mean"], records[-1]["std"])
    return records


def select_best(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Highest mean CV score; ties broken by lower std, then grid order."""
    best = max(enumerate(records), key=lambda ir: (ir[1]["mean"], -ir[1]["std"], -ir[0]))[1]
    return dict(best)


def fit_final(
    cands: CandidateSet, name: str, params: Mapping[str, Any], *, negatives_per_query: int, seed: int
) -> Pipeline | HistGradientBoostingClassifier:
    """Refit the selected configuration on all sampled training rows."""
    rows = sample_training_rows(cands, negatives_per_query, seed)
    model: Pipeline | HistGradientBoostingClassifier = make_model(name, params, seed)
    model.fit(cands.X[rows], cands.y[rows])
    return model
