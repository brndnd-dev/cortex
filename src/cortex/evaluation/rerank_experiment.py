"""Phase 3 experiment: supervised reranking of RRF candidates on SciFact.

Steps:

1. Fit BM25, TF-IDF, dense, and RRF; score the full corpus for train and test queries.
2. Build features for the top-100 RRF candidates of every query.
3. Select hyperparameters for each model by query-grouped CV on the training split (NDCG@10).
4. Refit the selected models on all sampled training rows.
5. Evaluate once on the official test split: overall, by seen/unseen subgroup, and
   with paired significance tests against RRF.

Usage::

    python -m cortex.evaluation.rerank_experiment [--config configs/scifact.toml]
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.inspection import permutation_importance

from cortex.config.settings import load_config, resolve_path
from cortex.core.provenance import package_versions
from cortex.core.retrievers import build_retrievers, build_rrf, fit_retrievers, score_split, top_k_run
from cortex.data.beir_scifact import MANIFEST_FILE, ScifactDataset, load_processed
from cortex.evaluation.benchmark import METHOD_LABELS
from cortex.evaluation.metrics import evaluate_run
from cortex.evaluation.significance import paired_comparison
from cortex.ml.features import (
    FEATURE_SCHEMA_VERSION,
    RETRIEVERS,
    CandidateSet,
    build_candidates,
    resolve_feature_set,
)
from cortex.ml.registry import save_model
from cortex.ml.training import (
    MODEL_LABELS,
    cross_validate,
    document_groups,
    fit_final,
    group_summary,
    model_scores,
    param_grid,
    rerank_run,
    sample_training_rows,
    select_best,
)
from cortex.retrieval.base import BaseRetriever
from cortex.retrieval.dense import Encoder
from cortex.retrieval.fusion import RRFRetriever
from cortex.retrieval.preprocessing import Tokenizer, document_text

logger = logging.getLogger(__name__)

LABELS = METHOD_LABELS | MODEL_LABELS
DEFAULT_METRICS = ["ndcg@10", "precision@5", "recall@100", "mrr@10"]


def cv_description(grouping: str, n_splits: int, seed: int) -> str:
    if grouping == "document":
        return (
            f"{n_splits}-fold CV over training queries, grouped so queries sharing a relevant "
            f"document stay together (seed {seed})"
        )
    return f"{n_splits}-fold KFold over training query IDs (shuffled, seed {seed})"


def cv_groups(cands: CandidateSet, qrels: Mapping[str, Mapping[str, int]], grouping: str) -> np.ndarray:
    """Group labels used for CV (one per query; singletons for query grouping)."""
    if grouping == "document":
        return document_groups(cands.query_ids, qrels)
    return np.arange(len(cands.query_ids))


def _seen_unseen(
    test_qrels: Mapping[str, Mapping[str, int]], train_qrels: Mapping[str, Mapping[str, int]]
) -> dict[str, list[str]]:
    """Split test queries by whether all their relevant documents are relevant for some training query."""
    train_docs = {d for docs in train_qrels.values() for d, r in docs.items() if r > 0}
    seen: list[str] = []
    unseen: list[str] = []
    for qid, docs in test_qrels.items():
        relevant = {d for d, r in docs.items() if r > 0}
        (seen if relevant and relevant <= train_docs else unseen).append(qid)
    return {"seen": seen, "unseen": unseen}


def _feature_importance(
    models: Mapping[str, Any], cands: CandidateSet, rows: np.ndarray, seed: int
) -> dict[str, list[dict[str, float | str]]]:
    """LR standardized coefficients and permutation importance (average precision) on training rows."""
    out: dict[str, list[dict[str, float | str]]] = {}
    X, y = cands.X[rows], cands.y[rows]
    for name, model in models.items():
        perm = permutation_importance(
            model, X, y, scoring="average_precision", n_repeats=5, random_state=seed, n_jobs=1
        )
        coefs = model[-1].coef_[0] if name == "logistic_regression" else None
        records: list[dict[str, float | str]] = []
        for j, feature in enumerate(cands.feature_names):
            rec: dict[str, float | str] = {
                "feature": feature,
                "permutation_importance": float(perm.importances_mean[j]),
                "permutation_std": float(perm.importances_std[j]),
            }
            if coefs is not None:
                rec["standardized_coefficient"] = float(coefs[j])
            records.append(rec)
        out[name] = sorted(records, key=lambda r: -float(r["permutation_importance"]))
    return out


@dataclass
class PreparedCandidates:
    """Everything the experiments need after retrieval and feature building."""

    dataset: ScifactDataset
    train: CandidateSet
    test: CandidateSet
    baseline_runs: dict[str, dict[str, list[str]]]
    retrievers: dict[str, BaseRetriever]
    rrf: RRFRetriever
    split_train: str
    split_test: str
    archive_sha256: str | None
    dataset_counts: dict[str, Any] | None


def prepare_candidates(config: dict[str, Any], *, encoder: Encoder | None = None) -> PreparedCandidates:
    """Fit retrievers, score train and test queries, and build top-k RRF candidate features."""
    processed_dir = resolve_path(config, config["paths"]["processed_dir"])
    dataset = load_processed(processed_dir)
    documents = list(dataset.documents.values())
    pre = config.get("preprocessing", {})
    fields = tuple(pre.get("document_fields", ["title", "text"]))
    tokenizer = Tokenizer.from_config(pre)
    depth = int(config.get("retrieval", {}).get("top_k", 100))
    split_train = config["dataset"].get("split_train", "train")
    split_test = config["dataset"].get("split_test", "test")

    retrievers = build_retrievers(config, encoder=encoder, cache_dir=processed_dir / "dense")
    fit_retrievers(retrievers, documents)
    rrf = build_rrf(config, retrievers, documents)
    doc_token_lists = [tokenizer(document_text(d, fields)) for d in documents]
    doc_tokens = [set(t) for t in doc_token_lists]
    doc_lengths = np.array([len(t) for t in doc_token_lists])

    cands: dict[str, CandidateSet] = {}
    baseline_runs: dict[str, dict[str, list[str]]] = {}
    for split in (split_train, split_test):
        qids, scores, _ = score_split(dataset, split, retrievers, rrf)
        cands[split] = build_candidates(
            split=split,
            query_ids=qids,
            query_texts=[dataset.queries[split][q].text for q in qids],
            scores=scores,
            ranks={m: rrf.ranks(scores[m]) for m in RETRIEVERS},
            rrf_scores=scores["rrf"],
            rrf_ranks=rrf.ranks(scores["rrf"]),
            document_ids=rrf.document_ids,
            doc_tokens=doc_tokens,
            doc_lengths=doc_lengths,
            tokenizer=tokenizer,
            qrels=dataset.qrels[split],
            depth=depth,
        )
        if split == split_test:
            baseline_runs = {m: top_k_run(qids, scores[m], rrf, depth) for m in (*RETRIEVERS, "rrf")}
        del scores
    logger.info("Train candidates: %s", cands[split_train].coverage())
    manifest = json.loads((processed_dir / MANIFEST_FILE).read_text(encoding="utf-8"))
    return PreparedCandidates(
        dataset=dataset,
        train=cands[split_train],
        test=cands[split_test],
        baseline_runs=baseline_runs,
        retrievers=retrievers,
        rrf=rrf,
        split_train=split_train,
        split_test=split_test,
        archive_sha256=manifest.get("archive", {}).get("sha256"),
        dataset_counts=manifest.get("counts"),
    )


def run_reranking(
    config: dict[str, Any],
    *,
    encoder: Encoder | None = None,
    save: bool = True,
    run_id: str | None = None,
    prepared: PreparedCandidates | None = None,
) -> dict[str, Any]:
    started = time.perf_counter()
    ranking_cfg = config.get("ranking", {})
    model_names = list(ranking_cfg.get("models", ["logistic_regression", "hist_gradient_boosting"]))
    n_neg = int(ranking_cfg.get("negative_samples_per_query", 20))
    n_splits = int(ranking_cfg.get("cv_folds", 5))
    selection_metric = str(ranking_cfg.get("selection_metric", "ndcg@10"))
    metrics = list(config.get("evaluation", {}).get("metrics", DEFAULT_METRICS))
    depth = int(config.get("retrieval", {}).get("top_k", 100))
    seed = int(config.get("experiment", {}).get("random_seed", 42))
    grouping = str(ranking_cfg.get("cv_grouping", "document"))
    feature_set, features = resolve_feature_set(ranking_cfg.get("feature_set"))

    # 1-2. Retrieval, candidates and features ---------------------------------------------
    prep = prepared or prepare_candidates(config, encoder=encoder)
    dataset, retrievers, rrf = prep.dataset, prep.retrievers, prep.rrf
    split_train, split_test = prep.split_train, prep.split_test
    train_c, test_c = prep.train.select(features), prep.test.select(features)
    baseline_runs = prep.baseline_runs

    # 3-4. Model selection on the training split only ---------------------------------------------
    cv_records: dict[str, list[dict[str, Any]]] = {}
    best: dict[str, dict[str, Any]] = {}
    models: dict[str, Any] = {}
    for name in model_names:
        grid = param_grid(name, ranking_cfg)
        cv_records[name] = cross_validate(
            train_c,
            dataset.qrels[split_train],
            name,
            grid,
            n_splits=n_splits,
            negatives_per_query=n_neg,
            seed=seed,
            metric=selection_metric,
            grouping=grouping,
        )
        best[name] = select_best(cv_records[name])
        models[name] = fit_final(train_c, name, best[name]["params"], negatives_per_query=n_neg, seed=seed)
    sampled_rows = sample_training_rows(train_c, n_neg, seed)

    # 5. Single evaluation on the official test split ---------------------------------------------
    runs = dict(baseline_runs)
    for name, model in models.items():
        runs[name] = rerank_run(test_c, model_scores(model, test_c.X))
    test_qrels = dataset.qrels[split_test]
    per_query: dict[str, dict[str, dict[str, float]]] = {}
    overall: dict[str, dict[str, float]] = {}
    for method, run in runs.items():
        per_query[method], means = evaluate_run(run, test_qrels, metrics)
        overall[method] = {m: round(v, 4) for m, v in means.items()}

    groups = _seen_unseen(test_qrels, dataset.qrels[split_train])
    subgroups: dict[str, dict[str, Any]] = {}
    for group, qids in groups.items():
        subgroups[group] = {"n_queries": len(qids), "metrics": {}}
        for method in runs:
            subgroups[group]["metrics"][method] = {
                m: round(float(np.mean([per_query[method][q][m] for q in qids])), 4) if qids else None
                for m in metrics
            }

    for group, qids in groups.items():
        subgroups[group]["significance"] = {
            name: paired_comparison(
                [per_query[name][q][selection_metric] for q in qids],
                [per_query["rrf"][q][selection_metric] for q in qids],
                seed=seed,
            )
            for name in models
            if qids
        }

    significance: dict[str, dict[str, Any]] = {}
    test_qids = list(test_qrels)
    for name in models:
        significance[name] = {}
        for m in (selection_metric, "mrr@10"):
            if m not in metrics:
                continue
            significance[name][m] = paired_comparison(
                [per_query[name][q][m] for q in test_qids],
                [per_query["rrf"][q][m] for q in test_qids],
                seed=seed,
            )

    importance = _feature_importance(models, train_c, sampled_rows, seed)
    run_config: dict[str, Any] = {
        "stage": "phase3_reranking",
        "dataset": {
            "name": config["dataset"].get("name", "scifact"),
            "archive_sha256": prep.archive_sha256,
            "counts": prep.dataset_counts,
        },
        "splits": {"train": split_train, "test": split_test},
        "candidate_generation": {"method": "rrf", "depth": depth, "rrf": rrf.describe()},
        "retrievers": {n: r.describe() for n, r in retrievers.items()},
        "features": train_c.feature_names,
        "feature_set": feature_set,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "training": {
            "negatives_per_query": n_neg,
            "class_weight": "balanced",
            "cv": cv_description(grouping, n_splits, seed),
            "cv_groups": group_summary(cv_groups(train_c, dataset.qrels[split_train], grouping)),
            "selection_metric": selection_metric,
            "protocol": "fit on sampled rows; rerank full candidate lists of held-out queries",
            "training_rows": int(len(sampled_rows)),
            "training_positive_rows": int(train_c.y[sampled_rows].sum()),
        },
        "selected": {n: b["params"] for n, b in best.items()},
        "random_seed": seed,
        "software": package_versions(),
        "created_at": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "runtime_seconds": None,
    }
    results: dict[str, Any] = {
        "config": run_config,
        "coverage": {"train": train_c.coverage(), "test": test_c.coverage()},
        "cv": cv_records,
        "best": best,
        "test": {"overall": overall, "subgroups": subgroups, "significance": significance},
        "feature_importance": importance,
        "per_query": per_query,
        "metrics": metrics,
    }
    run_config["runtime_seconds"] = round(time.perf_counter() - started, 1)

    if save:
        run_id = run_id or datetime.now().strftime("%Y%m%d-%H%M%S") + "_phase3_reranking"
        out = resolve_path(config, config["paths"].get("results_dir", "experiments/results/scifact")) / run_id
        model_dir = resolve_path(config, config["paths"].get("models_dir", "models/scifact")) / run_id
        for name, model in models.items():
            save_model(
                model,
                {
                    "model": name,
                    "params": best[name]["params"],
                    "cv_mean": best[name]["mean"],
                    "cv_std": best[name]["std"],
                    "selection_metric": selection_metric,
                    "features": train_c.feature_names,
                    "feature_set": feature_set,
                    "feature_schema_version": FEATURE_SCHEMA_VERSION,
                    "cv_grouping": grouping,
                    "training_rows": int(len(sampled_rows)),
                    "random_seed": seed,
                    "run_id": run_id,
                    "dataset_archive_sha256": run_config["dataset"]["archive_sha256"],
                    "software": run_config["software"],
                },
                model_dir,
                name,
            )
        save_results(results, out)
        results["output_dir"] = str(out)
        results["model_dir"] = str(model_dir)
    return results


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #


def _fmt(v: float | None) -> str:
    return "—" if v is None else f"{v:.4f}"


def _table(rows: Mapping[str, Mapping[str, float | None]], metrics: Sequence[str]) -> list[str]:
    headers = [m.upper().replace("PRECISION", "P").replace("RECALL", "R") for m in metrics]
    lines = ["| Method | " + " | ".join(headers) + " |", "|---|" + "---:|" * len(metrics)]
    best: dict[str, float | None] = {}
    for m in metrics:
        present = [float(v) for row in rows.values() if (v := row[m]) is not None]
        best[m] = max(present) if present else None
    for method, values in rows.items():
        cells = [f"**{_fmt(values[m])}**" if values[m] == best[m] else _fmt(values[m]) for m in metrics]
        lines.append(f"| {LABELS.get(method, method)} | " + " | ".join(cells) + " |")
    return lines


def summary_markdown(results: dict[str, Any]) -> str:
    cfg, metrics = results["config"], results["metrics"]
    test = results["test"]
    sel = cfg["training"]["selection_metric"]
    lines = ["# Phase 3 reranking results — SciFact", ""]

    n_test = results["coverage"]["test"]["queries"]
    lines += [f"## Test split ({n_test} queries, evaluated once)", ""]
    lines += _table(test["overall"], metrics)
    lines += [
        "",
        "Rerankers reorder the same top-100 RRF candidates, so their R@100 equals RRF's by construction.",
        "",
        "## Paired comparison against RRF (test)",
        "",
        "| Model | Queries | Metric | Δ mean | 95% bootstrap CI | Wilcoxon p | wins / ties / losses |",
        "|---|---|---|---:|---|---:|---|",
    ]

    def sig_row(name: str, queries: str, metric: str, s: Mapping[str, Any]) -> str:
        return (
            f"| {LABELS.get(name, name)} | {queries} | {metric.upper()} | {s['mean_difference']:+.4f} | "
            f"[{s['ci95_low']:+.4f}, {s['ci95_high']:+.4f}] | {s['wilcoxon_p']:.3g} | "
            f"{s['wins']} / {s['ties']} / {s['losses']} |"
        )

    for name, by_metric in test["significance"].items():
        for m, s in by_metric.items():
            lines.append(sig_row(name, f"all ({s['n_queries']})", m, s))
        for group, data in test["subgroups"].items():
            if name in data.get("significance", {}):
                gs = data["significance"][name]
                lines.append(sig_row(name, f"{group} ({gs['n_queries']})", sel, gs))
    lines += ["", "## Seen vs. unseen relevant documents (test)", ""]
    lines.append(
        "*Seen*: every relevant document for the test query is also relevant to some training query."
    )
    lines.append("")
    for group, data in test["subgroups"].items():
        lines += [f"### {group.capitalize()} ({data['n_queries']} queries)", ""]
        keep = {k: v for k, v in data["metrics"].items() if k in ("bm25", "rrf", *results["best"].keys())}
        lines += _table(keep, metrics)
        lines.append("")

    lines += ["## Model selection (grouped CV on train only)", ""]
    lines += [
        f"| Model | Selected parameters | CV {sel.upper()} | RRF on same folds |",
        "|---|---|---:|---:|",
    ]
    for name, b in results["best"].items():
        params = ", ".join(f"{k}={v}" for k, v in b["params"].items())
        lines.append(
            f"| {LABELS.get(name, name)} | {params} | {b['mean']:.4f} ± {b['std']:.4f} "
            f"| {b['rrf_mean']:.4f} |"
        )
    lines += ["", "## Top features (permutation importance on training rows)", ""]
    for name, records in results["feature_importance"].items():
        top = ", ".join(f"`{r['feature']}` ({float(r['permutation_importance']):.3f})" for r in records[:5])
        lines.append(f"- {LABELS.get(name, name)}: {top}")
    cov_tr, cov_te = results["coverage"]["train"], results["coverage"]["test"]
    lines += [
        "",
        "## Notes",
        "",
        f"- Candidate recall@{cfg['candidate_generation']['depth']} (relevant documents found / all "
        f"relevant, pooled over queries; R@100 in the tables is averaged per query): "
        f"train {cov_tr['candidate_recall']}, "
        f"test {cov_te['candidate_recall']}. Train queries with no relevant candidate: "
        f"{cov_tr['queries_without_positive_candidate']} of {cov_tr['queries']} (they add no positive rows).",
        f"- Training rows: {cfg['training']['training_rows']} "
        f"({cfg['training']['training_positive_rows']} positive), up to "
        f"{cfg['training']['negatives_per_query']} presumed negatives per query, class_weight=balanced.",
        f"- Feature set: `{cfg['feature_set']}` ({len(cfg['features'])} features, schema "
        f"v{cfg['feature_schema_version']}).",
        f"- CV: {cfg['training']['cv']}; {cfg['training']['protocol']}.",
        f"- Runtime: {cfg['runtime_seconds']} s.",
        "",
    ]
    return "\n".join(lines)


def save_results(results: dict[str, Any], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)

    def dump(name: str, obj: Any) -> None:
        text = json.dumps(obj, indent=2, default=str) + "\n"
        (out / name).write_text(text, encoding="utf-8", newline="\n")

    dump("metrics.json", {k: results[k] for k in ("test", "coverage", "best")})
    dump("config.json", results["config"])
    dump("cv_results.json", results["cv"])
    dump("feature_importance.json", results["feature_importance"])
    metrics = results["metrics"]
    with (out / "per_query_results.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(["method", "query_id", *metrics])
        for method, by_query in results["per_query"].items():
            for qid, values in by_query.items():
                writer.writerow([method, qid, *(f"{values[m]:.6f}" for m in metrics)])
    (out / "summary.md").write_text(summary_markdown(results), encoding="utf-8", newline="\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 3: supervised reranking of RRF candidates.")
    parser.add_argument("--config", default=None)
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    results = run_reranking(load_config(args.config), save=not args.no_save)
    print(summary_markdown(results))
    if "output_dir" in results:
        print(f"Saved results to {results['output_dir']}\nSaved models to {results['model_dir']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
