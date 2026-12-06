"""Tests for sampling, grids, reranking order, CV, persistence, and significance."""

from __future__ import annotations

import numpy as np
import pytest

from cortex.evaluation.significance import paired_comparison
from cortex.ml.features import CandidateSet
from cortex.ml.registry import load_model, save_model
from cortex.ml.training import (
    cross_validate,
    make_model,
    param_grid,
    query_folds,
    rerank_run,
    sample_training_rows,
    select_best,
)


def synthetic_candidates(n_queries: int = 30, depth: int = 30, seed: int = 0) -> tuple[CandidateSet, dict]:
    """Two informative features (one noisy), positives often not at RRF rank 1."""
    rng = np.random.default_rng(seed)
    X, y, docs = [], [], []
    qrels = {}
    for q in range(n_queries):
        labels = np.zeros(depth, dtype=np.int8)
        pos = rng.choice(depth, size=rng.integers(1, 3), replace=False)
        labels[pos] = 1
        signal = labels * 2.0 + rng.normal(0, 0.5, depth)
        X.append(np.column_stack([signal, rng.normal(size=depth)]))
        y.append(labels)
        ids = [f"q{q}d{j}" for j in range(depth)]
        docs += ids
        qrels[f"q{q}"] = {ids[j]: 1 for j in pos}
    cands = CandidateSet(
        split="train",
        query_ids=[f"q{q}" for q in range(n_queries)],
        offsets=np.arange(0, n_queries * depth + 1, depth),
        row_query=np.repeat(np.arange(n_queries), depth),
        row_doc=np.array(docs, dtype=object),
        rrf_rank=np.tile(np.arange(1, depth + 1), n_queries),
        X=np.vstack(X),
        y=np.concatenate(y),
        feature_names=["signal", "noise"],
        relevant_per_query=np.array([len(v) for v in qrels.values()]),
    )
    return cands, qrels


def test_sampling_keeps_positives_and_caps_negatives() -> None:
    cands, _ = synthetic_candidates()
    rows = sample_training_rows(cands, negatives_per_query=5, seed=1)
    assert cands.y[rows].sum() == cands.y.sum()
    for qi in range(len(cands.query_ids)):
        q_rows = rows[(rows >= cands.offsets[qi]) & (rows < cands.offsets[qi + 1])]
        assert (cands.y[q_rows] == 0).sum() == 5
    np.testing.assert_array_equal(rows, sample_training_rows(cands, 5, seed=1))  # deterministic
    assert not np.array_equal(rows, sample_training_rows(cands, 5, seed=2))


def test_param_grid_expansion_and_config_override() -> None:
    assert param_grid("logistic_regression") == [{"C": 0.1}, {"C": 1.0}, {"C": 10.0}]
    assert len(param_grid("hist_gradient_boosting")) == 8
    override = {"hist_gradient_boosting": {"max_iter": [50], "max_depth": [0]}}
    grid = param_grid("hist_gradient_boosting", override)
    assert {g["max_iter"] for g in grid} == {50} and {g["max_depth"] for g in grid} == {0}
    assert make_model("hist_gradient_boosting", {"max_depth": 0}, seed=0).max_depth is None
    with pytest.raises(ValueError):
        make_model("svm", {}, seed=0)


def test_rerank_run_orders_by_score_with_rrf_tiebreak() -> None:
    cands, _ = synthetic_candidates(n_queries=1, depth=4)
    scores = np.array([0.1, 0.9, 0.9, 0.5])
    assert rerank_run(cands, scores)["q0"] == ["q0d1", "q0d2", "q0d3", "q0d0"]


def test_query_folds_are_disjoint_and_complete() -> None:
    folds = query_folds(23, 5, seed=0)
    val = np.concatenate([v for _, v in folds])
    assert sorted(val.tolist()) == list(range(23))
    for train, v in folds:
        assert set(train).isdisjoint(v)


def test_cross_validation_learns_signal() -> None:
    cands, qrels = synthetic_candidates(n_queries=40)
    records = cross_validate(
        cands, qrels, "logistic_regression", [{"C": 1.0}], n_splits=4, negatives_per_query=10
    )
    rec = records[0]
    assert len(rec["fold_scores"]) == 4
    assert rec["mean"] > rec["rrf_mean"] + 0.2  # informative feature beats the arbitrary RRF order
    assert select_best([{"mean": 0.5, "std": 0.1}, {"mean": 0.5, "std": 0.05}])["std"] == 0.05


def test_model_save_and_load(tmp_path) -> None:
    cands, _ = synthetic_candidates(n_queries=5)
    model = make_model("logistic_regression", {"C": 1.0}, seed=0).fit(cands.X, cands.y)
    save_model(model, {"model": "logistic_regression"}, tmp_path, "lr")
    loaded, meta = load_model(tmp_path, "lr")
    assert meta["model"] == "logistic_regression"
    np.testing.assert_allclose(loaded.predict_proba(cands.X), model.predict_proba(cands.X))


def test_paired_comparison() -> None:
    a = [0.5, 0.7, 0.9, 0.4, 0.8, 0.6]
    b = [0.4, 0.7, 0.6, 0.3, 0.5, 0.5]
    res = paired_comparison(a, b, seed=0)
    assert res["mean_difference"] == pytest.approx(np.mean(np.subtract(a, b)))
    assert res["ci95_low"] <= res["mean_difference"] <= res["ci95_high"]
    assert (res["wins"], res["ties"], res["losses"]) == (5, 1, 0)
    assert paired_comparison([0.5, 0.5], [0.5, 0.5])["wilcoxon_p"] == 1.0
    with pytest.raises(ValueError):
        paired_comparison([1.0], [1.0, 2.0])


def test_document_groups_join_queries_sharing_relevant_docs() -> None:
    from cortex.ml.training import document_groups, group_summary

    qids = ["a", "b", "c", "d", "e"]
    qrels = {"a": {"d1": 1}, "b": {"d1": 1, "d2": 1}, "c": {"d2": 1}, "d": {"d9": 1}, "e": {"d1": 0}}
    groups = document_groups(qids, qrels)
    assert groups[0] == groups[1] == groups[2]  # a-b share d1, b-c share d2 (transitive)
    assert len({groups[0], groups[3], groups[4]}) == 3  # relevance 0 does not link e
    assert group_summary(groups) == {"groups": 3, "largest_group": 3, "singletons": 2}


def test_grouped_folds_keep_groups_whole_and_balanced() -> None:
    groups = np.array([0, 0, 0, 1, 2, 3, 4, 5, 5, 6, 7, 8])
    folds = query_folds(len(groups), 3, seed=0, groups=groups)
    val = np.concatenate([v for _, v in folds])
    assert sorted(val.tolist()) == list(range(len(groups)))
    for train, v in folds:
        assert set(groups[train]).isdisjoint(groups[v])
    assert max(len(v) for _, v in folds) - min(len(v) for _, v in folds) <= 1
    with pytest.raises(ValueError):
        query_folds(3, 5, seed=0, groups=np.array([0, 0, 1]))


def test_cross_validation_document_grouping() -> None:
    cands, qrels = synthetic_candidates(n_queries=40)
    grid = [{"C": 1.0}]
    rec = cross_validate(cands, qrels, "logistic_regression", grid, n_splits=4, grouping="document")[0]
    assert rec["grouping"] == "document" and len(rec["fold_scores"]) == 4
    with pytest.raises(ValueError):
        cross_validate(cands, qrels, "logistic_regression", [{"C": 1.0}], grouping="random")


def test_load_reranker_checks_feature_schema(tmp_path) -> None:
    from cortex.ml.features import FEATURE_SCHEMA_VERSION
    from cortex.ml.registry import IncompatibleModelError, load_reranker

    cands, _ = synthetic_candidates(n_queries=5)
    model = make_model("logistic_regression", {"C": 1.0}, seed=0).fit(cands.X, cands.y)
    ok = {"features": ["bm25_max_norm", "term_overlap"], "feature_schema_version": FEATURE_SCHEMA_VERSION}
    save_model(model, ok, tmp_path, "good")
    assert load_reranker(tmp_path, "good")[1]["features"] == ok["features"]
    save_model(model, ok | {"feature_schema_version": FEATURE_SCHEMA_VERSION + 1}, tmp_path, "old")
    with pytest.raises(IncompatibleModelError):
        load_reranker(tmp_path, "old")
    save_model(model, ok | {"features": ["signal"]}, tmp_path, "alien")
    with pytest.raises(IncompatibleModelError):
        load_reranker(tmp_path, "alien")
