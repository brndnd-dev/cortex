"""Metric tests against hand-computed values."""

from __future__ import annotations

import math

import pytest

from cortex.evaluation.metrics import (
    evaluate_run,
    mrr_at_k,
    ndcg_at_k,
    parse_metric,
    precision_at_k,
    recall_at_k,
)

RANKED = ["d1", "d2", "d3", "d4", "d5"]
QRELS = {"d2": 1, "d4": 1, "d9": 1}  # d9 is relevant but never retrieved


def test_ndcg_hand_computed() -> None:
    dcg = 1 / math.log2(3) + 1 / math.log2(5)
    idcg = 1 + 1 / math.log2(3) + 1 / math.log2(4)
    assert ndcg_at_k(RANKED, QRELS, 5) == pytest.approx(dcg / idcg)
    assert ndcg_at_k(RANKED, QRELS, 5) == pytest.approx(0.498189, abs=1e-6)
    assert ndcg_at_k(RANKED, QRELS, 1) == 0.0


def test_ndcg_graded_and_perfect() -> None:
    graded = {"a": 2, "b": 1}
    expected = (1 + 2 / math.log2(3)) / (2 + 1 / math.log2(3))
    assert ndcg_at_k(["b", "a"], graded, 10) == pytest.approx(expected)
    assert ndcg_at_k(["a", "b", "x"], graded, 10) == pytest.approx(1.0)


def test_precision_recall_mrr() -> None:
    assert precision_at_k(RANKED, QRELS, 5) == pytest.approx(0.4)
    assert precision_at_k(RANKED, QRELS, 2) == pytest.approx(0.5)
    assert precision_at_k(RANKED, QRELS, 10) == pytest.approx(0.2)  # divides by k, not list length
    assert recall_at_k(RANKED, QRELS, 5) == pytest.approx(2 / 3)
    assert recall_at_k(RANKED, QRELS, 100) == pytest.approx(2 / 3)
    assert mrr_at_k(RANKED, QRELS, 10) == pytest.approx(0.5)
    assert mrr_at_k(RANKED, QRELS, 1) == 0.0


def test_non_positive_judgments_are_not_relevant() -> None:
    qrels = {"d1": 0, "d2": -1}
    assert ndcg_at_k(RANKED, qrels, 10) == 0.0
    assert recall_at_k(RANKED, qrels, 10) == 0.0
    assert mrr_at_k(RANKED, qrels, 10) == 0.0
    assert precision_at_k(RANKED, qrels, 5) == 0.0


def test_evaluate_run_macro_average_and_missing_queries() -> None:
    run = {"q1": ["a", "b"], "q2": ["c"]}
    qrels = {"q1": {"a": 1}, "q2": {"x": 1}, "q3": {"y": 1}}  # q3 missing from run -> zeros
    per_query, means = evaluate_run(run, qrels, ["mrr@10", "recall@100"])
    assert per_query["q1"] == {"mrr@10": 1.0, "recall@100": 1.0}
    assert per_query["q3"] == {"mrr@10": 0.0, "recall@100": 0.0}
    assert means["mrr@10"] == pytest.approx(1 / 3)


@pytest.mark.parametrize("spec", ["ndcg", "ndcg@0", "map@10", "ndcg@x"])
def test_parse_metric_rejects_invalid(spec: str) -> None:
    with pytest.raises(ValueError):
        parse_metric(spec)


def test_parse_metric() -> None:
    assert parse_metric("NDCG@10") == ("ndcg", 10)
