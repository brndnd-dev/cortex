"""Tests for candidate feature construction."""

from __future__ import annotations

import math

import numpy as np
import pytest

from cortex.ml.features import FEATURE_NAMES, build_candidates
from cortex.retrieval.preprocessing import Tokenizer

DOC_IDS = ["d0", "d1", "d2", "d3"]
DOC_TEXTS = ["rna function", "bone marrow", "rna sequencing", "birth weight"]


def make_set(depth: int = 3):
    tok = Tokenizer()
    scores = {
        "bm25": np.array([[4.0, 0.0, 2.0, 1.0], [0.0, 3.0, 0.0, 1.0]]),
        "tfidf": np.array([[0.8, 0.1, 0.4, 0.2], [0.1, 0.9, 0.0, 0.3]]),
        "dense": np.array([[0.7, 0.2, 0.6, 0.1], [0.2, 0.8, 0.3, 0.5]]),
    }
    ranks = {m: np.argsort(np.argsort(-s, axis=1), axis=1) + 1 for m, s in scores.items()}
    rrf_scores = sum(1.0 / (60 + r) for r in ranks.values())
    rrf_ranks = np.argsort(np.argsort(-rrf_scores, axis=1), axis=1) + 1
    tokens = [tok(t) for t in DOC_TEXTS]
    return build_candidates(
        split="test",
        query_ids=["q0", "q1"],
        query_texts=["RNA function", "bone weight"],
        scores=scores,
        ranks=ranks,
        rrf_scores=rrf_scores,
        rrf_ranks=rrf_ranks,
        document_ids=DOC_IDS,
        doc_tokens=[set(t) for t in tokens],
        doc_lengths=np.array([len(t) for t in tokens]),
        tokenizer=tok,
        qrels={"q0": {"d0": 1, "d3": 1}, "q1": {"d2": 1}},
        depth=depth,
    ), scores


def col(cands, name: str) -> np.ndarray:
    return cands.X[:, FEATURE_NAMES.index(name)]


def test_candidates_follow_rrf_order_and_labels() -> None:
    cands, _ = make_set()
    assert cands.X.shape == (6, len(FEATURE_NAMES))
    assert list(cands.row_doc[:3]) == ["d0", "d2", "d3"]
    # q1: d0 and d2 tie at BM25 0; d0 wins on TF-IDF, d2 on dense; RRF ranks d0 ahead (3+3+4 vs 4+4+3).
    assert list(cands.row_doc[3:]) == ["d1", "d3", "d0"]
    assert cands.y.tolist() == [1, 0, 1, 0, 0, 0]  # q1's relevant d2 is outside its top 3
    assert cands.rrf_rank.tolist() == [1, 2, 3, 1, 2, 3]
    assert cands.rows_for([1]).tolist() == [3, 4, 5]


def test_feature_values() -> None:
    cands, scores = make_set()
    np.testing.assert_allclose(col(cands, "bm25_score")[:3], [4.0, 2.0, 1.0])
    np.testing.assert_allclose(col(cands, "bm25_max_norm")[:3], [1.0, 0.5, 0.25])
    s = np.array([4.0, 2.0, 1.0])
    np.testing.assert_allclose(col(cands, "bm25_zscore")[:3], (s - s.mean()) / s.std())
    np.testing.assert_allclose(col(cands, "bm25_log_rank")[:3], np.log1p([1, 2, 3]))
    np.testing.assert_allclose(col(cands, "term_overlap")[:3], [1.0, 0.5, 0.0])  # {rna, function}
    np.testing.assert_allclose(col(cands, "query_length"), 2.0)
    np.testing.assert_allclose(col(cands, "doc_log_length"), math.log1p(2))
    # q1 bm25 candidate scores are [3, 1, 0]; z-score uses the candidate list only.
    np.testing.assert_allclose(col(cands, "bm25_max_norm")[3:], [1.0, 1 / 3, 0.0])


def test_zero_max_and_constant_scores_are_safe() -> None:
    cands, _ = make_set(depth=2)
    assert np.isfinite(cands.X).all()


def test_coverage() -> None:
    cands, _ = make_set(depth=2)  # q0 keeps d0 (relevant) but loses d3; q1 loses d2
    cov = cands.coverage()
    assert cov["queries_with_positive_candidate"] == 1
    assert cov["queries_without_positive_candidate"] == 1
    assert cov["candidate_recall"] == pytest.approx(1 / 3, abs=1e-4)


def test_select_restricts_columns() -> None:
    cands, _ = make_set()
    sub = cands.select(["bm25_max_norm", "term_overlap"])
    assert sub.X.shape == (6, 2) and sub.feature_names == ["bm25_max_norm", "term_overlap"]
    np.testing.assert_array_equal(sub.X[:, 1], col(cands, "term_overlap"))
    assert sub.y is cands.y and cands.X.shape[1] == len(FEATURE_NAMES)
    with pytest.raises(ValueError):
        cands.select(["nope"])
    with pytest.raises(ValueError):
        cands.select([])


def test_resolve_feature_set() -> None:
    from cortex.ml.features import DEFAULT_FEATURE_SET, FEATURE_SETS, resolve_feature_set

    assert resolve_feature_set(None) == (DEFAULT_FEATURE_SET, FEATURE_SETS[DEFAULT_FEATURE_SET])
    label, feats = resolve_feature_set("query_relative")
    assert label == "query_relative" and "doc_log_length" not in feats and len(feats) == 11
    assert resolve_feature_set(["term_overlap"]) == ("custom", ["term_overlap"])
    with pytest.raises(ValueError):
        resolve_feature_set("nope")
    with pytest.raises(ValueError):
        resolve_feature_set(["nope"])
