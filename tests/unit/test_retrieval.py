"""Tests for retrievers, deterministic ranking, and RRF."""

from __future__ import annotations

import math
import random

import numpy as np
import pytest

from cortex.data.schemas import Document
from cortex.retrieval.base import ranks_from_scores, sort_indices, tie_break_keys
from cortex.retrieval.bm25 import BM25Retriever
from cortex.retrieval.dense import DenseRetriever
from cortex.retrieval.fusion import RRFRetriever, rrf_scores
from cortex.retrieval.preprocessing import Tokenizer
from cortex.retrieval.tfidf import TfidfRetriever


def make_docs(texts: dict[str, str]) -> list[Document]:
    return [Document(i, "", t, "test", "test") for i, t in texts.items()]


DOCS = make_docs(
    {
        "d1": "neuronal rna function in the brain",
        "d2": "myelodysplastic syndromes and bone marrow",
        "d3": "rna rna rna sequencing methods",
        "d4": "birth weight and perinatal mortality",
    }
)


# ---- deterministic ranking --------------------------------------------------


def test_ties_broken_by_document_id() -> None:
    ids = ["b", "c", "a", "d"]
    scores = np.array([1.0, 3.0, 3.0, 0.0])
    keys = tie_break_keys(ids)
    assert [ids[i] for i in sort_indices(scores, keys)] == ["a", "c", "b", "d"]
    assert ranks_from_scores(scores, keys).tolist() == [3, 2, 1, 4]


def test_ranks_for_matrix() -> None:
    keys = tie_break_keys(["x", "y", "z"])
    ranks = ranks_from_scores(np.array([[0.1, 0.9, 0.5], [3.0, 2.0, 1.0]]), keys)
    assert ranks.tolist() == [[3, 1, 2], [1, 2, 3]]


# ---- BM25 -------------------------------------------------------------------


def reference_bm25(corpus: list[list[str]], query: list[str], k1=1.5, b=0.75, eps=0.25) -> list[float]:
    """Direct, loop-based Okapi BM25 with rank_bm25's IDF floor."""
    n = len(corpus)
    avgdl = sum(map(len, corpus)) / n
    vocab = {t for d in corpus for t in d}
    df = {t: sum(t in d for d in corpus) for t in vocab}
    idf = {t: math.log(n - df[t] + 0.5) - math.log(df[t] + 0.5) for t in vocab}
    floor = eps * sum(idf.values()) / len(idf)
    idf = {t: (floor if v < 0 else v) for t, v in idf.items()}
    scores = []
    for d in corpus:
        s = 0.0
        for q in query:
            tf = d.count(q)
            s += idf.get(q, 0.0) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(d) / avgdl))
        scores.append(s)
    return scores


def test_bm25_matches_reference_formula() -> None:
    tok = Tokenizer()
    bm25 = BM25Retriever(tok).fit(DOCS)
    corpus = [tok(d.text) for d in DOCS]
    for query in ["rna function", "rna rna", "perinatal birth", "unknown words"]:
        np.testing.assert_allclose(bm25.score_all(query), reference_bm25(corpus, tok(query)), rtol=1e-10)


def test_bm25_matches_rank_bm25_on_random_corpus() -> None:
    rank_bm25 = pytest.importorskip("rank_bm25")
    rng = random.Random(0)
    words = [f"w{i}" for i in range(30)]
    corpus = [[rng.choice(words[: rng.randint(3, 30)]) for _ in range(rng.randint(1, 25))] for _ in range(60)]
    docs = make_docs({f"d{i}": " ".join(toks) for i, toks in enumerate(corpus)})
    tok = Tokenizer(remove_stopwords=False)
    ours = BM25Retriever(tok).fit(docs)
    ref = rank_bm25.BM25Okapi(corpus)
    for _ in range(20):
        query = [rng.choice(words) for _ in range(rng.randint(1, 5))]
        expected = ref.get_scores(query)
        np.testing.assert_allclose(ours.score_all(" ".join(query)), expected, rtol=1e-9, atol=1e-12)


def test_bm25_search_and_batch_consistency() -> None:
    bm25 = BM25Retriever().fit(DOCS)
    results = bm25.search("rna function", top_k=2)
    # "rna" appears in 2 of 4 docs, so its IDF is exactly 0; d1 wins on "function".
    # d2, d3, d4 tie at 0 and are ordered by document ID.
    assert [r.document_id for r in results] == ["d1", "d2"]
    assert [r.rank for r in results] == [1, 2] and results[0].retrieval_method == "bm25"
    batch = bm25.score_many(["rna function", "bone marrow"])
    np.testing.assert_allclose(batch[1], bm25.score_all("bone marrow"))
    assert bm25.score_all("zzz unknown").tolist() == [0.0] * 4


def test_unfitted_and_empty_corpus_errors() -> None:
    with pytest.raises(RuntimeError):
        BM25Retriever().search("x")
    with pytest.raises(ValueError):
        BM25Retriever().fit([])


# ---- TF-IDF -----------------------------------------------------------------


def test_tfidf_cosine_scores() -> None:
    tfidf = TfidfRetriever().fit(DOCS)
    scores = tfidf.score_all("myelodysplastic syndromes bone marrow")
    assert int(np.argmax(scores)) == 1
    assert scores.max() <= 1.0 + 1e-9 and scores.min() >= 0.0
    self_scores = tfidf.score_many([d.text for d in DOCS])
    np.testing.assert_allclose(np.diag(self_scores), 1.0)


# ---- Dense ------------------------------------------------------------------


def test_dense_scores_are_cosine(fake_encoder) -> None:
    dense = DenseRetriever(encoder=fake_encoder).fit(DOCS)
    np.testing.assert_allclose(np.linalg.norm(dense.embeddings, axis=1), 1.0, rtol=1e-5)
    scores = dense.score_all("rna sequencing methods")
    assert scores.shape == (4,) and int(np.argmax(scores)) == 2
    assert dense.search("birth weight", top_k=1)[0].document_id == "d4"


def test_dense_embedding_cache(tmp_path, fake_encoder) -> None:
    first = DenseRetriever("fake/model", encoder=fake_encoder, cache_dir=tmp_path).fit(DOCS)
    assert not first.cache_hit
    calls = fake_encoder.calls
    second = DenseRetriever("fake/model", encoder=fake_encoder, cache_dir=tmp_path).fit(DOCS)
    assert second.cache_hit and fake_encoder.calls == calls
    np.testing.assert_array_equal(first.embeddings, second.embeddings)
    meta = next(tmp_path.rglob("embeddings_meta.json"))
    assert "fake__model" in str(meta.parent)

    changed = DOCS[:-1] + make_docs({"d4": "different text"})
    third = DenseRetriever("fake/model", encoder=fake_encoder, cache_dir=tmp_path).fit(changed)
    assert not third.cache_hit  # corpus fingerprint changed
    other_model = DenseRetriever("fake/other", encoder=fake_encoder, cache_dir=tmp_path).fit(DOCS)
    assert not other_model.cache_hit


# ---- RRF --------------------------------------------------------------------


def test_rrf_hand_computed() -> None:
    a = np.array([1, 2, 3])
    b = np.array([3, 1, 2])
    expected = [1 / 61 + 1 / 63, 1 / 62 + 1 / 61, 1 / 63 + 1 / 62]
    np.testing.assert_allclose(rrf_scores({"a": a, "b": b}, k=60), expected)
    with pytest.raises(ValueError):
        rrf_scores([np.array([0, 1])])
    with pytest.raises(ValueError):
        rrf_scores([np.array([1, 2]), np.array([1, 2, 3])])


def test_rrf_retriever_fuses_full_rankings(fake_encoder) -> None:
    components = [BM25Retriever(), TfidfRetriever(), DenseRetriever(encoder=fake_encoder)]
    rrf = RRFRetriever(components, k=60).fit(DOCS)
    query = "rna function"
    manual = sum(1.0 / (60 + r.ranks(r.score_all(query))) for r in components)
    np.testing.assert_allclose(rrf.score_all(query), manual)
    assert rrf.search(query, top_k=1)[0].document_id == "d1"
    # Every document receives a contribution from every retriever (full-corpus ranks).
    assert (rrf.score_all(query) >= 3 / (60 + len(DOCS))).all()


def test_resolve_model_revision_from_snapshot_path() -> None:
    from cortex.retrieval.dense import resolve_model_revision

    sha = "a" * 40

    class Config:
        _name_or_path = f"C:\\\\hf\\\\models--x--y\\\\snapshots\\\\{sha}"

    class Auto:
        config = Config()

    class Module:
        auto_model = Auto()

    assert resolve_model_revision("x/not-cached-model", [Module()]) == sha
    assert resolve_model_revision("x/not-cached-model") == "unknown"


def test_offline_mode(tmp_path, monkeypatch) -> None:
    import os

    from cortex.retrieval.dense import apply_offline_mode, is_model_cached

    monkeypatch.setenv("HF_HOME", str(tmp_path))
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.delenv("TRANSFORMERS_OFFLINE", raising=False)
    assert not is_model_cached("org/model")
    assert apply_offline_mode("org/model", "auto") is False  # not cached yet: allow the first download
    assert "HF_HUB_OFFLINE" not in os.environ
    (tmp_path / "hub" / "models--org--model" / "snapshots" / "abc").mkdir(parents=True)
    assert is_model_cached("org/model")
    assert apply_offline_mode("org/model", "auto") is True
    assert os.environ["HF_HUB_OFFLINE"] == "1"
    monkeypatch.delenv("HF_HUB_OFFLINE")
    assert apply_offline_mode("org/model", False) is False and "HF_HUB_OFFLINE" not in os.environ
    assert apply_offline_mode("other/model", True) is True
