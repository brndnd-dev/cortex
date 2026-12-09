"""Shared retrieval orchestration used by experiments and (later) the query-time engine."""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from cortex.data.beir_scifact import ScifactDataset
from cortex.data.schemas import Document
from cortex.retrieval.base import BaseRetriever, sort_indices
from cortex.retrieval.bm25 import BM25Retriever
from cortex.retrieval.dense import DenseRetriever, Encoder
from cortex.retrieval.fusion import RRFRetriever
from cortex.retrieval.preprocessing import Tokenizer
from cortex.retrieval.tfidf import TfidfRetriever

logger = logging.getLogger(__name__)


def build_retrievers(
    config: dict[str, Any], *, encoder: Encoder | None = None, cache_dir: Path | None = None
) -> dict[str, BaseRetriever]:
    """Construct (unfitted) BM25, TF-IDF and dense retrievers from configuration."""
    pre = config.get("preprocessing", {})
    fields = tuple(pre.get("document_fields", ["title", "text"]))
    tokenizer = Tokenizer.from_config(pre)
    ret = config.get("retrieval", {})
    bm25_cfg, tfidf_cfg = ret.get("bm25", {}), ret.get("tfidf", {})
    emb = config.get("embedding", {})
    bm25 = BM25Retriever(
        tokenizer,
        k1=bm25_cfg.get("k1", 1.5),
        b=bm25_cfg.get("b", 0.75),
        epsilon=bm25_cfg.get("epsilon", 0.25),
        fields=fields,
    )
    tfidf = TfidfRetriever(tokenizer, sublinear_tf=tfidf_cfg.get("sublinear_tf", False), fields=fields)
    dense = DenseRetriever(
        emb.get("model", "sentence-transformers/all-MiniLM-L6-v2"),
        encoder=encoder,
        batch_size=emb.get("batch_size", 32),
        normalize=emb.get("normalize", True),
        device=emb.get("device", "auto"),
        revision=emb.get("revision", ""),
        offline=emb.get("offline", "auto"),
        cache_dir=cache_dir,
        fields=fields,
        show_progress=True,
    )
    return {"bm25": bm25, "tfidf": tfidf, "dense": dense}


def fit_retrievers(retrievers: dict[str, BaseRetriever], documents: Sequence[Document]) -> dict[str, float]:
    """Fit each retriever and run one warm-up query. Returns setup seconds per retriever.

    The warm-up makes one-time costs (e.g. loading the dense model after an embedding
    cache hit) count toward setup time rather than per-query latency.
    """
    seconds: dict[str, float] = {}
    for name, retriever in retrievers.items():
        start = time.perf_counter()
        retriever.fit(documents)
        retriever.score_many(["warm-up query"])
        seconds[name] = round(time.perf_counter() - start, 3)
        logger.info("Fitted %s in %.1fs", name, seconds[name])
    return seconds


def build_rrf(
    config: dict[str, Any], retrievers: dict[str, BaseRetriever], documents: Sequence[Document]
) -> RRFRetriever:
    """RRF over already-fitted retrievers (fitting only aligns document IDs)."""
    rrf = RRFRetriever(list(retrievers.values()), k=float(config.get("retrieval", {}).get("rrf_k", 60)))
    rrf.fit(documents)
    return rrf


def score_split(
    dataset: ScifactDataset,
    split: str,
    retrievers: dict[str, BaseRetriever],
    rrf: RRFRetriever,
) -> tuple[list[str], dict[str, np.ndarray], dict[str, float]]:
    """Full-corpus score matrices for every query in ``split`` (plus RRF) and per-query latency (ms)."""
    qids = list(dataset.queries[split])
    texts = [dataset.queries[split][q].text for q in qids]
    scores: dict[str, np.ndarray] = {}
    latency: dict[str, float] = {}
    n = max(len(qids), 1)
    for name, retriever in retrievers.items():
        start = time.perf_counter()
        scores[name] = retriever.score_many(texts)
        latency[name] = (time.perf_counter() - start) * 1000 / n
    start = time.perf_counter()
    scores["rrf"] = rrf.fuse({name: scores[name] for name in retrievers})
    latency["rrf"] = sum(latency[name] for name in retrievers) + (time.perf_counter() - start) * 1000 / n
    return qids, scores, latency


def top_k_run(
    qids: Sequence[str], scores: np.ndarray, retriever: BaseRetriever, depth: int
) -> dict[str, list[str]]:
    """Top-``depth`` document IDs per query from a score matrix."""
    order = sort_indices(scores, retriever.tie_keys)[:, :depth]
    ids = retriever.document_ids
    return {qid: [ids[i] for i in row] for qid, row in zip(qids, order, strict=True)}
