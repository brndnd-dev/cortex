"""Query-time engine: ``Cortex`` searches your own documents.

Typical use::

    cortex = Cortex.from_config("configs/cortex.toml")
    cortex.ingest("~/notes", scope="notes")
    for r in cortex.search("how does RRF work?", scopes=["notes"]):
        print(r.rank, r.title, r.heading)

The index is built in memory from the SQLite store on first use: BM25 and TF-IDF
are refit (fast), dense embeddings come from the store's per-chunk cache and only
new or changed chunks are embedded. Scope filtering happens inside retrieval,
before ranking, so out-of-scope chunks can never appear or affect fused ranks.
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from cortex.config.settings import load_config, resolve_path
from cortex.core.retrievers import build_retrievers, build_rrf
from cortex.data.schemas import Document
from cortex.ml.features import RETRIEVERS, build_candidates
from cortex.ml.registry import IncompatibleModelError, load_reranker
from cortex.ml.training import model_scores
from cortex.retrieval.base import BaseRetriever, sort_indices
from cortex.retrieval.dense import DenseRetriever, Encoder
from cortex.retrieval.fusion import RRFRetriever
from cortex.retrieval.preprocessing import Tokenizer, document_text
from cortex.store.db import Store, StoredDocument
from cortex.store.ingest import IngestReport, ingest_folder

logger = logging.getLogger(__name__)

DEFAULT_CONFIG = Path("configs") / "cortex.toml"


@dataclass(frozen=True)
class SearchResult:
    rank: int
    chunk_id: str
    document_id: str
    scope: str
    title: str
    heading: str
    source_path: str
    text: str
    score: float
    ranker: str  # "rrf" or the reranker's name
    retriever_ranks: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


@dataclass
class _Index:
    documents: list[Document]
    retrievers: dict[str, BaseRetriever]
    rrf: RRFRetriever
    scopes: np.ndarray
    doc_tokens: list[set[str]]
    doc_lengths: np.ndarray
    position: dict[str, int]


class Cortex:
    def __init__(
        self,
        config: dict[str, Any],
        *,
        encoder: Encoder | None = None,
        store: Store | None = None,
    ) -> None:
        self.config = config
        eng = config.get("engine", {})
        self.store = store or Store(resolve_path(config, eng.get("db_path", "data/local/cortex.db")))
        self.encoder = encoder
        self.retriever_names = list(eng.get("retrievers", ["bm25", "tfidf", "dense"]))
        unknown = set(self.retriever_names) - set(RETRIEVERS)
        if unknown or not self.retriever_names:
            raise ValueError(f"engine.retrievers must be a non-empty subset of {RETRIEVERS}, got {unknown}")
        self.candidates = int(eng.get("candidates", 100))
        pre = config.get("preprocessing", {})
        self.tokenizer = Tokenizer.from_config(pre)
        self.fields = tuple(pre.get("document_fields", ["title", "text"]))
        self._index: _Index | None = None
        self._reranker: tuple[Any, dict[str, Any]] | None | bool = False  # False = not loaded yet

    @classmethod
    def from_config(cls, path: str | Path | None = None, **kwargs: Any) -> Cortex:
        return cls(load_config(path if path is not None else DEFAULT_CONFIG), **kwargs)

    def close(self) -> None:
        self.store.close()

    # -- documents ---------------------------------------------------------------
    def ingest(self, root: str | Path, scope: str, *, sync: bool = True) -> IngestReport:
        eng = self.config.get("engine", {})
        report = ingest_folder(
            self.store,
            Path(root).expanduser(),
            scope,
            max_words=int(eng.get("max_words", 220)),
            overlap_words=int(eng.get("overlap_words", 30)),
            sync=sync,
        )
        self._index = None
        return report

    def documents(self, scopes: Sequence[str] | None = None) -> list[StoredDocument]:
        return self.store.list_documents(scopes)

    def scopes(self) -> dict[str, int]:
        return self.store.scopes()

    def remove(self, *, document_ids: Sequence[str] = (), scope: str | None = None) -> int:
        removed = self.store.delete_documents(list(document_ids)) if document_ids else 0
        if scope:
            removed += self.store.delete_scope(scope)
        self._index = None  # unused embeddings are pruned on the next index build
        return removed

    # -- index -------------------------------------------------------------------
    def _build_index(self) -> _Index | None:
        chunks = self.store.list_chunks()
        if not chunks:
            return None
        docs = [
            Document(
                document_id=c.chunk_id,
                title=f"{c.title} › {c.heading}" if c.heading else c.title,
                text=c.text,
                source=c.source_path,
                scope=c.scope,
                metadata={"document_id": c.document_id, "heading": c.heading, "doc_title": c.title},
            )
            for c in chunks
        ]
        all_retrievers = build_retrievers(self.config, encoder=self.encoder, cache_dir=None)
        retrievers = {name: all_retrievers[name] for name in self.retriever_names}
        for retriever in retrievers.values():
            if isinstance(retriever, DenseRetriever):
                self._fit_dense(retriever, docs)
            else:
                retriever.fit(docs)
        rrf = build_rrf(self.config, retrievers, docs)
        token_lists = [self.tokenizer(document_text(d, self.fields)) for d in docs]
        return _Index(
            documents=docs,
            retrievers=retrievers,
            rrf=rrf,
            scopes=np.array([d.scope for d in docs], dtype=object),
            doc_tokens=[set(t) for t in token_lists],
            doc_lengths=np.array([len(t) for t in token_lists]),
            position={d.document_id: i for i, d in enumerate(docs)},
        )

    def _fit_dense(self, dense: DenseRetriever, docs: list[Document]) -> None:
        """Embed only chunks whose exact model input has no cached embedding."""
        texts = [document_text(d, self.fields) for d in docs]
        keys = [hashlib.sha256(t.encode("utf-8")).hexdigest() for t in texts]
        model_key = f"{dense.model_name}|normalize={dense.normalize}|rev={dense.revision}"
        cached = self.store.get_embeddings(keys, model_key)
        missing = [i for i, k in enumerate(keys) if k not in cached]
        if missing:
            logger.info("Embedding %d new or changed chunks (%d cached)", len(missing), len(cached))
            vectors = dense.encode_documents([texts[i] for i in missing])
            new = {keys[i]: vectors[j] for j, i in enumerate(missing)}
            self.store.put_embeddings(new, model_key)
            cached.update(new)
        self.store.prune_embeddings(keys, model_key)
        dense.set_embeddings(docs, np.vstack([cached[k] for k in keys]))

    def build_index(self) -> int:
        """Build (or rebuild) the search index now. Returns the number of indexed chunks."""
        self._index = self._build_index()
        return len(self._index.documents) if self._index else 0

    @property
    def index(self) -> _Index | None:
        if self._index is None:
            self._index = self._build_index()
        return self._index

    # -- reranker ----------------------------------------------------------------
    def reranker(self) -> tuple[Any, dict[str, Any]] | None:
        """The configured reranker, or ``None`` (RRF only). Loaded once; failures fall back to RRF."""
        if self._reranker is not False:
            return self._reranker  # type: ignore[return-value]
        self._reranker = None
        eng = self.config.get("engine", {})
        spec = str(eng.get("reranker", "latest")).strip()
        name = str(eng.get("reranker_model", "hist_gradient_boosting"))
        if spec.lower() in ("", "none", "off", "rrf"):
            return None
        if set(RETRIEVERS) - set(self.retriever_names):
            logger.warning("Reranker needs all of %s; using RRF only", RETRIEVERS)
            return None
        if spec == "latest":
            root = resolve_path(self.config, self.config.get("paths", {}).get("models_dir", "models/scifact"))
            candidates = sorted((p for p in root.glob("*") if (p / f"{name}.joblib").is_file()), reverse=True)
        else:
            candidates = [resolve_path(self.config, spec)]
        for directory in candidates:
            try:
                self._reranker = load_reranker(directory, name)
                logger.info("Using reranker %s/%s", directory.name, name)
                break
            except (IncompatibleModelError, FileNotFoundError) as exc:
                logger.info("Skipping reranker in %s: %s", directory, exc)
        if self._reranker is None:
            logger.warning("No compatible reranker found (%s); using RRF only", spec)
        return self._reranker

    # -- search ------------------------------------------------------------------
    def search(
        self,
        query: str,
        *,
        scopes: Sequence[str] | None = None,
        k: int = 10,
        rerank: bool = True,
    ) -> list[SearchResult]:
        """Top-``k`` chunks for ``query`` within ``scopes`` (all scopes if ``None``)."""
        idx = self.index
        if idx is None or not query.strip():
            return []
        mask = np.ones(len(idx.documents), dtype=bool) if not scopes else np.isin(idx.scopes, list(scopes))
        n_in = int(mask.sum())
        if n_in == 0:
            return []
        scores: dict[str, np.ndarray] = {}
        for name, retriever in idx.retrievers.items():
            s = retriever.score_many([query]).astype(np.float64)
            s[:, ~mask] = -np.inf  # out of scope: ranked below every in-scope chunk
            scores[name] = s
        ranks = {name: idx.rrf.ranks(s) for name, s in scores.items()}
        fused = idx.rrf.fuse(scores)
        fused_ranks = idx.rrf.ranks(fused)
        depth = min(self.candidates, n_in)

        model = self.reranker() if rerank else None
        if model is not None:
            estimator, meta = model
            cands = build_candidates(
                split="query",
                query_ids=["q"],
                query_texts=[query],
                scores=scores,
                ranks=ranks,
                rrf_scores=fused,
                rrf_ranks=fused_ranks,
                document_ids=idx.rrf.document_ids,
                doc_tokens=idx.doc_tokens,
                doc_lengths=idx.doc_lengths,
                tokenizer=self.tokenizer,
                qrels={},
                depth=depth,
            ).select(meta["features"])
            values = model_scores(estimator, cands.X)
            order = np.lexsort((cands.rrf_rank, -values))
            positions = [idx.position[str(d)] for d in cands.row_doc[order]]
            final_scores = values[order]
            ranker = str(meta.get("model", "reranker"))
        else:
            positions = list(sort_indices(fused[0], idx.rrf.tie_keys)[:depth])
            final_scores = fused[0][positions]
            ranker = "rrf"

        results = []
        for rank, (pos, score) in enumerate(zip(positions[:k], final_scores[:k], strict=False), start=1):
            doc = idx.documents[pos]
            results.append(
                SearchResult(
                    rank=rank,
                    chunk_id=doc.document_id,
                    document_id=str(doc.metadata["document_id"]),
                    scope=doc.scope,
                    title=str(doc.metadata["doc_title"]),
                    heading=str(doc.metadata["heading"]),
                    source_path=doc.source,
                    text=doc.text,
                    score=float(score),
                    ranker=ranker,
                    retriever_ranks={name: int(r[0, pos]) for name, r in ranks.items()},
                )
            )
        return results

    # -- context -----------------------------------------------------------------
    def build_context(
        self,
        query: str,
        *,
        scopes: Sequence[str] | None = None,
        token_budget: int | None = None,
        candidates: int | None = None,
        rerank: bool = True,
    ) -> Any:
        """Search, then pack the results into a cited, token-budgeted ``ContextPackage``."""
        from cortex.context.builder import build_context  # local import: builder imports SearchResult

        ctx = self.config.get("context", {})
        results = self.search(
            query, scopes=scopes, k=candidates or int(ctx.get("candidates", 20)), rerank=rerank
        )
        return build_context(
            query,
            results,
            token_budget=token_budget or int(ctx.get("token_budget", 1500)),
            mmr_lambda=float(ctx.get("mmr_lambda", 0.7)),
        )
