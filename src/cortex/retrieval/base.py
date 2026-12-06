"""Shared retriever interface.

Every retriever scores the *full corpus* for a query (``score_all``). Searching,
ranking, and fusion are built on top of those aligned score vectors, so every
candidate has a score and a true full-corpus rank from every retriever.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from cortex.data.schemas import Document


@dataclass(frozen=True)
class RetrievalResult:
    document_id: str
    score: float
    rank: int
    retrieval_method: str


def tie_break_keys(document_ids: Sequence[str]) -> np.ndarray:
    """Position of each document ID in sorted ID order (used to break score ties)."""
    order = np.argsort(np.asarray(document_ids, dtype=object), kind="stable")
    keys = np.empty(len(document_ids), dtype=np.int64)
    keys[order] = np.arange(len(document_ids))
    return keys


def sort_indices(scores: np.ndarray, tie_keys: np.ndarray) -> np.ndarray:
    """Indices sorting ``scores`` descending along the last axis; ties broken by document ID."""
    scores = np.asarray(scores, dtype=np.float64)
    keys = np.broadcast_to(tie_keys, scores.shape)
    return np.lexsort((keys, -scores), axis=-1)


def ranks_from_scores(scores: np.ndarray, tie_keys: np.ndarray) -> np.ndarray:
    """1-based full-corpus ranks with the same shape as ``scores``."""
    order = sort_indices(scores, tie_keys)
    ranks = np.empty(order.shape, dtype=np.int64)
    positions = np.broadcast_to(np.arange(1, order.shape[-1] + 1), order.shape)
    np.put_along_axis(ranks, order, positions, axis=-1)
    return ranks


class BaseRetriever(ABC):
    """Abstract retriever. Subclasses implement ``fit`` and ``score_all``."""

    name: str = "base"

    def __init__(self) -> None:
        self.document_ids: list[str] = []
        self._tie_keys: np.ndarray = np.empty(0, dtype=np.int64)

    # -- lifecycle ---------------------------------------------------------
    def fit(self, documents: Sequence[Document]) -> BaseRetriever:
        if not documents:
            raise ValueError("Cannot fit a retriever on an empty corpus")
        self.document_ids = [d.document_id for d in documents]
        self._tie_keys = tie_break_keys(self.document_ids)
        self._fit(documents)
        return self

    @abstractmethod
    def _fit(self, documents: Sequence[Document]) -> None:
        """Build the index for ``documents`` (aligned to ``self.document_ids``)."""

    def _check_fitted(self) -> None:
        if not self.document_ids:
            raise RuntimeError(f"{type(self).__name__} has not been fitted")

    @property
    def tie_keys(self) -> np.ndarray:
        """Per-document tie-break keys (position in sorted document-ID order)."""
        return self._tie_keys

    # -- scoring -----------------------------------------------------------
    @abstractmethod
    def score_all(self, query: str) -> np.ndarray:
        """Return one score per corpus document, aligned to ``document_ids``."""

    def score_many(self, queries: Sequence[str]) -> np.ndarray:
        """Score matrix of shape ``(len(queries), n_documents)``. Override for batching."""
        self._check_fitted()
        if not queries:
            return np.empty((0, len(self.document_ids)))
        return np.vstack([self.score_all(q) for q in queries])

    def ranks(self, scores: np.ndarray) -> np.ndarray:
        """Full-corpus 1-based ranks for a score vector or matrix."""
        return ranks_from_scores(scores, self._tie_keys)

    def search(self, query: str, top_k: int = 100) -> list[RetrievalResult]:
        """Top-``top_k`` documents for ``query``."""
        self._check_fitted()
        scores = self.score_all(query)
        order = sort_indices(scores, self._tie_keys)[:top_k]
        return [
            RetrievalResult(self.document_ids[i], float(scores[i]), r, self.name)
            for r, i in enumerate(order, start=1)
        ]

    def describe(self) -> dict[str, Any]:
        """Configuration recorded with experiment results."""
        return {"name": self.name}
