"""Reciprocal rank fusion (Cormack et al., 2009).

RRF(d) = sum over methods m of 1 / (k + rank_m(d)), using full-corpus ranks.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from cortex.data.schemas import Document
from cortex.retrieval.base import BaseRetriever


def rrf_scores(ranks: Mapping[str, np.ndarray] | Sequence[np.ndarray], k: float = 60.0) -> np.ndarray:
    """Fuse aligned 1-based rank arrays (vectors or matrices) into RRF scores."""
    arrays = list(ranks.values()) if isinstance(ranks, Mapping) else list(ranks)
    if not arrays:
        raise ValueError("At least one ranking is required")
    shape = arrays[0].shape
    if any(a.shape != shape for a in arrays):
        raise ValueError("All rankings must have the same shape")
    if any((a < 1).any() for a in arrays):
        raise ValueError("Ranks must be 1-based")
    return np.sum([1.0 / (k + a) for a in arrays], axis=0)


class RRFRetriever(BaseRetriever):
    """Fuses already-constructed retrievers. ``fit`` fits each component."""

    name = "rrf"

    def __init__(self, retrievers: Sequence[BaseRetriever], k: float = 60.0) -> None:
        super().__init__()
        if not retrievers:
            raise ValueError("RRF requires at least one retriever")
        self.retrievers = list(retrievers)
        self.k = k

    def _fit(self, documents: Sequence[Document]) -> None:
        for r in self.retrievers:
            if r.document_ids != self.document_ids:
                r.fit(documents)

    def fuse(self, component_scores: Mapping[str, np.ndarray]) -> np.ndarray:
        """RRF scores from precomputed component score arrays (avoids rescoring)."""
        return rrf_scores({n: self.ranks(s) for n, s in component_scores.items()}, self.k)

    def score_many(self, queries: Sequence[str]) -> np.ndarray:
        self._check_fitted()
        return self.fuse({r.name: r.score_many(queries) for r in self.retrievers})

    def score_all(self, query: str) -> np.ndarray:
        return self.score_many([query])[0]

    def describe(self) -> dict[str, Any]:
        return {"name": self.name, "k": self.k, "components": [r.name for r in self.retrievers]}
