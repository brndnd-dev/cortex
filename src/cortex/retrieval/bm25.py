"""BM25 (Okapi) retrieval.

Vectorized with a sparse document-term weight matrix so the full corpus can be
scored for many queries at once. The scoring formula reproduces
``rank_bm25.BM25Okapi`` (including its epsilon floor for negative IDF), which
is verified by a test when ``rank-bm25`` is installed.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from scipy import sparse

from cortex.data.schemas import Document
from cortex.retrieval.base import BaseRetriever
from cortex.retrieval.preprocessing import Tokenizer, document_text


class BM25Retriever(BaseRetriever):
    name = "bm25"

    def __init__(
        self,
        tokenizer: Callable[[str], list[str]] | None = None,
        *,
        k1: float = 1.5,
        b: float = 0.75,
        epsilon: float = 0.25,
        fields: Sequence[str] = ("title", "text"),
    ) -> None:
        super().__init__()
        self.tokenizer = tokenizer or Tokenizer()
        self.k1, self.b, self.epsilon = k1, b, epsilon
        self.fields = tuple(fields)
        self.vocabulary: dict[str, int] = {}
        self.idf: np.ndarray = np.empty(0)
        self._weights: sparse.csr_matrix | None = None

    def _fit(self, documents: Sequence[Document]) -> None:
        tokenized = [self.tokenizer(document_text(d, self.fields)) for d in documents]
        vocab: dict[str, int] = {}
        rows, cols, vals = [], [], []
        doc_len = np.zeros(len(tokenized))
        for i, tokens in enumerate(tokenized):
            doc_len[i] = len(tokens)
            for term, tf in Counter(tokens).items():
                rows.append(i)
                cols.append(vocab.setdefault(term, len(vocab)))
                vals.append(tf)
        n_docs = len(tokenized)
        tf_matrix = sparse.csr_matrix((vals, (rows, cols)), shape=(n_docs, len(vocab)), dtype=np.float64)

        # IDF exactly as rank_bm25.BM25Okapi.
        df = np.bincount(tf_matrix.indices, minlength=len(vocab)).astype(np.float64)
        idf = np.log(n_docs - df + 0.5) - np.log(df + 0.5)
        average_idf = idf.mean() if len(idf) else 0.0
        idf[idf < 0] = self.epsilon * average_idf

        avgdl = doc_len.mean() if n_docs else 0.0
        norm = self.k1 * (1 - self.b + self.b * doc_len / avgdl) if avgdl > 0 else np.full(n_docs, self.k1)
        coo = tf_matrix.tocoo()
        weighted = idf[coo.col] * coo.data * (self.k1 + 1) / (coo.data + norm[coo.row])
        self._weights = sparse.csr_matrix((weighted, (coo.row, coo.col)), shape=tf_matrix.shape)
        self.vocabulary, self.idf = vocab, idf
        self.avgdl = float(avgdl)

    def _query_matrix(self, queries: Sequence[str]) -> sparse.csr_matrix:
        rows, cols, vals = [], [], []
        for i, q in enumerate(queries):
            # Repeated query terms count multiple times, as in rank_bm25.
            for term, count in Counter(self.tokenizer(q)).items():
                j = self.vocabulary.get(term)
                if j is not None:
                    rows.append(i)
                    cols.append(j)
                    vals.append(count)
        return sparse.csr_matrix((vals, (rows, cols)), shape=(len(queries), len(self.vocabulary)))

    def score_many(self, queries: Sequence[str]) -> np.ndarray:
        self._check_fitted()
        assert self._weights is not None
        q = self._query_matrix(queries)
        return np.asarray((q @ self._weights.T).todense(), dtype=np.float64)

    def score_all(self, query: str) -> np.ndarray:
        return self.score_many([query])[0]

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "variant": "Okapi BM25 (rank_bm25.BM25Okapi-equivalent)",
            "k1": self.k1,
            "b": self.b,
            "epsilon": self.epsilon,
            "fields": list(self.fields),
            "vocabulary_size": len(self.vocabulary),
        }
