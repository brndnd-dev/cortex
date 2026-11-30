"""TF-IDF vector-space retrieval with cosine similarity."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from cortex.data.schemas import Document
from cortex.retrieval.base import BaseRetriever
from cortex.retrieval.preprocessing import Tokenizer, document_text


class TfidfRetriever(BaseRetriever):
    name = "tfidf"

    def __init__(
        self,
        tokenizer: Callable[[str], list[str]] | None = None,
        *,
        sublinear_tf: bool = False,
        fields: Sequence[str] = ("title", "text"),
    ) -> None:
        super().__init__()
        self.tokenizer = tokenizer or Tokenizer()
        self.sublinear_tf = sublinear_tf
        self.fields = tuple(fields)
        self.vectorizer = TfidfVectorizer(
            tokenizer=self.tokenizer,
            lowercase=False,  # handled by the shared tokenizer
            token_pattern=None,
            sublinear_tf=sublinear_tf,
            norm="l2",
        )
        self._matrix: Any = None

    def _fit(self, documents: Sequence[Document]) -> None:
        self._matrix = self.vectorizer.fit_transform([document_text(d, self.fields) for d in documents])

    def score_many(self, queries: Sequence[str]) -> np.ndarray:
        self._check_fitted()
        q = self.vectorizer.transform(list(queries))
        return np.asarray((q @ self._matrix.T).todense(), dtype=np.float64)

    def score_all(self, query: str) -> np.ndarray:
        return self.score_many([query])[0]

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "similarity": "cosine (l2-normalized tf-idf)",
            "sublinear_tf": self.sublinear_tf,
            "fields": list(self.fields),
            "vocabulary_size": len(self.vectorizer.vocabulary_) if self._matrix is not None else 0,
        }
