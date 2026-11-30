"""Text preprocessing shared by the lexical retrievers (BM25 and TF-IDF)."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from cortex.data.schemas import Document


@dataclass(frozen=True)
class Tokenizer:
    """Configurable regex tokenizer.

    BM25 and TF-IDF share one instance so that differences between them
    reflect the scoring model rather than preprocessing.
    """

    token_pattern: str = r"\b\w+\b"
    lowercase: bool = True
    remove_stopwords: bool = True
    stemming: bool = False

    def __post_init__(self) -> None:
        if self.stemming:
            raise NotImplementedError("Stemming is not implemented yet; set preprocessing.stemming = false")
        object.__setattr__(self, "_regex", re.compile(self.token_pattern))

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> Tokenizer:
        return cls(
            token_pattern=cfg.get("token_pattern", r"\b\w+\b"),
            lowercase=cfg.get("lowercase", True),
            remove_stopwords=cfg.get("remove_stopwords", True),
            stemming=cfg.get("stemming", False),
        )

    def __call__(self, text: str) -> list[str]:
        if self.lowercase:
            text = text.lower()
        tokens: list[str] = self._regex.findall(text)  # type: ignore[attr-defined]
        if self.remove_stopwords:
            tokens = [t for t in tokens if t not in ENGLISH_STOP_WORDS]
        return tokens

    def describe(self) -> dict[str, Any]:
        return {
            "token_pattern": self.token_pattern,
            "lowercase": self.lowercase,
            "remove_stopwords": self.remove_stopwords,
            "stopword_list": "sklearn ENGLISH_STOP_WORDS" if self.remove_stopwords else None,
            "stemming": self.stemming,
        }


def document_text(doc: Document, fields: Sequence[str] = ("title", "text")) -> str:
    """Join the configured document fields with a space, skipping empty ones."""
    parts = [str(getattr(doc, f, "") or "") for f in fields]
    return " ".join(p for p in parts if p)
