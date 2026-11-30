"""Core data structures for documents, queries, and relevance judgments."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class Document:
    """One retrieval unit. For SciFact, one abstract."""

    document_id: str
    title: str
    text: str
    source: str
    scope: str
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def full_text(self) -> str:
        """Title and body joined with a space (empty parts skipped)."""
        return " ".join(part for part in (self.title, self.text) if part)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Query:
    """An information request with its official split."""

    query_id: str
    text: str
    split: str
    source: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RelevanceJudgment:
    """A qrel: graded relevance of a document for a query."""

    query_id: str
    document_id: str
    relevance: int
