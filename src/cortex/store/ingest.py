"""Ingest a folder of Markdown and text files into a scope.

Ingestion is a sync: new files are added, changed files (by content hash) are
re-chunked, unchanged files are skipped, and files that disappeared from the
folder are removed from that scope.
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from cortex.store.chunking import chunk_markdown, chunk_text, split_frontmatter
from cortex.store.db import Store, StoredDocument

logger = logging.getLogger(__name__)

SUPPORTED = {".md": "markdown", ".markdown": "markdown", ".txt": "text"}
DEFAULT_EXCLUDES = (".git", ".venv", "venv", "node_modules", "__pycache__", ".pytest_cache")


@dataclass
class IngestReport:
    scope: str
    root: str
    added: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    chunks: int = 0

    def summary(self) -> str:
        return (
            f"scope '{self.scope}' from {self.root}: {len(self.added)} added, {len(self.updated)} updated, "
            f"{len(self.unchanged)} unchanged, {len(self.removed)} removed, {len(self.skipped)} skipped; "
            f"{self.chunks} chunks written"
        )


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def discover(root: Path, excludes: Sequence[str] = DEFAULT_EXCLUDES) -> list[Path]:
    files = []
    for path in sorted(root.rglob("*")):
        rel_parts = path.relative_to(root).parts
        if any(part in excludes or part.startswith(".") for part in rel_parts[:-1]):
            continue
        if path.is_file() and path.suffix.lower() in SUPPORTED:
            files.append(path)
    return files


def title_for(path: Path, text: str, frontmatter: dict[str, str]) -> str:
    if frontmatter.get("title"):
        return frontmatter["title"]
    for line in text.splitlines():
        if line.startswith("# "):
            return line[2:].strip()
    return path.stem.replace("_", " ").replace("-", " ")


def strip_title(heading: str, title: str) -> str:
    """Drop a leading heading that just repeats the document title (a Markdown file's ``# Title``)."""
    if heading == title:
        return ""
    prefix = f"{title} › "
    return heading[len(prefix):] if heading.startswith(prefix) else heading


def ingest_folder(
    store: Store,
    root: str | Path,
    scope: str,
    *,
    max_words: int = 220,
    overlap_words: int = 30,
    sync: bool = True,
) -> IngestReport:
    root_path = Path(root).resolve()
    if not root_path.is_dir():
        raise NotADirectoryError(f"Not a folder: {root_path}")
    if not scope or any(c in scope for c in ":#/\\"):
        raise ValueError("Scope must be a non-empty name without ':', '#', '/' or '\\\\'")
    report = IngestReport(scope=scope, root=str(root_path))
    seen: set[str] = set()

    for path in discover(root_path):
        rel = path.relative_to(root_path).as_posix()
        doc_id = f"{scope}:{rel}"
        seen.add(doc_id)
        try:
            raw = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            report.skipped.append(rel)
            logger.warning("Skipping non-UTF-8 file %s", path)
            continue
        content_hash = sha256_text(raw)
        existing = store.get_document(doc_id)
        if existing and existing.content_hash == content_hash:
            report.unchanged.append(rel)
            continue
        kind = SUPPORTED[path.suffix.lower()]
        frontmatter, body = split_frontmatter(raw) if kind == "markdown" else ({}, raw)
        chunks = (chunk_markdown if kind == "markdown" else chunk_text)(body, max_words, overlap_words)
        doc = StoredDocument(
            document_id=doc_id,
            scope=scope,
            source_root=str(root_path),
            source_path=str(path),
            title=title_for(path, body, frontmatter),
            content_hash=content_hash,
            metadata={"kind": kind, "relative_path": rel}
            | ({"frontmatter": frontmatter} if frontmatter else {}),
            updated_at="",
        )
        headings = [strip_title(c.heading, doc.title) for c in chunks]
        rows = [
            (c.ordinal, h, c.text, sha256_text(h + "\n" + c.text))
            for c, h in zip(chunks, headings, strict=True)
        ]
        store.upsert_document(doc, rows)
        report.chunks += len(chunks)
        (report.updated if existing else report.added).append(rel)

    if sync:
        stale = [
            d.document_id
            for d in store.list_documents([scope])
            if d.source_root == str(root_path) and d.document_id not in seen
        ]
        store.delete_documents(stale)
        report.removed = [s.split(":", 1)[1] for s in stale]
    return report
