"""Ingest a folder of Markdown, text and PDF files into a scope.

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

from cortex.store.chunking import Chunk, chunk_markdown, chunk_pages, chunk_text, split_frontmatter
from cortex.store.db import Store, StoredDocument
from cortex.store.pdf import PdfError, extract_pdf, pdf_title

logger = logging.getLogger(__name__)

SUPPORTED = {".md": "markdown", ".markdown": "markdown", ".txt": "text", ".pdf": "pdf"}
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
    skip_reasons: dict[str, str] = field(default_factory=dict)
    chunks: int = 0

    def skip(self, rel: str, reason: str) -> None:
        self.skipped.append(rel)
        self.skip_reasons[rel] = reason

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


class SkipFile(Exception):
    """A file that cannot be ingested; the message says why."""


def _hash_and_reader(path: Path, kind: str) -> tuple[str, object]:
    """Content hash plus the loaded content (text for text files, raw bytes for PDFs)."""
    if kind == "pdf":
        data = path.read_bytes()
        return hashlib.sha256(data).hexdigest(), data
    try:
        raw = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise SkipFile("not UTF-8 text") from exc
    return sha256_text(raw), raw


def _parse(
    path: Path, kind: str, content: object, max_words: int, overlap_words: int
) -> tuple[str, list[Chunk], dict[str, object]]:
    """Return (title, chunks, extra metadata) for a file."""
    if kind == "pdf":
        try:
            pdf = extract_pdf(path)
        except PdfError as exc:
            raise SkipFile(str(exc)) from exc
        if not pdf.has_text:
            raise SkipFile("no text layer (scanned PDF?); OCR is not supported yet")
        return pdf_title(path, pdf), chunk_pages(pdf.pages, max_words, overlap_words), dict(pdf.metadata)
    raw = str(content)
    frontmatter, body = split_frontmatter(raw) if kind == "markdown" else ({}, raw)
    chunker = chunk_markdown if kind == "markdown" else chunk_text
    extra: dict[str, object] = {"frontmatter": frontmatter} if frontmatter else {}
    return title_for(path, body, frontmatter), chunker(body, max_words, overlap_words), extra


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
        kind = SUPPORTED[path.suffix.lower()]
        try:
            content_hash, content = _hash_and_reader(path, kind)
            existing = store.get_document(doc_id)
            if existing and existing.content_hash == content_hash:
                report.unchanged.append(rel)
                continue
            title, chunks, extra = _parse(path, kind, content, max_words, overlap_words)
        except (SkipFile, OSError) as exc:
            report.skip(rel, str(exc))
            logger.warning("Skipping %s: %s", path, exc)
            if store.get_document(doc_id):  # a previously indexed version is now unusable: drop it
                store.delete_documents([doc_id])
            continue
        doc = StoredDocument(
            document_id=doc_id,
            scope=scope,
            source_root=str(root_path),
            source_path=str(path),
            title=title,
            content_hash=content_hash,
            metadata={"kind": kind, "relative_path": rel} | extra,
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
