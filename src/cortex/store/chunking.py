"""Splitting documents into retrieval chunks.

Markdown is split on headings first, so a chunk never spans two sections; long
sections are then packed paragraph by paragraph up to a word budget, with a
small overlap. Each chunk remembers its heading path for provenance.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
FRONTMATTER_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.DOTALL)
FENCE_RE = re.compile(r"^\s*(```|~~~)")


@dataclass(frozen=True)
class Chunk:
    ordinal: int
    heading: str  # "Section › Subsection", empty for text before the first heading
    text: str

    @property
    def word_count(self) -> int:
        return len(self.text.split())


def split_frontmatter(text: str) -> tuple[dict[str, str], str]:
    """Strip simple YAML frontmatter (``key: value`` lines) and return it as a dict."""
    match = FRONTMATTER_RE.match(text)
    if not match:
        return {}, text
    meta: dict[str, str] = {}
    for line in match.group(1).splitlines():
        key, sep, value = line.partition(":")
        if sep and key.strip():
            meta[key.strip()] = value.strip().strip("'\"")
    return meta, text[match.end():]


def markdown_sections(text: str) -> list[tuple[list[str], str]]:
    """``[(heading_path, body), ...]`` in document order. Headings inside code fences are ignored."""
    sections: list[tuple[list[str], str]] = []
    path: list[str] = []
    levels: list[int] = []
    buf: list[str] = []
    in_fence = False

    def flush() -> None:
        body = "\n".join(buf).strip()
        if body:
            sections.append((list(path), body))
        buf.clear()

    for line in text.splitlines():
        if FENCE_RE.match(line):
            in_fence = not in_fence
        match = None if in_fence else HEADING_RE.match(line)
        if match:
            flush()
            level, title = len(match.group(1)), match.group(2).strip()
            while levels and levels[-1] >= level:
                levels.pop()
                path.pop()
            levels.append(level)
            path.append(title)
        else:
            buf.append(line)
    flush()
    return sections


def _paragraphs(body: str) -> list[str]:
    return [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]


def _split_long(paragraph: str, max_words: int) -> list[str]:
    words = paragraph.split()
    return [" ".join(words[i : i + max_words]) for i in range(0, len(words), max_words)] or [paragraph]


def pack(paragraphs: list[str], max_words: int, overlap_words: int) -> list[str]:
    """Greedily pack paragraphs into chunks of at most ``max_words``; carry ``overlap_words`` forward."""
    pieces = [
        piece
        for p in paragraphs
        for piece in (_split_long(p, max_words) if len(p.split()) > max_words else [p])
    ]
    chunks: list[str] = []
    current: list[str] = []
    count = 0
    for piece in pieces:
        n = len(piece.split())
        if current and count + n > max_words:
            chunks.append("\n\n".join(current))
            tail = " ".join(" ".join(current).split()[-overlap_words:]) if overlap_words else ""
            current, count = ([tail], len(tail.split())) if tail else ([], 0)
        current.append(piece)
        count += n
    if current:
        chunks.append("\n\n".join(current))
    return chunks


def chunk_markdown(text: str, max_words: int = 220, overlap_words: int = 30) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path, body in markdown_sections(text):
        for piece in pack(_paragraphs(body), max_words, overlap_words):
            chunks.append(Chunk(len(chunks), " › ".join(path), piece))
    return chunks


def chunk_text(text: str, max_words: int = 220, overlap_words: int = 30) -> list[Chunk]:
    return [Chunk(i, "", piece) for i, piece in enumerate(pack(_paragraphs(text), max_words, overlap_words))]


def _page_label(first: int, last: int) -> str:
    return f"p. {first}" if first == last else f"pp. {first}–{last}"


def chunk_pages(pages: list[str], max_words: int = 220, overlap_words: int = 30) -> list[Chunk]:
    """Chunk page-based text (PDFs). Short pages, such as slides, are packed together; long pages are
    split. Each chunk's heading records its page range ("p. 4" or "pp. 4–6") for citation.
    """
    units: list[tuple[int, str]] = []  # (1-based page number, text piece)
    for number, text in enumerate(pages, start=1):
        if not text.strip():
            continue
        long_page = len(text.split()) > max_words
        pieces = pack(_paragraphs(text), max_words, overlap_words) if long_page else [text]
        units.extend((number, piece) for piece in pieces)

    chunks: list[Chunk] = []
    current: list[tuple[int, str]] = []
    count = 0
    for number, piece in units:
        n = len(piece.split())
        if current and count + n > max_words:
            chunks.append(Chunk(len(chunks), _page_label(current[0][0], current[-1][0]),
                                "\n\n".join(p for _, p in current)))
            current, count = [], 0
        current.append((number, piece))
        count += n
    if current:
        chunks.append(Chunk(len(chunks), _page_label(current[0][0], current[-1][0]),
                            "\n\n".join(p for _, p in current)))
    return chunks
