"""Text extraction from PDF files (lecture slides, papers, exported reports) using pypdf.

Only the embedded text layer is read. Scanned PDFs without a text layer yield no
text and are skipped by ingestion (OCR is not supported yet).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

GENERIC_TITLES = {"", "untitled", "powerpoint presentation", "presentation", "slide 1", "microsoft word"}
_SPACE_RE = re.compile(r"[ \t ]+")
_BLANKS_RE = re.compile(r"\n\s*\n+")
# Lone surrogates and control characters that some PDFs' text layers produce; they break UTF-8 encoding.
_BAD_CHARS_RE = re.compile("[\ud800-\udfff\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


class PdfError(ValueError):
    """The PDF could not be read (corrupt, or encrypted with a password)."""


@dataclass
class PdfText:
    pages: list[str]  # one entry per page, in order; empty string for pages without text
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def has_text(self) -> bool:
        return any(p.strip() for p in self.pages)


def clean_text(text: str) -> str:
    """Normalize spacing and join hyphenated line breaks; keep paragraph breaks."""
    text = _BAD_CHARS_RE.sub("", text.replace("\r\n", "\n").replace("\r", "\n"))
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    lines = [_SPACE_RE.sub(" ", line).strip() for line in text.split("\n")]
    return _BLANKS_RE.sub("\n\n", "\n".join(lines)).strip()


def extract_pdf(path: str | Path) -> PdfText:
    """Extract per-page text and document metadata from a PDF."""
    import pypdf  # imported lazily: only needed when PDFs are ingested

    try:
        reader = pypdf.PdfReader(str(path))
        if reader.is_encrypted and not reader.decrypt(""):
            raise PdfError("encrypted PDF (password required)")
        pages = [clean_text(page.extract_text() or "") for page in reader.pages]
        info: Any = reader.metadata or {}
        title = str(info.get("/Title") or "").strip()
    except PdfError:
        raise
    except Exception as exc:  # noqa: BLE001 - pypdf raises many types for malformed files
        raise PdfError(f"unreadable PDF: {exc}") from exc
    return PdfText(
        pages=pages,
        metadata={
            "page_count": len(pages),
            "pages_without_text": sum(1 for p in pages if not p.strip()),
            "pdf_title": title,
            "extraction": f"pypdf {pypdf.__version__} text layer",
        },
    )


def pdf_title(path: Path, pdf: PdfText) -> str:
    """The PDF's embedded title unless it is generic or a file path; otherwise the file name."""
    title = str(pdf.metadata.get("pdf_title", "")).strip()
    looks_like_path = "\\" in title or "/" in title or title.lower().endswith((".pdf", ".pptx", ".docx"))
    if title.lower() in GENERIC_TITLES or looks_like_path or len(title) < 3:
        return path.stem.replace("_", " ").replace("-", " ")
    return title
