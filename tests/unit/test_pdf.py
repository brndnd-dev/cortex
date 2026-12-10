"""Tests for PDF text extraction, page-aware chunking and PDF ingestion."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("pypdf")

from pdf_helpers import make_pdf  # noqa: E402

from cortex.store.chunking import chunk_pages  # noqa: E402
from cortex.store.db import Store  # noqa: E402
from cortex.store.ingest import ingest_folder  # noqa: E402
from cortex.store.pdf import PdfError, extract_pdf, pdf_title  # noqa: E402


def test_extract_pages_and_metadata(tmp_path: Path) -> None:
    path = make_pdf(
        tmp_path / "lecture.pdf",
        [["Gradient boosting", "builds shallow trees"], [], ["Cross validation folds"]],
        title="Lecture 7: Boosting",
    )
    pdf = extract_pdf(path)
    assert len(pdf.pages) == 3 and pdf.has_text
    assert "Gradient boosting" in pdf.pages[0] and "shallow trees" in pdf.pages[0]
    assert pdf.pages[1] == ""
    assert pdf.metadata["page_count"] == 3 and pdf.metadata["pages_without_text"] == 1
    assert pdf.metadata["extraction"].startswith("pypdf")
    assert pdf_title(path, pdf) == "Lecture 7: Boosting"


def test_generic_title_falls_back_to_file_name(tmp_path: Path) -> None:
    path = make_pdf(tmp_path / "cs4320_week_3-slides.pdf", [["x"]], title="PowerPoint Presentation")
    assert pdf_title(path, extract_pdf(path)) == "cs4320 week 3 slides"


def test_unreadable_pdf_raises(tmp_path: Path) -> None:
    bad = tmp_path / "bad.pdf"
    bad.write_bytes(b"not a pdf at all")
    with pytest.raises(PdfError):
        extract_pdf(bad)


def test_chunk_pages_packs_slides_and_labels_page_ranges() -> None:
    pages = ["one two three", "", "four five", " ".join(f"w{i}" for i in range(25))]
    chunks = chunk_pages(pages, max_words=10, overlap_words=0)
    assert chunks[0].heading == "pp. 1–3" and chunks[0].text == "one two three\n\nfour five"
    assert [c.heading for c in chunks[1:]] == ["p. 4", "p. 4", "p. 4"]  # long page split, same page label
    assert chunk_pages(["solo"], 10, 0)[0].heading == "p. 1"


def test_ingest_pdfs(tmp_path: Path) -> None:
    root = tmp_path / "course"
    root.mkdir()
    make_pdf(root / "week1.pdf", [["Reciprocal rank fusion combines rankings"], ["NDCG rewards the top"]])
    make_pdf(root / "scanned.pdf", [[], []])
    (root / "broken.pdf").write_bytes(b"%PDF-1.4 garbage")
    store = Store(tmp_path / "db.sqlite")
    report = ingest_folder(store, root, "course", max_words=50, overlap_words=0)
    assert report.added == ["week1.pdf"]
    assert set(report.skipped) == {"scanned.pdf", "broken.pdf"}
    assert "no text layer" in report.skip_reasons["scanned.pdf"]
    doc = store.get_document("course:week1.pdf")
    assert doc.metadata["kind"] == "pdf" and doc.metadata["page_count"] == 2
    chunks = store.list_chunks(["course"])
    assert len(chunks) == 1 and chunks[0].heading == "pp. 1–2"
    assert ingest_folder(store, root, "course").unchanged == ["week1.pdf"]  # unchanged bytes → skipped


def test_clean_text_removes_surrogates_and_control_chars() -> None:
    from cortex.store.pdf import clean_text

    dirty = "Font\ud80c data\x00 here\r\nhyphen-\nated   words\n\n\n\nnext"
    cleaned = clean_text(dirty)
    cleaned.encode("utf-8")  # must not raise
    assert cleaned == "Font data here\nhyphenated words\n\nnext"
