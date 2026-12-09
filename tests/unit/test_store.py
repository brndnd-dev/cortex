"""Tests for the SQLite store and folder ingestion."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from cortex.store.db import Store, StoredDocument
from cortex.store.ingest import ingest_folder


def doc(doc_id: str, scope: str = "s") -> StoredDocument:
    return StoredDocument(doc_id, scope, "/root", f"/root/{doc_id}", "Title", "h", {"k": 1}, "")


def test_upsert_list_delete_cascades(tmp_path: Path) -> None:
    store = Store(tmp_path / "db.sqlite")
    store.upsert_document(doc("s:a"), [(0, "H", "text a", "ha"), (1, "", "more", "hb")])
    store.upsert_document(doc("t:b", "t"), [(0, "", "text b", "hc")])
    assert store.scopes() == {"s": 1, "t": 1}
    assert [c.chunk_id for c in store.list_chunks(["s"])] == ["s:a#0", "s:a#1"]
    assert store.get_document("s:a").metadata == {"k": 1}
    store.upsert_document(doc("s:a"), [(0, "", "replaced", "hd")])  # replace drops old chunks
    assert [c.text for c in store.list_chunks(["s"])] == ["replaced"]
    store.delete_scope("s")
    assert store.list_chunks(["s"]) == [] and store.scopes() == {"t": 1}


def test_embeddings_roundtrip_and_prune(tmp_path: Path) -> None:
    store = Store(tmp_path / "db.sqlite")
    store.upsert_document(doc("s:a"), [(0, "", "x", "keep")])
    store.put_embeddings({"keep": np.ones(3, np.float32), "gone": np.zeros(3, np.float32)}, "m")
    got = store.get_embeddings(["keep", "gone", "missing"], "m")
    assert set(got) == {"keep", "gone"} and got["keep"].tolist() == [1.0, 1.0, 1.0]
    assert store.get_embeddings(["keep"], "other-model") == {}
    assert store.prune_embeddings(["keep"], "m") == 1
    assert set(store.get_embeddings(["keep", "gone"], "m")) == {"keep"}


def test_ingest_sync(tmp_path: Path, notes_dir: Path) -> None:
    store = Store(tmp_path / "db.sqlite")
    first = ingest_folder(store, notes_dir, "notes", max_words=40, overlap_words=5)
    assert sorted(first.added) == ["cooking/bread.txt", "ml/metrics.md", "ml/ranking.md"]  # .hidden skipped
    assert store.get_document("notes:ml/ranking.md").title == "Learning to rank"  # from frontmatter
    headings = {c.heading for c in store.list_chunks(["notes"])}
    assert "Reciprocal rank fusion" in headings  # the "# Learning to rank" title is not repeated

    again = ingest_folder(store, notes_dir, "notes")
    assert len(again.unchanged) == 3 and not again.added and not again.updated

    new_text = "# Metrics\n\nMRR rewards the first relevant hit.\n"
    (notes_dir / "ml/metrics.md").write_text(new_text, encoding="utf-8")
    (notes_dir / "cooking/bread.txt").unlink()
    (notes_dir / "bad.txt").write_bytes(b"\xff\xfe\x00bad")
    third = ingest_folder(store, notes_dir, "notes")
    assert third.updated == ["ml/metrics.md"] and third.removed == ["cooking/bread.txt"]
    assert third.skipped == ["bad.txt"]
    assert store.get_document("notes:cooking/bread.txt") is None


def test_ingest_validation(tmp_path: Path, notes_dir: Path) -> None:
    store = Store(tmp_path / "db.sqlite")
    with pytest.raises(ValueError):
        ingest_folder(store, notes_dir, "bad:scope")
    with pytest.raises(NotADirectoryError):
        ingest_folder(store, notes_dir / "missing", "notes")


def test_strip_title() -> None:
    from cortex.store.ingest import strip_title

    assert strip_title("Notes › Setup", "Notes") == "Setup"
    assert strip_title("Notes", "Notes") == ""
    assert strip_title("Other › Setup", "Notes") == "Other › Setup"
