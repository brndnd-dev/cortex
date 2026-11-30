"""Unit tests for SciFact file parsing and archive extraction."""

from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

from cortex.config.settings import ConfigError, load_config, resolve_path
from cortex.data.beir_scifact import (
    DatasetValidationError,
    extract_archive,
    parse_corpus,
    parse_qrels,
    parse_queries,
)


def write(path: Path, content: str) -> Path:
    path.write_text(content, encoding="utf-8")
    return path


# ---- corpus ----------------------------------------------------------------


def test_parse_corpus_preserves_ids_and_fields(tmp_path: Path) -> None:
    p = write(
        tmp_path / "corpus.jsonl",
        '{"_id": "007", "title": "T", "text": "Body", "metadata": {"year": 2001}}\n'
        '{"_id": 42, "title": null, "text": "Numeric id"}\n',
    )
    docs = parse_corpus(p, scope="s1")
    assert list(docs) == ["007", "42"]  # leading zeros kept, ints become strings, order kept
    assert docs["007"].title == "T" and docs["007"].text == "Body"
    assert docs["007"].metadata == {"year": 2001}
    assert docs["007"].scope == "s1"
    assert docs["42"].title == ""
    assert docs["007"].full_text == "T Body"
    assert docs["42"].full_text == "Numeric id"


def test_parse_corpus_rejects_duplicate_ids(tmp_path: Path) -> None:
    p = write(tmp_path / "corpus.jsonl", '{"_id": "1", "text": "a"}\n{"_id": "1", "text": "b"}\n')
    with pytest.raises(DatasetValidationError, match="duplicate document id"):
        parse_corpus(p)


def test_parse_corpus_rejects_missing_id(tmp_path: Path) -> None:
    p = write(tmp_path / "corpus.jsonl", '{"title": "x", "text": "y"}\n')
    with pytest.raises(DatasetValidationError, match="missing '_id'"):
        parse_corpus(p)


def test_parse_corpus_reports_bad_json_line(tmp_path: Path) -> None:
    p = write(tmp_path / "corpus.jsonl", '{"_id": "1", "text": "a"}\n{not json}\n')
    with pytest.raises(DatasetValidationError, match=r"corpus.jsonl:2"):
        parse_corpus(p)


def test_parse_corpus_rejects_empty(tmp_path: Path) -> None:
    p = write(tmp_path / "corpus.jsonl", "\n")
    with pytest.raises(DatasetValidationError, match="empty"):
        parse_corpus(p)


# ---- queries ---------------------------------------------------------------


def test_parse_queries(tmp_path: Path) -> None:
    p = write(tmp_path / "queries.jsonl", '{"_id": "0", "text": " Claim A "}\n{"_id": "10", "text": "B"}\n')
    q = parse_queries(p)
    assert list(q) == ["0", "10"]
    assert q["0"]["text"] == "Claim A"


def test_parse_queries_rejects_empty_text_and_duplicates(tmp_path: Path) -> None:
    with pytest.raises(DatasetValidationError, match="empty text"):
        parse_queries(write(tmp_path / "a.jsonl", '{"_id": "0", "text": ""}\n'))
    with pytest.raises(DatasetValidationError, match="duplicate query id"):
        parse_queries(write(tmp_path / "b.jsonl", '{"_id": "0", "text": "a"}\n{"_id": "0", "text": "b"}\n'))


# ---- qrels -----------------------------------------------------------------


def test_parse_qrels_with_and_without_header(tmp_path: Path) -> None:
    with_header = parse_qrels(write(tmp_path / "a.tsv", "query-id\tcorpus-id\tscore\n0\t007\t1\n1\t5\t2\n"))
    without = parse_qrels(write(tmp_path / "b.tsv", "0\t007\t1\n1\t5\t2\n"))
    assert with_header == without
    assert with_header[0].document_id == "007"
    assert with_header[1].relevance == 2


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("0\t1\n", "expected 3 columns"),
        ("0\t1\t1\n0\t2\tx\n", "must be an integer"),
        ("0\t1\t1\n0\t1\t1\n", "duplicate qrel"),
    ],
)
def test_parse_qrels_errors(tmp_path: Path, content: str, message: str) -> None:
    with pytest.raises(DatasetValidationError, match=message):
        parse_qrels(write(tmp_path / "q.tsv", content))


# ---- archive ---------------------------------------------------------------


def test_extract_strips_top_level_folder(tmp_path: Path, make_scifact_zip) -> None:
    out = extract_archive(make_scifact_zip(), tmp_path / "raw")
    assert (out / "corpus.jsonl").is_file()
    assert (out / "qrels" / "test.tsv").is_file()
    assert not (out / "scifact").exists()


def test_extract_rejects_path_traversal(tmp_path: Path) -> None:
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as zf:
        zf.writestr("../evil.txt", "x")
    with pytest.raises(DatasetValidationError, match="Unsafe path"):
        extract_archive(bad, tmp_path / "raw")


def test_extract_rejects_non_zip(tmp_path: Path) -> None:
    with pytest.raises(DatasetValidationError, match="Not a valid zip"):
        extract_archive(write(tmp_path / "x.zip", "not a zip"), tmp_path / "raw")


# ---- config ----------------------------------------------------------------


def test_project_config_loads_with_tomllib() -> None:
    cfg = load_config("configs/scifact.toml")
    assert cfg["dataset"]["name"] == "scifact"
    assert cfg["preprocessing"]["token_pattern"] == r"\b\w+\b"
    assert cfg["experiment"]["random_seed"] == 42
    raw = resolve_path(cfg, cfg["paths"]["raw_dir"])
    assert raw.is_absolute() and raw.parts[-2:] == ("raw", "scifact")


def test_missing_and_invalid_config(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "nope.toml")
    with pytest.raises(ConfigError, match="Invalid TOML"):
        load_config(write(tmp_path / "bad.toml", "[x\n"))
