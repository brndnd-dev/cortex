"""Shared fixtures: a small synthetic SciFact-format archive."""

from __future__ import annotations

import json
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

DEFAULT_CORPUS = [
    {
        "_id": "4983",
        "title": "Microstructural development",
        "text": "Alterations of the architecture.",
        "metadata": {},
    },
    {"_id": "007", "title": "", "text": "Leading-zero identifier document.", "metadata": {"year": 2001}},
    {"_id": "5836", "title": "Myelodysplasia", "text": "Myelodysplastic syndromes.", "metadata": {}},
    {"_id": "7912", "title": "BC1 RNA", "text": "Neuronal RNA function.", "metadata": {}},
]
DEFAULT_QUERIES = [
    {"_id": "0", "text": "0-dimensional biomaterials show inductive properties.", "metadata": {}},
    {"_id": "1", "text": "5% of perinatal mortality is due to low birth weight.", "metadata": {}},
    {"_id": "13", "text": "BC1 RNA has a neuronal function.", "metadata": {}},
    {"_id": "99", "text": "A query with no relevance judgments.", "metadata": {}},
]
DEFAULT_TRAIN = [("0", "4983", 1), ("0", "007", 1), ("1", "5836", 1)]
DEFAULT_TEST = [("13", "7912", 1)]

Rows = list[tuple[str, str, Any]]


def _jsonl(records: list[dict[str, Any]]) -> str:
    return "".join(json.dumps(r) + "\n" for r in records)


def _tsv(rows: Rows, header: bool = True) -> str:
    lines = ["query-id\tcorpus-id\tscore"] if header else []
    lines += [f"{q}\t{d}\t{s}" for q, d, s in rows]
    return "\n".join(lines) + "\n"


@pytest.fixture
def make_scifact_zip(tmp_path: Path) -> Callable[..., Path]:
    """Factory building a BEIR-layout zip (``scifact/...``) and returning its path."""

    def _make(
        corpus: list[dict[str, Any]] | None = None,
        queries: list[dict[str, Any]] | None = None,
        train: Rows | None = None,
        test: Rows | None = None,
        name: str = "fixture.zip",
    ) -> Path:
        path = tmp_path / name
        with zipfile.ZipFile(path, "w") as zf:
            zf.writestr("scifact/corpus.jsonl", _jsonl(DEFAULT_CORPUS if corpus is None else corpus))
            zf.writestr("scifact/queries.jsonl", _jsonl(DEFAULT_QUERIES if queries is None else queries))
            zf.writestr("scifact/qrels/train.tsv", _tsv(DEFAULT_TRAIN if train is None else train))
            zf.writestr("scifact/qrels/test.tsv", _tsv(DEFAULT_TEST if test is None else test))
        return path

    return _make


@pytest.fixture
def scifact_config(tmp_path: Path) -> dict[str, Any]:
    """Config pointing raw/processed dirs into ``tmp_path``."""
    return {
        "paths": {"raw_dir": str(tmp_path / "raw"), "processed_dir": str(tmp_path / "processed")},
        "dataset": {
            "name": "scifact",
            "source_url": "https://example.invalid/scifact.zip",
            "archive_sha256": "",
            "split_train": "train",
            "split_test": "test",
            "scope": "scifact",
        },
        "_meta": {"project_root": str(tmp_path)},
    }


class FakeEncoder:
    """Deterministic bag-of-words hashing encoder standing in for a SentenceTransformer."""

    def __init__(self, dim: int = 64) -> None:
        self.dim = dim
        self.calls = 0

    def encode(self, sentences: list[str], **kwargs: Any) -> Any:
        import zlib

        import numpy as np

        self.calls += 1
        out = np.zeros((len(sentences), self.dim), dtype=np.float32)
        for i, s in enumerate(sentences):
            for word in s.lower().split():
                out[i, zlib.crc32(word.strip(".,").encode()) % self.dim] += 1.0
        return out


@pytest.fixture
def fake_encoder() -> FakeEncoder:
    return FakeEncoder()
