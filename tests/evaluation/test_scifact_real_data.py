"""Integrity checks on the real downloaded SciFact data.

Skipped until ``python -m cortex.data.beir_scifact`` has been run.
Published counts are checked as a sanity test only; the pipeline itself
records actual counts rather than hardcoding them.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cortex.config.settings import load_config, resolve_path
from cortex.data.beir_scifact import MANIFEST_FILE, load_processed

CONFIG = load_config("configs/scifact.toml")
PROCESSED = resolve_path(CONFIG, CONFIG["paths"]["processed_dir"])

pytestmark = [
    pytest.mark.real_data,
    pytest.mark.skipif(not (PROCESSED / MANIFEST_FILE).is_file(), reason="SciFact not prepared"),
]

# Published BEIR SciFact statistics (Thakur et al., 2021).
PUBLISHED_DOCUMENTS = 5183
PUBLISHED_TEST_QUERIES = 300


@pytest.fixture(scope="module")
def dataset():
    return load_processed(PROCESSED, verify=True)


def test_counts_match_published(dataset) -> None:
    assert len(dataset.documents) == PUBLISHED_DOCUMENTS
    assert len(dataset.queries["test"]) == PUBLISHED_TEST_QUERIES
    assert len(dataset.queries["train"]) > 0


def test_manifest_counts_match_loaded(dataset) -> None:
    manifest = json.loads((Path(PROCESSED) / MANIFEST_FILE).read_text(encoding="utf-8"))
    assert manifest["counts"]["documents"] == len(dataset.documents)
    for split in ("train", "test"):
        assert manifest["counts"]["splits"][split]["queries"] == len(dataset.queries[split])
    assert manifest["validation"]["passed"] is True


def test_real_split_integrity(dataset) -> None:
    assert set(dataset.queries["train"]).isdisjoint(dataset.queries["test"])
    for split in ("train", "test"):
        assert set(dataset.qrels[split]) == set(dataset.queries[split])
        for docs in dataset.qrels[split].values():
            assert docs and set(docs) <= dataset.documents.keys()


def test_identifiers_are_strings(dataset) -> None:
    assert all(isinstance(d, str) for d in dataset.documents)
    assert all(isinstance(q, str) for split in dataset.queries.values() for q in split)
