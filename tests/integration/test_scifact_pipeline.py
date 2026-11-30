"""End-to-end Phase 1 pipeline tests on a synthetic SciFact archive."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cortex.data.beir_scifact import (
    MANIFEST_FILE,
    DatasetValidationError,
    load_processed,
    main,
    prepare_scifact,
)


def processed(cfg) -> Path:
    return Path(cfg["paths"]["processed_dir"])


def test_pipeline_produces_files_and_manifest(scifact_config, make_scifact_zip) -> None:
    manifest = prepare_scifact(scifact_config, archive=make_scifact_zip())
    out = processed(scifact_config)

    for name in ["corpus.jsonl", "queries_train.jsonl", "queries_test.jsonl",
                 "qrels_train.tsv", "qrels_test.tsv", MANIFEST_FILE]:
        assert (out / name).is_file(), name
    assert (Path(scifact_config["paths"]["raw_dir"]) / "scifact.zip").is_file()

    counts = manifest["counts"]
    assert counts["documents"] == 4
    assert counts["splits"]["train"]["queries"] == 2
    assert counts["splits"]["train"]["qrels"] == 3
    assert counts["splits"]["test"]["queries"] == 1
    assert counts["queries_unassigned"] == 1
    assert manifest["unassigned_query_ids"] == ["99"]
    assert manifest["validation"]["passed"] is True
    assert len(manifest["archive"]["sha256"]) == 64
    assert set(manifest["processed_files"]) == {
        "corpus.jsonl", "queries_train.jsonl", "queries_test.jsonl", "qrels_train.tsv", "qrels_test.tsv"
    }
    on_disk = json.loads((out / MANIFEST_FILE).read_text(encoding="utf-8"))
    assert on_disk["counts"] == counts


def test_round_trip_preserves_ids_and_splits(scifact_config, make_scifact_zip) -> None:
    prepare_scifact(scifact_config, archive=make_scifact_zip())
    ds = load_processed(processed(scifact_config))

    assert ds.document_ids == ["4983", "007", "5836", "7912"]
    assert ds.documents["007"].metadata == {"year": 2001}
    assert ds.documents["007"].source == "beir/scifact"
    assert set(ds.queries["train"]) == {"0", "1"}
    assert set(ds.queries["test"]) == {"13"}
    assert all(q.split == "train" for q in ds.queries["train"].values())
    assert ds.qrels["train"]["0"] == {"4983": 1, "007": 1}
    assert ds.qrels["test"] == {"13": {"7912": 1}}


def test_split_integrity(scifact_config, make_scifact_zip) -> None:
    prepare_scifact(scifact_config, archive=make_scifact_zip())
    ds = load_processed(processed(scifact_config))
    train, test = set(ds.queries["train"]), set(ds.queries["test"])
    assert train.isdisjoint(test)
    for split in ("train", "test"):
        assert set(ds.qrels[split]) == set(ds.queries[split])
        for docs in ds.qrels[split].values():
            assert set(docs) <= set(ds.documents)


def test_rejects_qrels_with_unknown_document(scifact_config, make_scifact_zip) -> None:
    archive = make_scifact_zip(test=[("13", "does-not-exist", 1)])
    with pytest.raises(DatasetValidationError, match="unknown documents"):
        prepare_scifact(scifact_config, archive=archive)


def test_rejects_qrels_with_unknown_query(scifact_config, make_scifact_zip) -> None:
    archive = make_scifact_zip(train=[("404", "4983", 1)])
    with pytest.raises(DatasetValidationError, match="unknown queries"):
        prepare_scifact(scifact_config, archive=archive)


def test_rejects_train_test_overlap(scifact_config, make_scifact_zip) -> None:
    archive = make_scifact_zip(test=[("0", "7912", 1)])
    with pytest.raises(DatasetValidationError, match="both train and test"):
        prepare_scifact(scifact_config, archive=archive)


def test_rerun_is_reproducible(scifact_config, make_scifact_zip) -> None:
    archive = make_scifact_zip()
    first = prepare_scifact(scifact_config, archive=archive)
    second = prepare_scifact(scifact_config, archive=archive)
    assert first["processed_files"] == second["processed_files"]
    assert first["archive"]["sha256"] == second["archive"]["sha256"]


def test_checksum_mismatch_detected(scifact_config, make_scifact_zip) -> None:
    prepare_scifact(scifact_config, archive=make_scifact_zip())
    path = processed(scifact_config) / "qrels_test.tsv"
    path.write_text(path.read_text(encoding="utf-8") + "13\t4983\t1\n", encoding="utf-8")
    with pytest.raises(DatasetValidationError, match="Checksum mismatch"):
        load_processed(processed(scifact_config))


def test_expected_archive_sha_enforced(scifact_config, make_scifact_zip) -> None:
    scifact_config["dataset"]["archive_sha256"] = "0" * 64
    with pytest.raises(DatasetValidationError, match="SHA-256 mismatch"):
        prepare_scifact(scifact_config, archive=make_scifact_zip())


def test_cli_with_local_archive(tmp_path: Path, make_scifact_zip, capsys) -> None:
    cfg = tmp_path / "cfg.toml"
    cfg.write_text(
        f"""
[paths]
raw_dir = "{(tmp_path / 'raw').as_posix()}"
processed_dir = "{(tmp_path / 'processed').as_posix()}"
[dataset]
name = "scifact"
source_url = "https://example.invalid/scifact.zip"
""",
        encoding="utf-8",
    )
    assert main(["--config", str(cfg), "--archive", str(make_scifact_zip())]) == 0
    assert "documents:           4" in capsys.readouterr().out
