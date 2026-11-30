"""BEIR SciFact dataset pipeline.

Downloads the official BEIR SciFact archive (without the ``beir`` package),
parses the corpus, queries, and qrels, validates them, and writes processed
files plus a provenance manifest.

Usage::

    python -m cortex.data.beir_scifact [--config configs/scifact.toml]
                                       [--archive path/to/scifact.zip]
                                       [--force-download]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import platform
import shutil
import statistics
import sys
import urllib.request
import zipfile
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

from cortex import __version__
from cortex.config.settings import load_config, resolve_path
from cortex.data.schemas import Document, Query, RelevanceJudgment

logger = logging.getLogger(__name__)

SOURCE_NAME = "beir/scifact"
ARCHIVE_NAME = "scifact.zip"
CORPUS_FILE = "corpus.jsonl"
QUERIES_FILE = "queries.jsonl"
QRELS_DIR = "qrels"
MANIFEST_FILE = "dataset_manifest.json"
QRELS_HEADER = ("query_id", "document_id", "relevance")


class DatasetValidationError(ValueError):
    """Raised when dataset files are malformed or inconsistent."""


@dataclass
class ScifactDataset:
    """Parsed SciFact data with official splits.

    ``documents`` preserves corpus file order. ``qrels`` maps
    split -> query_id -> document_id -> relevance.
    """

    documents: dict[str, Document]
    queries: dict[str, dict[str, Query]]
    qrels: dict[str, dict[str, dict[str, int]]]
    unassigned_query_ids: list[str] = field(default_factory=list)

    @property
    def document_ids(self) -> list[str]:
        return list(self.documents)

    @property
    def splits(self) -> list[str]:
        return list(self.queries)


# --------------------------------------------------------------------------- #
# Files and download
# --------------------------------------------------------------------------- #


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _use_system_trust_store() -> None:
    """Use the OS certificate store if ``truststore`` is installed (helps on Windows)."""
    try:
        import truststore

        truststore.inject_into_ssl()
    except ImportError:
        pass


def download_archive(url: str, dest: Path, *, force: bool = False, timeout: int = 60) -> Path:
    """Download ``url`` to ``dest`` unless it already exists (or ``force``)."""
    if dest.exists() and not force:
        logger.info("Using existing archive %s", dest)
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    _use_system_trust_store()
    tmp = dest.with_suffix(dest.suffix + ".part")
    logger.info("Downloading %s", url)
    request = urllib.request.Request(url, headers={"User-Agent": f"cortex/{__version__}"})
    with urllib.request.urlopen(request, timeout=timeout) as response, tmp.open("wb") as out:
        shutil.copyfileobj(response, out)
    tmp.replace(dest)
    return dest


def extract_archive(archive: Path, raw_dir: Path) -> Path:
    """Extract the archive into ``raw_dir``, stripping a single top-level folder.

    Returns ``raw_dir``. Rejects members that would escape ``raw_dir``.
    """
    if not zipfile.is_zipfile(archive):
        raise DatasetValidationError(f"Not a valid zip archive: {archive}")
    raw_dir.mkdir(parents=True, exist_ok=True)
    root = raw_dir.resolve()
    with zipfile.ZipFile(archive) as zf:
        members = [m for m in zf.infolist() if not m.is_dir()]
        names = [PurePosixPath(m.filename.replace("\\", "/")) for m in members]
        for member, name in zip(members, names, strict=True):
            if name.is_absolute() or ".." in name.parts or ":" in name.parts[0]:
                raise DatasetValidationError(f"Unsafe path in archive: {member.filename}")
        top_levels = {n.parts[0] for n in names if len(n.parts) > 1}
        strip = len(top_levels) == 1 and all(len(n.parts) > 1 for n in names)
        for member, name in zip(members, names, strict=True):
            parts = name.parts[1:] if strip else name.parts
            if not parts or parts[0].startswith("__MACOSX"):
                continue
            target = (raw_dir / Path(*parts)).resolve()
            if not target.is_relative_to(root):
                raise DatasetValidationError(f"Unsafe path in archive: {member.filename}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member) as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)
    return raw_dir


# --------------------------------------------------------------------------- #
# Parsing
# --------------------------------------------------------------------------- #


def read_jsonl(path: Path) -> Iterator[tuple[int, dict[str, Any]]]:
    """Yield ``(line_number, record)`` for each non-blank line."""
    with path.open(encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise DatasetValidationError(f"{path.name}:{line_no}: invalid JSON ({exc})") from exc
            if not isinstance(record, dict):
                raise DatasetValidationError(f"{path.name}:{line_no}: expected a JSON object")
            yield line_no, record


def _record_id(record: dict[str, Any], path: Path, line_no: int) -> str:
    raw = record.get("_id")
    if raw is None or str(raw).strip() == "":
        raise DatasetValidationError(f"{path.name}:{line_no}: missing '_id'")
    return str(raw)


def parse_corpus(path: Path, *, source: str = SOURCE_NAME, scope: str = "scifact") -> dict[str, Document]:
    """Parse BEIR ``corpus.jsonl``. Document IDs are preserved as strings."""
    documents: dict[str, Document] = {}
    for line_no, record in read_jsonl(path):
        doc_id = _record_id(record, path, line_no)
        if doc_id in documents:
            raise DatasetValidationError(f"{path.name}:{line_no}: duplicate document id {doc_id!r}")
        metadata = record.get("metadata") or {}
        documents[doc_id] = Document(
            document_id=doc_id,
            title=str(record.get("title") or ""),
            text=str(record.get("text") or ""),
            source=source,
            scope=scope,
            metadata=dict(metadata) if isinstance(metadata, dict) else {"raw": metadata},
        )
    if not documents:
        raise DatasetValidationError(f"{path.name}: corpus is empty")
    return documents


def parse_queries(path: Path) -> dict[str, dict[str, Any]]:
    """Parse BEIR ``queries.jsonl`` into ``{query_id: {"text", "metadata"}}``."""
    queries: dict[str, dict[str, Any]] = {}
    for line_no, record in read_jsonl(path):
        qid = _record_id(record, path, line_no)
        if qid in queries:
            raise DatasetValidationError(f"{path.name}:{line_no}: duplicate query id {qid!r}")
        text = str(record.get("text") or "").strip()
        if not text:
            raise DatasetValidationError(f"{path.name}:{line_no}: query {qid!r} has empty text")
        metadata = record.get("metadata") or {}
        queries[qid] = {
            "text": text,
            "metadata": dict(metadata) if isinstance(metadata, dict) else {"raw": metadata},
        }
    return queries


def parse_qrels(path: Path) -> list[RelevanceJudgment]:
    """Parse a BEIR qrels TSV (``query-id  corpus-id  score``, header optional)."""
    judgments: list[RelevanceJudgment] = []
    seen: set[tuple[str, str]] = set()
    with path.open(encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh, delimiter="\t")
        for line_no, row in enumerate(reader, start=1):
            if not row or all(not cell.strip() for cell in row):
                continue
            if len(row) != 3:
                raise DatasetValidationError(f"{path.name}:{line_no}: expected 3 columns, got {len(row)}")
            qid, doc_id, score = (cell.strip() for cell in row)
            try:
                relevance = int(score)
            except ValueError:
                if line_no == 1:  # header row
                    continue
                raise DatasetValidationError(
                    f"{path.name}:{line_no}: relevance must be an integer, got {score!r}"
                ) from None
            key = (qid, doc_id)
            if key in seen:
                raise DatasetValidationError(f"{path.name}:{line_no}: duplicate qrel {key}")
            seen.add(key)
            judgments.append(RelevanceJudgment(qid, doc_id, relevance))
    return judgments


# --------------------------------------------------------------------------- #
# Dataset construction and validation
# --------------------------------------------------------------------------- #


def build_dataset(
    raw_dir: Path,
    *,
    splits: tuple[str, ...] = ("train", "test"),
    source: str = SOURCE_NAME,
    scope: str = "scifact",
) -> tuple[ScifactDataset, dict[str, Any]]:
    """Parse raw files, assign queries to official splits, and validate.

    A query's split is determined by the qrels file that references it.
    Raises ``DatasetValidationError`` if any integrity check fails.
    Returns the dataset and a validation report.
    """
    required = [raw_dir / CORPUS_FILE, raw_dir / QUERIES_FILE] + [
        raw_dir / QRELS_DIR / f"{s}.tsv" for s in splits
    ]
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise DatasetValidationError(f"Missing dataset files: {missing}")

    documents = parse_corpus(raw_dir / CORPUS_FILE, source=source, scope=scope)
    raw_queries = parse_queries(raw_dir / QUERIES_FILE)
    split_judgments = {s: parse_qrels(raw_dir / QRELS_DIR / f"{s}.tsv") for s in splits}

    errors: list[str] = []
    warnings: list[str] = []

    # Qrels must reference known documents and queries.
    for split, judgments in split_judgments.items():
        bad_docs = sorted({j.document_id for j in judgments if j.document_id not in documents})
        bad_queries = sorted({j.query_id for j in judgments if j.query_id not in raw_queries})
        if bad_docs:
            errors.append(f"{split} qrels reference {len(bad_docs)} unknown documents: {bad_docs[:10]}")
        if bad_queries:
            errors.append(f"{split} qrels reference {len(bad_queries)} unknown queries: {bad_queries[:10]}")
        if not judgments:
            errors.append(f"{split} qrels are empty")

    # Train/test query sets must be disjoint.
    split_qids = {s: {j.query_id for j in js} for s, js in split_judgments.items()}
    for i, a in enumerate(splits):
        for b in splits[i + 1 :]:
            overlap = split_qids[a] & split_qids[b]
            if overlap:
                errors.append(f"{len(overlap)} queries appear in both {a} and {b}: {sorted(overlap)[:10]}")

    if errors:
        raise DatasetValidationError("Dataset validation failed:\n  - " + "\n  - ".join(errors))

    # Build split-specific structures, preserving queries.jsonl order.
    queries: dict[str, dict[str, Query]] = {s: {} for s in splits}
    qid_to_split = {qid: s for s, qids in split_qids.items() for qid in qids}
    unassigned: list[str] = []
    for qid, rec in raw_queries.items():
        assigned = qid_to_split.get(qid)
        if assigned is None:
            unassigned.append(qid)
            continue
        queries[assigned][qid] = Query(qid, rec["text"], assigned, source, rec["metadata"])

    qrels: dict[str, dict[str, dict[str, int]]] = {s: {} for s in splits}
    for split, judgments in split_judgments.items():
        for j in judgments:
            qrels[split].setdefault(j.query_id, {})[j.document_id] = j.relevance

    # Non-fatal observations.
    empty_text = sum(1 for d in documents.values() if not d.text.strip())
    empty_title = sum(1 for d in documents.values() if not d.title.strip())
    if empty_text:
        warnings.append(f"{empty_text} documents have empty text")
    if empty_title:
        warnings.append(f"{empty_title} documents have empty titles")
    if unassigned:
        warnings.append(f"{len(unassigned)} queries have no qrels in any split and were excluded")
    for split, judgments in split_judgments.items():
        non_positive = sum(1 for j in judgments if j.relevance <= 0)
        if non_positive:
            warnings.append(f"{split} qrels contain {non_positive} judgments with relevance <= 0")

    dataset = ScifactDataset(documents, queries, qrels, unassigned)
    report = {
        "passed": True,
        "checks": [
            "unique document ids",
            "unique query ids",
            "non-empty query text",
            "qrels reference existing documents",
            "qrels reference existing queries",
            "no duplicate qrels within a split",
            "train/test query sets are disjoint",
        ],
        "errors": [],
        "warnings": warnings,
    }
    return dataset, report


def compute_counts(dataset: ScifactDataset) -> dict[str, Any]:
    """Summary statistics recorded in the manifest."""
    counts: dict[str, Any] = {
        "documents": len(dataset.documents),
        "queries_unassigned": len(dataset.unassigned_query_ids),
        "splits": {},
    }
    for split in dataset.splits:
        per_query = [len(docs) for docs in dataset.qrels[split].values()]
        relevance_values: dict[str, int] = {}
        for docs in dataset.qrels[split].values():
            for rel in docs.values():
                relevance_values[str(rel)] = relevance_values.get(str(rel), 0) + 1
        counts["splits"][split] = {
            "queries": len(dataset.queries[split]),
            "qrels": sum(per_query),
            "relevant_docs_per_query_mean": round(statistics.fmean(per_query), 4) if per_query else 0.0,
            "relevant_docs_per_query_max": max(per_query, default=0),
            "relevance_value_counts": dict(sorted(relevance_values.items())),
            "distinct_documents_judged": len({d for docs in dataset.qrels[split].values() for d in docs}),
        }
    return counts


# --------------------------------------------------------------------------- #
# Processed output
# --------------------------------------------------------------------------- #


def _write_jsonl(path: Path, records: Iterator[dict[str, Any]] | list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_processed(dataset: ScifactDataset, out_dir: Path) -> dict[str, str]:
    """Write processed files. Returns ``{filename: sha256}``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    corpus_path = out_dir / CORPUS_FILE
    _write_jsonl(corpus_path, [d.to_dict() for d in dataset.documents.values()])
    written.append(corpus_path)

    for split in dataset.splits:
        q_path = out_dir / f"queries_{split}.jsonl"
        _write_jsonl(q_path, [q.to_dict() for q in dataset.queries[split].values()])
        written.append(q_path)

        r_path = out_dir / f"qrels_{split}.tsv"
        with r_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh, delimiter="\t", lineterminator="\n")
            writer.writerow(QRELS_HEADER)
            for qid, docs in dataset.qrels[split].items():
                for doc_id, rel in docs.items():
                    writer.writerow((qid, doc_id, rel))
        written.append(r_path)

    return {p.name: sha256_file(p) for p in written}


def load_processed(processed_dir: str | Path, *, verify: bool = True) -> ScifactDataset:
    """Load processed SciFact files written by :func:`prepare_scifact`.

    With ``verify=True``, file checksums are checked against the manifest.
    """
    processed_dir = Path(processed_dir)
    manifest_path = processed_dir / MANIFEST_FILE
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"No manifest at {manifest_path}. Run: python -m cortex.data.beir_scifact"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if verify:
        for name, expected in manifest["processed_files"].items():
            actual = sha256_file(processed_dir / name)
            if actual != expected:
                raise DatasetValidationError(f"Checksum mismatch for {name}; re-run the pipeline")

    documents: dict[str, Document] = {}
    for _, rec in read_jsonl(processed_dir / CORPUS_FILE):
        documents[rec["document_id"]] = Document(**rec)

    queries: dict[str, dict[str, Query]] = {}
    qrels: dict[str, dict[str, dict[str, int]]] = {}
    for split in manifest["splits"]:
        queries[split] = {
            rec["query_id"]: Query(**rec) for _, rec in read_jsonl(processed_dir / f"queries_{split}.jsonl")
        }
        qrels[split] = {}
        with (processed_dir / f"qrels_{split}.tsv").open(encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh, delimiter="\t")
            for row in reader:
                qrels[split].setdefault(row["query_id"], {})[row["document_id"]] = int(row["relevance"])
    return ScifactDataset(documents, queries, qrels, list(manifest.get("unassigned_query_ids", [])))


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #


def _relative_to_root(config: dict[str, Any], path: str | None) -> str | None:
    """Return ``path`` relative to the project root (POSIX style) so manifests hold no local paths."""
    if not path:
        return None
    root = config.get("_meta", {}).get("project_root")
    try:
        return Path(path).resolve().relative_to(Path(root).resolve()).as_posix() if root else Path(path).name
    except ValueError:
        return Path(path).name


def _utc_iso(ts: float | None = None) -> str:
    dt = datetime.fromtimestamp(ts, UTC) if ts is not None else datetime.now(UTC)
    return dt.replace(microsecond=0).isoformat()


def prepare_scifact(
    config: dict[str, Any],
    *,
    archive: Path | None = None,
    force_download: bool = False,
) -> dict[str, Any]:
    """Run the full Phase 1 pipeline and return the manifest."""
    ds_cfg = config["dataset"]
    raw_dir = resolve_path(config, config["paths"]["raw_dir"])
    processed_dir = resolve_path(config, config["paths"]["processed_dir"])
    splits = (ds_cfg.get("split_train", "train"), ds_cfg.get("split_test", "test"))
    scope = ds_cfg.get("scope", "scifact")

    archive_path = raw_dir / ARCHIVE_NAME
    if archive is not None:
        archive = Path(archive)
        if archive.resolve() != archive_path.resolve():
            raw_dir.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(archive, archive_path)
        source_url = f"local file: {archive.name} (expected origin {ds_cfg['source_url']})"
    else:
        download_archive(ds_cfg["source_url"], archive_path, force=force_download)
        source_url = ds_cfg["source_url"]

    archive_sha = sha256_file(archive_path)
    expected_sha = (ds_cfg.get("archive_sha256") or "").strip().lower()
    if expected_sha and expected_sha != archive_sha:
        raise DatasetValidationError(f"Archive SHA-256 mismatch: expected {expected_sha}, got {archive_sha}")

    extract_archive(archive_path, raw_dir)
    dataset, report = build_dataset(raw_dir, splits=splits, scope=scope)
    files = write_processed(dataset, processed_dir)

    manifest: dict[str, Any] = {
        "dataset": ds_cfg.get("name", "scifact"),
        "source": SOURCE_NAME,
        "source_url": source_url,
        "archive": {
            "file": ARCHIVE_NAME,
            "sha256": archive_sha,
            "bytes": archive_path.stat().st_size,
            "retrieved_at": _utc_iso(archive_path.stat().st_mtime),
        },
        "processed_at": _utc_iso(),
        "splits": list(splits),
        "scope": scope,
        "counts": compute_counts(dataset),
        "unassigned_query_ids": dataset.unassigned_query_ids,
        "validation": report,
        "processing": {
            "document_ids": "preserved verbatim as strings from corpus.jsonl '_id'",
            "query_ids": "preserved verbatim as strings from queries.jsonl '_id'",
            "split_assignment": "a query's split is the official qrels file that references it",
            "text": "title and text stored separately and unmodified; no preprocessing applied in Phase 1",
            "order": "corpus and query files preserve source order",
        },
        "processed_files": files,
        "software": {
            "cortex": __version__,
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "config_path": _relative_to_root(config, config.get("_meta", {}).get("config_path")),
    }
    (processed_dir / MANIFEST_FILE).write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )
    return manifest


def _summary(manifest: dict[str, Any]) -> str:
    c = manifest["counts"]
    lines = [
        f"SciFact prepared (archive sha256 {manifest['archive']['sha256'][:12]}...)",
        f"  documents:           {c['documents']}",
    ]
    for split, s in c["splits"].items():
        lines.append(
            f"  {split:<5} queries: {s['queries']:>5}   qrels: {s['qrels']:>5}   "
            f"rel/query: {s['relevant_docs_per_query_mean']}"
        )
    lines.append(f"  unassigned queries:  {c['queries_unassigned']}")
    for w in manifest["validation"]["warnings"]:
        lines.append(f"  warning: {w}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download, validate, and process BEIR SciFact.")
    parser.add_argument("--config", default=None, help="Path to TOML config (default configs/scifact.toml)")
    parser.add_argument("--archive", type=Path, default=None, help="Use a manually downloaded scifact.zip")
    parser.add_argument(
        "--force-download", action="store_true", help="Re-download even if the archive exists"
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    config = load_config(args.config)
    try:
        manifest = prepare_scifact(config, archive=args.archive, force_download=args.force_download)
    except DatasetValidationError as exc:
        logger.error("%s", exc)
        return 1
    print(_summary(manifest))
    return 0


if __name__ == "__main__":
    sys.exit(main())
