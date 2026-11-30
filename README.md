# Cortex

Adaptive machine learning context engine for local AI systems.

Cortex retrieves, ranks, and (eventually) packages context for local LLMs and agents. The current academic
prototype (Track A) compares lexical, dense, and hybrid retrieval with supervised reranking on BEIR SciFact.

See [docs/PROJECT_SPEC.md](docs/PROJECT_SPEC.md) and [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Setup (Windows, Python 3.12)

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

## Phase 1: Prepare the SciFact dataset

```powershell
python -m cortex.data.beir_scifact
```

This downloads the official BEIR SciFact archive (no `beir` package required), validates it, and writes:

- `data/raw/scifact/` - original archive and extracted files
- `data/processed/scifact/` - validated corpus, per-split queries and qrels, and `dataset_manifest.json`
  (source URL, SHA-256, actual counts, validation results, file checksums)

If the download fails, download `scifact.zip` manually from the URL in `configs/scifact.toml` and run:

```powershell
python -m cortex.data.beir_scifact --archive path\to\scifact.zip
```

## Tests

```powershell
pytest
```

Real-data tests in `tests/evaluation/` are skipped until the dataset has been prepared.

## Status

| Phase | Description | Status |
|---|---|---|
| 0 | Project foundation | Complete |
| 1 | SciFact ingestion and validation | Complete |
| 2 | BM25, TF-IDF, dense retrieval, RRF | Planned |
| 3 | Supervised reranking and evaluation | Planned |
