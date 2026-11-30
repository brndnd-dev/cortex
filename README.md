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

## Phase 2: Retrieval baselines

```powershell
python -m cortex.evaluation.benchmark            # test split
python -m cortex.evaluation.benchmark --splits test train
```

Fits BM25, TF-IDF, and dense retrieval (`all-MiniLM-L6-v2`, downloaded and cached on first run), fuses them with
reciprocal rank fusion, and reports NDCG@10, P@5, R@100, and MRR@10. Results are written to
`experiments/results/scifact/<run_id>/` (`metrics.json`, `config.json`, `per_query_results.csv`, `summary.md`).

## Phase 3: Supervised reranking

```powershell
python -m cortex.evaluation.rerank_experiment
```

Builds 17 features for each query's top-100 RRF candidates, selects Logistic Regression and
HistGradientBoosting hyperparameters by 5-fold query-grouped cross-validation on the training split (NDCG@10),
refits the selected models, and evaluates them once on the official test split. It reports overall metrics,
paired significance tests against RRF, a seen/unseen breakdown, and feature importance. Results go to
`experiments/results/scifact/<run_id>/`; trained models go to `models/scifact/<run_id>/`. About 1–2 minutes on CPU.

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
| 2 | BM25, TF-IDF, dense retrieval, RRF | Complete |
| 3 | Supervised reranking and evaluation | Complete |
