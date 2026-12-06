# Cortex

[![CI](https://github.com/brndnd-dev/cortex/actions/workflows/ci.yml/badge.svg)](https://github.com/brndnd-dev/cortex/actions/workflows/ci.yml)

Adaptive machine learning context engine for local AI systems.

Cortex retrieves, ranks, and (eventually) packages context for local LLMs and agents, entirely on your own
machine. The research prototype compares lexical, dense, and hybrid retrieval with supervised reranking on
BEIR SciFact.

See [docs/PROJECT_SPEC.md](docs/PROJECT_SPEC.md), [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), and the
development log in [docs/DEV_LOG.md](docs/DEV_LOG.md).

## Results (SciFact test, 300 queries)

| Method | NDCG@10 |
|---|---:|
| TF-IDF | 0.580 |
| Dense (all-MiniLM-L6-v2) | 0.645 |
| BM25 | 0.670 |
| RRF (BM25 + TF-IDF + dense) | 0.684 |
| RRF + Logistic Regression | 0.716 |
| RRF + HistGradientBoosting | 0.731 |

The gradient-boosting gain over RRF is significant (+0.048, 95% CI [+0.028, +0.069]). Follow-up ablations showed
part of that gain came from memorizing documents, enabled by cross-validation folds that shared relevant documents.
With document-grouped CV and query-relative features (the current defaults), the gain is even across queries whose
documents were and were not seen in training: +0.043 / +0.039 averaged over 5 seeds. Details:
[Phase 2](docs/results/phase2_baselines.md) · [Phase 3](docs/results/phase3_reranking.md) ·
[ablation](docs/results/phase3_ablation.md) · [multi-seed ablation](docs/results/phase3_ablation_multiseed.md) ·
[current default](docs/results/phase3_reranking_query_relative.md).

## Setup (Python 3.12, bash)

Commands are written for bash (Git Bash on Windows; on Linux/macOS use `.venv/bin/activate`).

```bash
python -m venv .venv
source .venv/Scripts/activate
# GPU (NVIDIA): install the CUDA build of PyTorch first, or pip will pull a CPU-only build on Windows.
pip install torch --index-url https://download.pytorch.org/whl/cu134
pip install -e ".[dense,dev]"
python -c "import torch; print(torch.cuda.is_available())"   # expect True with a working GPU setup
```

- `dense` installs Sentence Transformers for dense retrieval. With `embedding.device = "auto"` it uses the GPU when
  PyTorch can see one. Pick the CUDA index that matches your driver at pytorch.org; `cu134` matches the environment
  in `requirements.txt`.
- `dev` installs pytest, ruff, mypy, and `rank-bm25` (used only to verify the BM25 implementation).
- `requirements.txt` pins the exact environment used for the reported results.

## Usage

All steps run through one command, `cortex <command>` (or `python -m cortex.cli <command>`):

| Command | What it does | Time (CPU) |
|---|---|---|
| `cortex prepare` | Download, validate and process SciFact (`--archive path/to/scifact.zip` for a manual download) | seconds |
| `cortex benchmark --splits test train` | Phase 2 baselines: BM25, TF-IDF, dense, RRF | ~45 s first run, then seconds |
| `cortex rerank` | Phase 3: grouped CV model selection, single test evaluation, significance tests | 1–2 min |
| `cortex ablate --seeds 1 2 3 4 5` | Feature ablation, repeated over seeds | ~5 min per seed |

Results go to `experiments/results/scifact/<run_id>/`; trained models to `models/scifact/<run_id>/`. Both are
ignored by git. Configuration lives in [configs/scifact.toml](configs/scifact.toml).

Defaults since 2026-12-06: the reranker uses the `query_relative` feature set, and cross-validation keeps queries
that share a relevant document in the same fold (`ranking.feature_set`, `ranking.cv_grouping`).

## Tests

```bash
ruff check src tests
mypy src
pytest
```

Real-data tests in `tests/evaluation/` are skipped until the dataset has been prepared. CI runs the same three
checks on every push, without the dataset or PyTorch.

## Security notes

- Saved models are joblib (pickle) files, which can execute code when loaded. Only load models you trained.
  `load_reranker` also refuses models built for a different feature schema.
- Retrieved documents are treated as untrusted data. Hardening against poisoned and instruction-carrying
  documents is planned work.

## Status

| Phase | Description | Status |
|---|---|---|
| 0–3 | Foundation, SciFact ingestion, retrieval baselines, supervised reranking | Complete |
| B0 | Feature ablation and robustness checks | Complete |
| B1 | Engineering foundation: packaging, CLI, CI, shared `core/` | Complete |
| B2+ | General ingestion, context builder, MCP/API interfaces, RAG hardening | Planned |
