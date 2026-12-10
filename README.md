# Cortex

[![CI](https://github.com/brndnd-dev/cortex/actions/workflows/ci.yml/badge.svg)](https://github.com/brndnd-dev/cortex/actions/workflows/ci.yml)

A local, private context engine for LLMs: it indexes your documents, finds the passages relevant to a question with
keyword search, embeddings and a learned reranker, and hands a small, cited context package to a local model.
Nothing leaves your machine.

**[User manual](docs/USER_MANUAL.md)** · [Architecture](docs/ARCHITECTURE.md) · [Spec](docs/PROJECT_SPEC.md) ·
[Dev log](docs/DEV_LOG.md)

## Quick start

```bash
python -m venv .venv && source .venv/Scripts/activate
pip install -e ".[dense,dev]"            # NVIDIA GPU: install CUDA torch first (see the manual)

cortex ingest ~/notes --scope notes
cortex search "how does rank fusion work" --scope notes
cortex context "how does rank fusion work" --scope notes
cortex mcp --scope notes                 # serve to LM Studio or another MCP client
```

## Features

- Markdown, TXT and PDF ingestion (heading- and page-aware chunking, page citations) with incremental sync
  (SQLite, per-chunk embedding cache)
- Hybrid retrieval: BM25 + TF-IDF + dense embeddings, fused with reciprocal rank fusion
- Learned reranker (gradient boosting on query-relative features) with RRF fallback
- Scopes enforced inside retrieval; MCP server with a scope allowlist
- Context packages: deduplicated, token-budgeted, cited, and labeled as untrusted data

## Research results (BEIR SciFact test, 300 queries)

| Method | NDCG@10 |
|---|---:|
| TF-IDF | 0.580 |
| Dense (all-MiniLM-L6-v2) | 0.645 |
| BM25 | 0.670 |
| RRF (BM25 + TF-IDF + dense) | 0.684 |
| RRF + Logistic Regression | 0.716 |
| RRF + HistGradientBoosting | 0.731 |

The learned reranker's gain over RRF is significant (+0.048, 95% CI [+0.028, +0.069]). Ablations showed part of it
came from memorizing documents, enabled by cross-validation folds that shared relevant documents; with
document-grouped CV and query-relative features (the current defaults), the gain is even for seen and unseen
documents (+0.043 / +0.039 over 5 seeds). Details in [docs/results/](docs/results/).

## Development

```bash
ruff check src tests && mypy src && pytest
```

CI runs the same checks on every push. Real-data tests skip until `cortex prepare` has run.

## Status

| Area | Status |
|---|---|
| Research prototype (SciFact retrieval + reranking, ablations) | Complete |
| Engine: ingestion, scoped search, context builder, CLI, MCP server | Usable (thin slice) |
| Next | Evaluation on personal documents, direct LM Studio/Ollama integration, RAG hardening, large-corpus index (see the project charter) |

MIT licensed.
