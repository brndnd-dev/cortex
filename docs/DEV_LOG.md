# Cortex — Development Log

A running record of decisions, AI tool usage, and issues found during development. Used for the presentation and the one-page AI usage report.

**Tools in use:** Claude (Cowork), ChatGPT, local LLM.

## Entry template

```
### YYYY-MM-DD — Short title
- **Phase:**
- **What:**
- **Tool(s):** which tool wrote / reviewed / suggested what
- **Decisions:**
- **Issues caught / corrections:** AI mistakes, disagreements between tools, things fixed by hand
- **Next:**
```

---

### 2026-11-29 — Phase 0: Specification review and revision

- **Phase:** 0 (foundation)
- **What:** Reviewed PROJECT_SPEC v0.1, revised it to v0.2 (Track A/B split, SciFact dataset, evaluation design), added ARCHITECTURE v0.1, then revised both (spec v0.3, architecture v0.2).
- **Tool(s):**
  - Spec v0.1 drafted with AI assistance (ChatGPT / local LLM — fill in specifics).
  - Claude reviewed v0.1: flagged missing labeled data source, query-level leakage risk, missing chunking, undefined H3 metric, phase/MVP mismatch, overloaded MVP scope for timeline.
  - Spec v0.2 and Architecture v0.1 revised by Brandon (tools — fill in).
  - Claude reviewed v0.2 and applied the v0.3 / architecture v0.2 edits as directed by Brandon.
- **Decisions:**
  - Academic scope = Phases 0–3 (retrieval + supervised reranking + evaluation). Context builder, REST API, MCP deferred to Track B.
  - Dataset: BEIR SciFact, official train/test splits; downloaded directly — no `beir` package (avoids `pytrec_eval` native build on Windows). Metrics implemented in-house with tests.
  - Every retriever scores the full corpus, so every candidate has all scores/ranks (no imputation); RRF uses complete rankings.
  - Added per-query normalized features (max-normalized, z-score) since raw BM25 scores are not comparable across queries.
  - Validation protocol mirrors testing: fit on sampled rows, rerank full top-100 lists, select by NDCG@10 (not row-level AUC/accuracy).
  - Ranker: `HistGradientBoostingClassifier` with a small grid instead of `GradientBoostingClassifier`.
  - Phase 1 storage is file-based; SQLite deferred to general document ingestion (Track B).
  - Config via built-in `tomllib`.
  - H1 rephrased as a concrete test (dense vs. BM25/TF-IDF NDCG@10 on SciFact test). Published BEIR results suggest BM25 is competitive on SciFact, so H1 may be rejected — that is an acceptable finding.
- **Issues caught / corrections:**
  - Original H1 referenced "semantically phrased queries" with no way to identify that subset — removed.
  - Original plan sampled negatives for training but implicitly validated differently from testing — protocol aligned.
  - Recall@100 is identical for RRF and rerankers by construction — reported once to avoid implying a tie.
- **Next:** Phase 1 — SciFact download, parsing, validation, manifest, tests.

---

### 2026-11-29 — Phase 1: SciFact dataset pipeline

- **Phase:** 1 (dataset ingestion)
- **What:** Implemented `cortex.data.beir_scifact` (download, extract, parse, validate, write processed files + manifest, load), `cortex.config.settings` (tomllib), `cortex.data.schemas`, `configs/scifact.toml`, and 30 tests (26 run on synthetic data; 4 real-data tests skip until the dataset is downloaded).
- **Tool(s):** Claude wrote the pipeline and tests from the Phase 1 acceptance criteria; tests and mypy run in Claude's sandbox.
- **Decisions:**
  - Stdlib only for Phase 1 (urllib, zipfile, json, csv, hashlib, tomllib) — no new dependencies.
  - A query's split is defined by which official qrels file references it; queries in no qrels file are excluded and counted (`queries_unassigned`).
  - IDs kept verbatim as strings (leading zeros preserved); title and text stored unmodified — preprocessing happens in Phase 2.
  - Processed files written with `\n` line endings so checksums match across Windows/Linux; `load_processed` verifies checksums against the manifest.
  - Validation failures (unknown doc/query in qrels, train/test overlap, duplicates) are fatal; empty titles etc. are recorded as warnings.
  - Real-data tests compare against published counts (5,183 docs, 300 test queries) as a sanity check only.
- **Issues caught / corrections:**
  - A test caught that the archive extractor silently stripped a `../` path component instead of rejecting it — fixed to reject unsafe paths explicitly.
  - mypy caught a loop variable reused with a different type (`str` vs `str | None`) — renamed.
  - Claude's sandbox could not reach the dataset host (network allowlist), so the pipeline was verified on a synthetic BEIR-format archive; the real download must be run locally.
- **Next:** Run the pipeline locally, record actual counts here, then Phase 2 (retrievers + RRF).

---

### 2026-11-29 — Phase 1: Real data run and lint fixes

- **What:** Brandon ran the pipeline locally (Windows, Python 3.12.10). Validation passed with no warnings.
- **Actual counts:** 5,183 documents; 809 train queries / 919 qrels; 300 test queries / 339 qrels; 0 unassigned queries; all relevance labels = 1 (binary); ~1.13 relevant docs per query (max 5). Archive SHA-256 `536e1444...0165`.
- **Data observations:** documents average ~215 words (median 204, max 1,541); queries average ~12 words. No empty documents.
- **Issues caught / corrections:**
  - Ruff (run locally) flagged 3 lines over the 110-character limit that Claude's sandbox could not check (ruff not installed there) — fixed.
  - **Split overlap finding:** 181 of 283 relevant test documents are also relevant for some training query, and for 193 of 300 test queries all relevant documents appear in the training qrels. SciFact claims come in near-paraphrase/negation pairs (e.g. train "...lack inductive properties" vs test "...show inductive properties") that share evidence documents. This is a property of the official split, not a pipeline bug, but it means the ranker must not use document IDs or any per-document prior derived from training labels. Plan: report Phase 3 test metrics overall and separately for test queries whose relevant documents were / were not seen in training.
- **Next:** Phase 2 (retrievers + RRF).
