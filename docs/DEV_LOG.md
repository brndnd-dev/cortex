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

---

### 2026-11-29 — Phase 2: Retrieval baselines

- **Phase:** 2 (retrieval)
- **What:** Added the shared retriever interface (`score_all` / `score_many` / `ranks` / `search`), shared tokenizer, BM25, TF-IDF, dense (Sentence Transformers with on-disk embedding cache), RRF, the four IR metrics, and `python -m cortex.evaluation.benchmark`, which writes `metrics.json`, `config.json`, `per_query_results.csv`, and `summary.md`. 27 new tests (52 pass in Claude's sandbox; the rank-bm25 equivalence test and real-data tests run locally).
- **Tool(s):** Claude wrote the code and tests; tests and mypy run in Claude's sandbox; real-data BM25/TF-IDF numbers checked in the sandbox on the staged processed data.
- **Decisions:**
  - BM25 implemented as a vectorized sparse matrix reproducing `rank_bm25.BM25Okapi` exactly (verified against a loop-based reference in the sandbox, and against rank-bm25 itself by a test that runs locally). Reason: score the full corpus for all queries in one matrix product, and keep it testable where rank-bm25 is unavailable.
  - Score ties broken by document ID everywhere, so rankings are deterministic.
  - Metrics written in-house and tested against hand-computed values; NDCG uses linear gain (trec_eval convention).
  - Lexical indexes are rebuilt each run (<1 s); only dense embeddings are cached, keyed by model + revision + a fingerprint of the embedded text.
- **Sanity check vs. published results:** BM25 test NDCG@10 = **0.670** (BEIR paper reports 0.665 for BM25 on SciFact) — the lexical pipeline and metrics are behaving as expected. TF-IDF test NDCG@10 = 0.580.
- **Issues caught / corrections:**
  - A test assumption was wrong: on the toy corpus "rna" appears in exactly half the documents, so its BM25 IDF is 0 and the expected ranking changed. The code was right; the test expectation was fixed.
  - Running the benchmark with a deliberately weak stand-in encoder showed RRF *dropping* below BM25 (0.50 vs 0.67): RRF gives every retriever equal weight, so a weak component hurts. Worth watching with the real dense model.
- **Next:** Run the benchmark locally with the real MiniLM model; then Phase 3.

---

### 2026-11-29 — Phase 2: Real baseline results (H1)

- **Run:** `20261129-231629_phase2_baselines`, run locally on Windows. Dense embeddings for 5,183 docs took 43 s. The snapshot in `docs/results/phase2_baselines.md` is from the final run `20261130-000816_phase2_baselines`: identical metrics, model revision recorded, corrected latency (dense 0.48 ms/query, RRF 1.74 ms/query).

| Test (300 queries) | NDCG@10 | P@5 | R@100 | MRR@10 |
|---|---:|---:|---:|---:|
| BM25 | 0.6701 | 0.1580 | 0.8859 | 0.6386 |
| TF-IDF | 0.5800 | 0.1413 | 0.8882 | 0.5426 |
| Dense (MiniLM-L6-v2) | 0.6451 | 0.1640 | 0.9250 | 0.6047 |
| RRF | 0.6835 | 0.1633 | 0.9517 | 0.6478 |

- **H1 not supported:** dense NDCG@10 (0.645) is below BM25 (0.670) on test, and roughly equal on train (0.660 vs 0.664). This matches published BEIR findings that BM25 is hard to beat on SciFact. Dense does beat TF-IDF clearly and has better recall@100 (0.925 vs 0.886), so it finds relevant documents BM25 misses but ranks them less precisely.
- **RRF is the best baseline** on NDCG@10, MRR@10 and recall@100. That makes it the right candidate generator and the baseline to beat for H2.
- **Phase 3 ceiling:** RRF recall@100 = 0.952, so about 5% of relevant test documents are outside the candidate pool and no reranker can recover them.
- **Issues caught / corrections:** the run recorded the dense model revision as `unknown` (the local-path lookup didn't work with the installed library versions). Fixed to also check the local Hugging Face cache; the next run fills in the revision automatically, including on a cache hit.
- **Next:** Phase 3 (feature generation, LR and HistGradientBoosting rerankers, grouped CV).

- **Follow-up (2026-11-30):** the rerun recorded the model revision (`1110a243...4d41`) and reproduced every test metric exactly. It also showed dense latency jumping from 0.4 to 40 ms/query. Cause: after an embedding-cache hit, the model now loads during the first timed query batch instead of during setup. Fixed by running one untimed warm-up query per retriever during setup, so loading time is reported as setup time, not per-query latency.
