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

---

### 2026-11-30 — Phase 3: Supervised reranking

- **Phase:** 3 (ML ranking and evaluation)
- **What:** Added `ml/features.py` (17 features for each top-100 RRF candidate), `ml/training.py` (sampling, grids, query-grouped CV, refitting), `ml/registry.py` (saving models with metadata), `evaluation/significance.py` (paired bootstrap CI and Wilcoxon test), and `python -m cortex.evaluation.rerank_experiment`. 12 new tests; 69 pass in Claude's sandbox.
- **Tool(s):** Claude wrote the code and tests; tests, mypy, and a full dry run on the real data ran in Claude's sandbox.
- **Decisions:**
  - Features: retriever scores, log ranks, per-query max-normalized and z-scored values, RRF score and log rank, term overlap, query length, log document length. No document IDs or label-derived priors.
  - Cross-validation splits the training queries into 5 shuffled folds, so no query is on both sides. Each model is fit on sampled rows and judged by reranking all 100 candidates of the held-out queries, using NDCG@10. The test split is used once, after model selection.
  - Ties in model scores keep the RRF order. `class_weight="balanced"` (about 1 positive per 20 rows).
  - Reported against RRF: mean difference with a 95% paired bootstrap CI, Wilcoxon signed-rank p-value, and win/tie/loss counts. Results are also split into seen and unseen test queries.
  - Feature importance: permutation importance (average precision) on training rows for both models, plus standardized LR coefficients.
- **Dry run on real data:** the full pipeline ran on the real SciFact data in the sandbox in about 67 s, with a deliberately weak stand-in for the dense model (the real model can't be downloaded there). Its numbers are not results, but the run showed something useful: RRF fell to 0.50 because of the weak retriever, while both rerankers recovered to about BM25's level (LR 0.665, HGB 0.688). They learned to rely on BM25's per-query z-score and ignore the bad component, which RRF's equal weighting can't do.
- **Issues caught / corrections:** a feature test assumed the wrong candidate order for a query where two documents tied on BM25; hand-tracing the RRF ranks showed the code was right and the expectation wrong. mypy caught missing type annotations and a numpy-index typing issue.
- **Next:** Run the experiment locally with the real MiniLM model and record the H2 result.

---

### 2026-11-30 — Phase 3: Real results (H2)

- **Run:** `20261130-003056_phase3_reranking`, run locally (107 s).

| Test (300 queries) | NDCG@10 | P@5 | MRR@10 |
|---|---:|---:|---:|
| BM25 | 0.6701 | 0.1580 | 0.6386 |
| Dense | 0.6451 | 0.1640 | 0.6047 |
| RRF | 0.6835 | 0.1633 | 0.6478 |
| RRF + LR (C=1.0) | 0.7163 | 0.1733 | 0.6804 |
| RRF + HGB (lr=0.1, unlimited depth, 100 iter) | **0.7314** | **0.1747** | **0.6944** |

- **H2 supported overall.** Compared with RRF on NDCG@10:
  - HGB: +0.048 (95% bootstrap CI [+0.028, +0.069], Wilcoxon p = 8e-6; 64 queries better, 24 worse).
  - LR: +0.033 (CI [+0.015, +0.051], p = 5e-4).
  - The CV estimates on the training split (HGB 0.734, LR 0.723, RRF 0.688 on the same folds) closely match the test results, so model selection did not overfit.
  - About 70% of test queries are ties: the reranker leaves the first relevant document where RRF put it.
- **Important caveat (seen vs. unseen):**

| NDCG@10 vs. RRF | Seen (193) | Unseen (107) |
|---|---|---|
| RRF + LR | +0.041, CI [+0.019, +0.063], p = 0.0004 | +0.019, CI [−0.013, +0.052], p = 0.27 |
| RRF + HGB | +0.064, CI [+0.041, +0.090], p < 0.001 | +0.019, CI [−0.015, +0.058], p = 0.46 |

  The improvement is statistically reliable only for test queries whose relevant documents were also relevant in training. On unseen queries the gain is positive but small and not significant. Possible explanations, which this run cannot separate:
  1. Partial memorization of specific documents. `doc_log_length` is HGB's third most important feature and can act as a near-identifier for a document.
  2. More headroom: RRF scores lower on seen queries (0.672 vs 0.705).
  3. Less statistical power with only 107 unseen queries.

  The cleanest test would be an ablation without document-level features (`doc_log_length`), or splitting training folds so that relevant documents don't cross folds.
- **What the models learned:** the most important features are the per-query normalized BM25 and dense scores (`bm25_max_norm`, `dense_max_norm`, z-scores). Raw scores matter much less, which supports adding the per-query normalization in the spec revision.
- **Changes made after the run:** the experiment now also reports the seen/unseen significance tests in `summary.md` / `metrics.json`. The candidate-recall note now says it pools relevant documents across queries (0.9558), unlike R@100, which is averaged per query (0.9517); both are correct.
- **Next:** rerun to regenerate the summary with the subgroup tests (the metrics will be identical because the run is seeded), save the results snapshot, and commit Phase 3.

- **Rerun (2026-11-30):** `20261130-005009_phase3_reranking` reproduced every test metric exactly (seeded pipeline) and added the seen/unseen significance rows. Snapshot saved to `docs/results/phase3_reranking.md`. **Phases 0–3 (academic scope) are complete.**

---

### 2026-12-06 — B0: Feature ablation (explaining the seen/unseen caveat)

- **What:** Added `python -m cortex.evaluation.ablation`, `CandidateSet.select()`, and factored candidate building out of the Phase 3 experiment into `prepare_candidates()` (behavior unchanged: a rerun reproduced 0.7163 / 0.7314 exactly). Three feature sets, each with its own CV model selection: `full` (17), `no_doc_length` (16), `query_relative` (11: ranks, per-query normalized scores, term overlap; no raw scores or lengths). Run `20261206-051502_phase3_ablation`, 275 s; snapshot in `docs/results/phase3_ablation.md`.

| NDCG@10 gain vs. RRF | All | Seen (193) | Unseen (107) |
|---|---|---|---|
| HGB `full` | +0.048 | +0.064 (p < 0.001) | +0.019 (p = 0.46) |
| HGB `no_doc_length` | +0.037 | +0.051 (p < 0.001) | +0.012 (p = 0.85) |
| HGB `query_relative` | +0.044 | +0.045 (p < 0.001) | **+0.044, CI [+0.011, +0.082], p = 0.03** |
| LR `full` | +0.033 | +0.041 | +0.019 (n.s.) |
| LR `query_relative` | +0.031 | +0.036 | +0.021 (n.s.) |

- **Finding:** with only query-relative features, HGB's gain becomes even across subgroups. Compared with `full`, it loses 0.019 on seen queries (p = 0.009) and gains 0.025 on unseen queries (p = 0.04), with essentially the same overall score (0.728 vs 0.731, n.s.). This is the signature of partial memorization: absolute features (raw scores plus document length) let gradient boosting fit document-specific patterns that help seen documents and don't transfer.
- **Not document length alone:** dropping only `doc_log_length` hurt HGB slightly overall and did not help unseen queries. Length is a weak identifier on its own (only 1.3% of candidate documents have a unique token length); the absolute scores carry the rest.
- **LR barely changes** across feature sets, as expected for a linear model that can't memorize much. Its seen/unseen gap is more likely headroom or limited power.
- **Why CV picked the memorizing model:** CV ranked `full` HGB above `query_relative` (0.734 vs 0.721) because training folds share relevant documents too, so CV rewards memorization in the same way the seen test queries do. Grouping CV folds by shared relevant documents would fix model selection.
- **Caveats:** post-hoc analysis on an already-used test split; about a dozen comparisons, so p = 0.03–0.04 would not survive a strict multiple-comparison correction; single seed.
- **Decisions / next:**
  - Use `query_relative` HGB as the default reranker for the tool: real use means ranking documents the model has never seen, and it costs almost nothing overall.
  - Robustness check: repeat with several seeds.
  - Add document-grouped CV so model selection stops rewarding memorization.
- **Tool(s):** Claude wrote the ablation and the refactor; tests, mypy and a placeholder-model dry run ran in Claude's sandbox; the real run was local.

---

### 2026-12-06 — B1: Cleanup and engineering foundation

- **What:**
  - **Packaging:** `pyproject.toml` now declares the runtime dependencies (numpy, scipy, scikit-learn, joblib), a `dense` extra (sentence-transformers) and a `dev` extra (pytest, ruff, mypy, rank-bm25), plus a `cortex` command. `requirements.txt` remains the pinned environment behind the reported results.
  - **CLI:** `cortex prepare | benchmark | rerank | ablate` (`cortex/cli.py`) forwards to each module's `main`.
  - **CI:** `.github/workflows/ci.yml` runs ruff, mypy and pytest on every push to `main` and on pull requests, without PyTorch or the dataset.
  - **Shared code in `core/`:** `core/retrievers.py` (build and fit retrievers with warm-up, RRF, split scoring, top-k runs) and `core/provenance.py`. Experiments no longer import from each other or use private helpers; `BaseRetriever.tie_keys` replaces access to a private attribute.
  - **Feature sets and schema:** `FEATURE_SETS`, `DEFAULT_FEATURE_SET = "query_relative"` and `FEATURE_SCHEMA_VERSION = 1` in `ml/features.py`. Saved models record version, feature set and features; `registry.load_reranker` refuses mismatched models.
  - **Document-grouped CV:** `ml/training.document_groups` joins training queries that share a relevant document (union-find). `query_folds` assigns whole groups to balanced folds. Default `ranking.cv_grouping = "document"`. On SciFact train: 490 groups, largest 8 queries, folds of 161–162.
  - **Multi-seed ablation:** `cortex ablate --seeds ...` repeats CV selection and evaluation per seed (fold assignment, negative sampling, model initialization) and reports mean ± std of the gains, plus how many seeds have a CI above zero.
- **Behavior change:** `cortex rerank` now trains the `query_relative` model with document-grouped CV, so its numbers will differ from the committed Phase 3 snapshot (which used all 17 features and query-grouped CV). The snapshot stays as the record of the original H2 result.
- **Verification:** 80 tests pass in Claude's sandbox (5 more skip without real data), including a run with no dataset and no sentence-transformers to mimic CI; mypy clean. A dry run of the new defaults on the real data, with a stand-in dense model, ran end to end in 41 s.
- **Issues caught / corrections:** mypy flagged a variable reused with a different type in the new fold-assignment code; renamed. An ablation subtlety: the comparison against `full` needs `full` to run first, so `full` is now always run first regardless of the order given.
- **Next:** run the multi-seed ablation and the new default reranker locally; then B2 (general ingestion) or the RAG-hardening retrieval-exposure experiment.

---

### 2026-12-06 — B0: Multi-seed ablation and new default reranker

- **Runs:** `20261206-062845_phase3_ablation` (5 seeds × {`full`, `query_relative`} × {LR, HGB}, document-grouped CV, 788 s) and `20261206-061438_phase3_reranking` (new defaults). Snapshots: `docs/results/phase3_ablation_multiseed.md`, `docs/results/phase3_reranking_query_relative.md`. CI and local checks green; committed in `b7abd22`.

| NDCG@10 gain vs. RRF (mean ± std over 5 seeds) | All | Seen (193) | Unseen (107) | Seeds with unseen CI > 0 |
|---|---|---|---|---|
| HGB `full` | +0.042 ± 0.002 | +0.047 ± 0.003 | +0.034 ± 0.003 | 1 / 5 |
| HGB `query_relative` | +0.041 ± 0.003 | +0.043 ± 0.002 | +0.039 ± 0.004 | 4 / 5 |
| LR `full` | +0.033 ± 0.001 | +0.040 ± 0.002 | +0.022 ± 0.002 | 0 / 5 |
| LR `query_relative` | +0.033 ± 0.001 | +0.037 ± 0.001 | +0.026 ± 0.002 | 1 / 5 |

- **The mechanism, now clearer:** under the original query-grouped CV, the full-feature HGB selected *unlimited* tree depth and reached seen +0.064 / unseen +0.019. Under document-grouped CV, every seed and both feature sets selected `max_depth = 3`, and the full model's seen/unseen gap shrank from 0.045 to 0.013. So memorization came mostly from **leaky model selection rewarding deep trees**, made possible by absolute features. Fixing CV removes most of it; restricting features removes most of the rest.
- **Best configuration:** HGB + `query_relative` + document-grouped CV gives an even gain (+0.043 seen, +0.039 unseen), with the unseen gain significant in 4 of 5 seeds. The seed-42 default run reproduced the single-seed result (0.7279; unseen +0.044, p = 0.03).
- **Stability:** standard deviations across seeds are ≤ 0.004, so seed choice doesn't change any conclusion. Head-to-head, `query_relative` vs. `full` at seed 1 is not significantly different on any subgroup: the gain in robustness costs nothing measurable.
- **Side notes:**
  - Document-grouped folds are more uneven in difficulty (CV fold std about 0.047 vs about 0.015 before), so CV estimates are noisier.
  - CV now ranks LR slightly above HGB, while the test favors HGB.
  - LR's unseen gain is consistently positive (+0.022 to +0.026) but rarely significant at n = 107.
- **Revised conclusion for the write-up:** a learned reranker beats RRF by about +0.04 NDCG@10. Its apparent dependence on seen documents was an artifact of cross-validation that let folds share relevant documents. With document-grouped CV and query-relative features, the gain holds for unseen documents.

---

### 2026-12-06 — B2–B4: Cortex is usable (thin slice)

- **What:** Cortex now searches the user's own documents.
  - **Store and ingestion:** `store/` — SQLite store (stdlib), Markdown/TXT ingestion with heading-aware chunking, and folder sync (add, update, unchanged, remove).
  - **Engine:** `core/engine.py` — `Cortex.search()` with scope enforcement inside retrieval, a per-chunk embedding cache, and the latest compatible trained reranker with RRF fallback.
  - **Context builder:** `context/builder.py` — MMR, token budget, cited `<source>` blocks, untrusted-content header, tag neutralization.
  - **Interfaces:** CLI `cortex ingest | search | context | docs | mcp`; a stdlib MCP stdio server with a scope allowlist.
  - **Config:** `configs/cortex.toml`. ARCHITECTURE section 14.
- **Verification:**
  - 98 tests pass in Claude's sandbox (18 new), mypy clean.
  - End-to-end smoke test on the `cortexNotes` folder: 8 files → 64 chunks, search in milliseconds after the index is built.
  - The `cortex mcp` subprocess answered `initialize` and `tools/call` over real stdio.
- **Decisions:**
  - Stdlib `sqlite3` instead of SQLAlchemy, and a hand-written MCP server instead of the SDK. No new dependencies, and the protocol is small enough to understand fully.
  - Reranker on by default ("latest"), but it was trained on SciFact; its value on personal notes is unmeasured.
- **Issues caught / corrections:**
  - A test caught that ingestion pruned *all* cached embeddings: chunks were hashed on heading + text, while embeddings were keyed on the exact model input (which also includes the document title), so no key ever matched. Fixed by having the engine prune using the keys it actually uses.
  - The smoke test showed headings repeating the document title ("03 — Results › 03 — Results › …"); the leading title heading is now stripped.
  - mypy flagged a tuple-unpacking call with an unknown row length.
- **Next:** use it on real notes with the real embedding model, connect an MCP client, then measure retrieval quality on your own questions (B5) and start RAG hardening (note 07).

- **Docs (2026-12-09):** added `docs/USER_MANUAL.md` (install, quick start, commands, how it works, scopes, LM Studio MCP setup, config, troubleshooting) and slimmed the README to an overview, quick start and results. `tests/unit/test_docs.py` fails if a CLI command is missing from the manual, so the manual must be updated whenever commands change.

- **MCP auditability (2026-12-09):** the first LM Studio test with Qwen (9B) produced an answer citing `notes/cv-experiment-03.md` and a PDF appendix. Neither exists: the store holds 8 Markdown files in scope `cortex-notes`, and Cortex can't ingest PDFs. The likely cause is a scope mismatch: the documented example used `--scope notes`, so the allowlisted scope was empty and the tool returned no passages. That, or the model skipped the tool. Either way the model invented an answer. Changes:
  - An audit log of every tool call (`data/local/mcp_calls.jsonl`: query, scopes, chunk IDs returned, result preview).
  - `cortex mcp --check`, which reports the stored vs. allowed scopes and warns when an allowed scope is empty. The server also warns at startup.
  - Explicit no-result text that tells the model not to answer from memory or invent sources, and a header on search results asking it to cite exact paths.
  - A manual section on checking answers.
- **Lesson:** a retrieval tool needs an audit trail. Without one you can't tell whether the model used the tool, got nothing back, or ignored what it got.
- **LM Studio on Windows (2026-12-09):** the MCP server failed to start with `'G:\\...\\.venv\\Scripts' is not recognized`. I first blamed the forward slashes and rewrote the manual's example with backslashes. The real cause was simpler: `command` pointed at the `Scripts` folder without `cortex.exe`. Forward slashes work, and the manual was reverted. Lesson for AI-assisted debugging: check the simplest explanation (is the path complete?) before a plausible-sounding theory. Also: the earlier test had used LM Studio on a remote server, where a stdio MCP server on this PC can't be reached. stdio servers run on the machine hosting the chat app.
- **Offline by default (2026-12-09):** loading the cached embedding model printed `You are sending unauthenticated requests to the HF Hub`: sentence-transformers asks huggingface.co for file metadata on every load. Only the model name, file names and library version are sent, not documents or queries, but it contradicted "nothing leaves your machine". New `embedding.offline = "auto"`: once the model has a snapshot in the local Hugging Face cache, Cortex sets `HF_HUB_OFFLINE=1` / `TRANSFORMERS_OFFLINE=1` before importing the library (never overriding variables the user set). Check-up: with the clean query, the multi-seed passage Qwen missed ranks #2, so that miss came from Qwen adding "cortex-notes" to the query, now discouraged by the tool schema.

---

## 2026-12-10 — PDF ingestion, housekeeping, charter alignment, handoff

### Objective
Add PDF ingestion (course slides and exported submissions are PDFs), do housekeeping, compare the project with the owner's new *Cortex Project Charter*, and prepare a handoff for the next agent (the project moves to its own chat, separate from the course).

### Implementing agent
Claude (Cowork session), at the owner's request.

### Changes
- `store/pdf.py` (new): pypdf text-layer extraction per page; cleans lone surrogates and control characters; falls back to the file name when the embedded title is generic or a path; records `page_count`, `pages_without_text` and `extraction` (method and pypdf version) in document metadata.
- `store/chunking.py`: `chunk_pages` packs short pages (slides) together, splits long pages, and labels chunks with page ranges (`p. 4`, `pp. 4–6`) for citations.
- `store/ingest.py`: `.pdf` support. PDFs are hashed by raw bytes and parsed only when changed. Unreadable, encrypted and scanned (no text layer) PDFs are skipped with a reason shown by `cortex ingest`; a previously indexed version of a now-unusable file is removed.
- `pypdf>=4.0` added as a core dependency; version bumped to 0.2.0.
- Docs: user manual (PDF behavior, troubleshooting rows), README features/status, ARCHITECTURE module table. `PROJECT_SPEC.md` marked "academic prototype specification — complete", pointing to the charter for direction.
- Notes (untracked): `cortexNotes/08_charter_alignment.md`, `cortexNotes/HANDOFF.md`.

### Tests and actual results
- 109 passed, 1 skipped (rank-bm25 equivalence; that test runs where rank-bm25 is installed), in Claude's sandbox (Python 3.13). mypy clean.
- 6 new PDF tests use hand-built PDFs (no extra test dependency): extraction, generic-title fallback, unreadable file, page packing and labels, ingestion skip reasons, and text cleaning.
- Smoke test on three real PDFs (TeX Gyre font documentation, 99 pages): 299 chunks, searchable, with page citations.
- Ruff and the Windows real-data run are still to be done by the owner.

### Independent review
None yet. Suggested for the next agent: review `store/pdf.py` and `chunk_pages` on real course slide decks (layout-heavy slides can extract poorly).

### Resolution
Pending owner verification on real course PDFs.

### Decisions
- pypdf (pure Python, BSD) over PyMuPDF (AGPL license, binary wheels) for text extraction; no OCR for now.
- Page ranges replace headings for PDF provenance; slides are packed so tiny pages don't become tiny chunks.

### Deviations / open questions
- The real-PDF smoke test found a crash: pypdf returned lone surrogate characters, which broke UTF-8 hashing. Fixed in `clean_text`, with a regression test.
- Charter §5.1 claims testing on "additional benchmark datasets"; no repo record supports this (see `08_charter_alignment.md`).
- Proposals awaiting owner approval: add the charter to `docs/`; adopt `ROADMAP.md`, `SECURITY_MODEL.md` and `DATA_AND_MEMORY_MODEL.md`; keep current package names and use the charter's names for new subsystems; next-step order.

### Git
- Branch: `main`
- Commit: to be made by the owner (see handoff)
