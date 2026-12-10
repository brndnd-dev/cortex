# Cortex — System Architecture

**Project:** Cortex: Adaptive ML Context Engine  
**Version:** 0.4.0  
**Status:** Revised Architecture Specification  
**Architecture Style:** Modular Monolith  
**Primary Language:** Python 3.12  
**Deployment:** Local-first

---

## 1. Architectural Overview

### 1.1 Purpose

This document defines the software architecture of Cortex, including its major components, responsibilities, data flows, interfaces, and storage strategy.

The architecture must support the initial academic research prototype while providing a foundation for the eventual full application.

### 1.2 Architectural Principles

The following principles guide implementation:

1. **Separation of concerns:** Retrieval, ranking, storage, evaluation, and application interfaces must remain logically independent.
2. **Replaceable ML components:** Embedding and ranking models must be interchangeable through standardized interfaces.
3. **Local-first operation:** Core processing and data storage must not require external services.
4. **Reproducibility:** Experiments must use recorded configurations, model identifiers, and random seeds.
5. **Extensibility:** Future capabilities must be incorporable without restructuring the entire application.
6. **Data provenance:** Retrieved information must retain source identifiers and metadata.
7. **Privacy by design:** Context scope filtering must occur within the application rather than relying on downstream LLM instructions.

### 1.3 Architecture Style

Cortex will initially use a modular monolithic architecture.

All components will execute within one Python application, but internal dependencies will be separated through well-defined interfaces.

This approach avoids the overhead of microservices while preserving the ability to expose individual capabilities through REST, MCP, or other interfaces later.

---

## 2. System Context

### 2.1 Initial Academic Architecture

The initial application accepts queries, retrieves documents, combines retrieval results, and optionally reranks candidates using trained ML models.

```mermaid
flowchart TD
    A[BEIR SciFact Dataset Files] --> B[Data Ingestion and Validation]
    B --> C[Local Processed Dataset Files]
    C --> D[Preprocessing and Full-Corpus Scoring]

    Q[Query] --> E[Retrieval Pipeline]
    D --> E

    E --> F[BM25]
    E --> G[TF-IDF]
    E --> H[Dense Retrieval]

    F --> I[Reciprocal Rank Fusion]
    G --> I
    H --> I

    I --> J[Candidate Generation]
    J --> K[Feature Engineering]
    K --> L[ML Ranking]

    L --> M[Ranked Results]
    M --> N[Evaluation]

    T[Training Queries and Qrels] --> K
    T --> L
    V[Test Queries and Qrels] --> N
```

### 2.2 Long-Term Architecture

The full application will introduce additional access interfaces and context processing capabilities.

```mermaid
flowchart TD
    A[External AI Applications] --> B[Interface Layer]
    B --> C[Core Cortex Engine]

    B --> D[REST API]
    B --> E[MCP Server]
    B --> F[Local CLI]

    C --> G[Retrieval Engine]
    C --> H[Ranking Engine]
    C --> I[Context Builder]
    C --> J[Privacy Engine]
    C --> K[Adaptive User Model]

    G --> L[Local Data Layer]
    H --> M[ML Model Registry]
    I --> L
    J --> L
    K --> L
```

The academic implementation focuses on retrieval, ranking, and evaluation. The remaining components are future extensions.

---

## 3. Repository Architecture

The following structure is the intended organization of the Python package.

```text
cortex/
│
├── .github/
│   └── workflows/
│
├── configs/
│   └── scifact.toml
│
├── data/
│   ├── raw/
│   ├── processed/
│   ├── external/
│   ├── sample/
│   └── local/
│
├── docs/
│   ├── PROJECT_SPEC.md
│   ├── ARCHITECTURE.md
│   ├── ML_METHODOLOGY.md
│   ├── DATASETS.md
│   ├── EVALUATION.md
│   ├── ROADMAP.md
│   └── DEV_LOG.md
│
├── experiments/
│   ├── notebooks/
│   └── results/
│
├── models/
│   ├── checkpoints/
│   └── registry/
│
├── src/
│   └── cortex/
│       ├── __init__.py
│       │
│       ├── api/
│       │   ├── routes.py
│       │   └── schemas.py
│       │
│       ├── config/
│       │   └── settings.py
│       │
│       ├── cli.py              # `cortex <command>` entry point
│       │
│       ├── core/
│       │   ├── retrievers.py   # build/fit retrievers, RRF, score splits (implemented)
│       │   ├── provenance.py   # software versions for run records (implemented)
│       │   └── engine.py       # query-time Cortex.search() (planned, Track B)
│       │
│       ├── data/
│       │   ├── ingestion.py
│       │   ├── repository.py
│       │   ├── schemas.py
│       │   └── beir_scifact.py
│       │
│       ├── evaluation/
│       │   ├── metrics.py
│       │   ├── benchmark.py
│       │   └── reporting.py
│       │
│       ├── integrations/
│       │   └── mcp/
│       │
│       ├── ml/
│       │   ├── embeddings.py
│       │   ├── features.py
│       │   ├── ranker.py
│       │   ├── training.py
│       │   └── registry.py
│       │
│       ├── privacy/
│       │   └── scopes.py
│       │
│       └── retrieval/
│           ├── base.py
│           ├── bm25.py
│           ├── tfidf.py
│           ├── dense.py
│           └── fusion.py
│
├── tests/
│   ├── unit/
│   ├── integration/
│   └── evaluation/
│
├── .env.example
├── .gitignore
├── .python-version
├── LICENSE
├── README.md
├── pyproject.toml
└── requirements.txt
```

The structure is intentionally modular. Empty directories and future components do not need to be implemented immediately.

The existing initial scaffold may be adjusted to match this organization as implementation progresses.

---

## 4. Component Responsibilities

### 4.1 Data Layer

**Location:** `src/cortex/data/`

Responsible for importing, validating, storing, and retrieving documents and associated metadata.

Components:

| Module | Responsibility |
|---|---|
| `ingestion.py` | Document ingestion and preprocessing |
| `repository.py` | Database operations (Track B; not used in Phase 1) |
| `schemas.py` | Data structures and validation |
| `beir_scifact.py` | BEIR dataset loading and adaptation |

The data layer should not contain ranking algorithms or retrieval orchestration.

In Phase 1, the data layer loads the benchmark files directly and writes processed files locally (Section 6.1). No database is used. `repository.py` is introduced when general-purpose document ingestion requires SQLite.

### 4.2 Retrieval Layer

**Location:** `src/cortex/retrieval/`

Responsible for generating candidate documents from a query.

Each retrieval algorithm must implement a common interface.

Components:

- `base.py`: Shared retriever interface.
- `bm25.py`: BM25 retrieval.
- `tfidf.py`: TF-IDF retrieval.
- `dense.py`: Embedding-based retrieval.
- `fusion.py`: Reciprocal rank fusion.

Retrievers must return standardized results containing document IDs, scores, ranks, and retrieval method identifiers.

### 4.3 Machine Learning Layer

**Location:** `src/cortex/ml/`

Responsible for embedding generation, feature extraction, model training, inference, and model management.

| Module | Responsibility |
|---|---|
| `embeddings.py` | Embedding model loading and inference |
| `features.py` | Query-document feature engineering |
| `ranker.py` | Ranking model interface and inference |
| `training.py` | Training and validation procedures |
| `registry.py` | Model metadata and artifact management |

The ML layer must not depend on the REST API or MCP implementation.

### 4.4 Core Processing Layer

**Location:** `src/cortex/core/`

Responsible for coordinating the primary retrieval and ranking pipeline.

Implemented (v0.3): `core/retrievers.py` builds and fits the retrievers from configuration (with a warm-up query so model loading counts as setup time), builds RRF, scores query splits, and produces top-k runs; `core/provenance.py` records software versions. Experiment scripts in `evaluation/` import these instead of each other. A command-line dispatcher (`cortex prepare | benchmark | rerank | ablate`) lives in `cli.py`.

The query-time engine (planned) should:

1. Accept a query.
2. Invoke configured retrieval methods.
3. Combine retrieval results.
4. Generate candidate features.
5. Apply an optional trained ranker.
6. Return standardized results.

### 4.5 Evaluation Layer

**Location:** `src/cortex/evaluation/`

Responsible for experimental evaluation.

Components:

- Metric calculation.
- Benchmark execution.
- Comparison of retrieval methods.
- Results aggregation.
- Experiment reporting.

Evaluation code must be independent of model training and application interfaces.

### 4.6 Privacy Layer

**Location:** `src/cortex/privacy/`

Responsible for context scope definitions and retrieval filtering.

During the academic implementation, this will be limited to dataset and scope filtering.

It will not implement multi-user authentication.

Future implementations will enforce access policies before returning information to external applications.

### 4.7 Integration Layer

**Location:** `src/cortex/api/` and `src/cortex/integrations/`

These components will expose core functionality through external interfaces.

REST and MCP implementations must call the core application interfaces rather than implementing their own retrieval or ranking logic.

These components are not required for the initial academic prototype.

---

## 5. Data Architecture

### 5.1 Primary Data Entities

The initial system will use the following logical entities.

**Document**

Represents an indexed information source.

Fields:

- `document_id`
- `title`
- `text`
- `source`
- `scope`
- `metadata`
- `created_at`
- `updated_at`

**Query**

Represents an information retrieval request.

Fields:

- `query_id`
- `text`
- `split`
- `source`

**Relevance Judgment**

Represents the relevance relationship between a query and a document.

Fields:

- `query_id`
- `document_id`
- `relevance_score`

**Retrieval Result**

Represents a document returned by a retrieval method.

Fields:

- `query_id`
- `document_id`
- `retrieval_method`
- `score`
- `rank`

**Ranking Feature Record**

Represents the feature vector used to evaluate a query-document candidate pair.

Fields:

- `query_id`
- `document_id`
- `features`
- `label`

**Experiment Run**

Represents an individual benchmark execution.

Fields:

- `run_id`
- `dataset`
- `model`
- `configuration`
- `random_seed`
- `metrics`
- `timestamp`

### 5.2 Document and Chunk Strategy

For the academic prototype, one SciFact abstract will represent one document and one retrieval unit.

No additional chunking is necessary for the initial benchmark.

Future document ingestion will support configurable chunking.

The long-term design should distinguish between:

- Document ID: Original source document.
- Retrieval unit ID: Individual document or chunk.
- Parent document ID: Source document associated with a chunk.

This preserves provenance when chunk-based retrieval is introduced.

### 5.3 CSV Ingestion Policy

For future CSV ingestion:

- Each row represents one document.
- Column mappings are configurable.
- An identifier column should be used where available.
- Title and text columns can be combined.
- Source row information should be preserved.

---

## 6. Storage Architecture

### 6.1 Phase 1: File-Based Dataset Storage

For the academic prototype, the canonical dataset is the official SciFact files, loaded directly without a database.

Suggested local structure:

```text
data/raw/scifact/                # Downloaded archive and extracted original files
├── scifact.zip
├── corpus.jsonl
├── queries.jsonl
└── qrels/
    ├── train.tsv
    └── test.tsv

data/processed/scifact/          # Validated, normalized outputs
├── corpus.jsonl                 # document_id, title, text, source, scope, metadata
├── queries_train.jsonl          # query_id, text, split
├── queries_test.jsonl
├── qrels_train.tsv
├── qrels_test.tsv
└── dataset_manifest.json
```

Phase 1 requirements:

- Original document and query identifiers are preserved exactly as strings.
- Document metadata from the source files is retained.
- Train and test queries are written to separate files, determined by the official qrels splits.
- Every qrel must reference an existing document and query; violations fail validation.
- Train and test query ID sets must not overlap.

The dataset manifest records:

- Source URL.
- Download date.
- SHA-256 checksum of the downloaded archive.
- Actual counts of documents, train queries, test queries, and qrels per split.
- Validation results.

Downloaded and processed data files are excluded from Git.

### 6.2 Future: SQLite Document Store

SQLite will be introduced as the canonical metadata and document store when general-purpose document ingestion (TXT, Markdown, CSV) is implemented in Track B.

The primary document table should include:

```sql
CREATE TABLE documents (
    document_id TEXT PRIMARY KEY,
    title TEXT,
    text TEXT NOT NULL,
    source TEXT,
    scope TEXT,
    metadata_json TEXT,
    created_at TEXT,
    updated_at TEXT
);
```

The initial database should be located in:

`data/local/cortex.db`

Database files must be excluded from Git.

### 6.3 Retrieval Index Storage

Derived indexes will be stored separately from the canonical document database.

Suggested local structure:

```text
data/processed/scifact/
│
├── document_ids.json
├── tfidf_vectorizer.joblib
├── tfidf_matrix.npz
├── dense_embeddings.npy
├── bm25_tokens.json
└── index_manifest.json
```

The manifest should record:

- Dataset identifier.
- Corpus hash or version.
- Embedding model identifier.
- Embedding dimension.
- Preprocessing configuration.
- Index creation date.

### 6.4 Index Maintenance

The initial implementation will favor rebuilding indexes over implementing incremental updates.

When the underlying corpus changes:

1. Detect the corpus change.
2. Invalidate affected indexes.
3. Rebuild retrieval indexes.
4. Update the index manifest.
5. Validate document-ID alignment.

This approach is sufficient for the initial corpus size and avoids unnecessary index synchronization complexity.

### 6.5 Model Artifacts

Trained models and experimental artifacts will be stored locally.

Model metadata should record:

- Algorithm.
- Training dataset.
- Feature configuration.
- Hyperparameters.
- Training split.
- Validation results.
- Random seed.
- Model version.

Only small, intentionally selected demonstration artifacts should be committed to Git.

---

## 7. Retrieval Pipeline Architecture

### 7.1 Shared Retriever Interface

All retrieval algorithms should implement a standardized interface.

Conceptual Python interface:

```python
from abc import ABC, abstractmethod


class BaseRetriever(ABC):

    @abstractmethod
    def search(self, query: str, top_k: int):
        """Return ranked document candidates."""
        raise NotImplementedError
```

Standardized retrieval results should contain:

```python
{
    "document_id": "doc_001",
    "score": 0.85,
    "rank": 1,
    "retrieval_method": "dense"
}
```

This makes retrieval methods interchangeable.

Implemented in `retrieval/base.py`: `fit(documents)`, `score_all(query)`, `score_many(queries)` (batched score matrix, overridden by every retriever for efficiency), `ranks(scores)`, and `search(query, top_k)`.

### 7.1.1 Full-Corpus Scoring

In addition to `search`, each retriever exposes a method that returns a score for every document in the corpus for a given query, aligned to a shared document-ID order:

```python
class BaseRetriever(ABC):

    @abstractmethod
    def score_all(self, query: str) -> np.ndarray:
        """Return one score per corpus document, aligned to document_ids."""
        raise NotImplementedError
```

`search` is implemented by sorting the output of `score_all`.

For the SciFact corpus, full-corpus scoring is inexpensive. It guarantees that:

- Every candidate has a score and a true full-corpus rank from every retriever.
- RRF operates on complete rankings rather than truncated top-k lists.
- Feature generation requires no missing-value imputation.

Ties are broken deterministically by document ID.

### 7.2 BM25

BM25 will provide the primary probabilistic lexical retrieval baseline.

The implementation reproduces the `rank_bm25.BM25Okapi` formula (k1 = 1.5, b = 0.75, epsilon floor of 0.25 × average IDF for negative IDF values) but is vectorized as a sparse document-term weight matrix, so the full corpus is scored for all queries with one sparse matrix product. A unit test verifies score equality with `rank_bm25.BM25Okapi` when `rank-bm25` is installed.

Documents will be tokenized and indexed during corpus initialization. Indexes are rebuilt on each run (under one second for SciFact) rather than persisted; only dense embeddings are cached.

### 7.3 TF-IDF

TF-IDF will provide a statistical vector-space retrieval baseline.

The initial implementation will use scikit-learn's `TfidfVectorizer`.

The fitted vectorizer and document matrix will be stored locally.

### 7.4 Dense Retrieval

Dense retrieval will use Sentence Transformers. Document embeddings are cached in `data/processed/scifact/dense/<model>/` with a metadata file recording the model, resolved Hugging Face revision, dimension, and a SHA-256 fingerprint of the embedded document IDs and text; the cache is reused only when all of these match. The encoder is injectable so tests run without downloading a model.

Default model:

`sentence-transformers/all-MiniLM-L6-v2`

Processing:

1. Load the embedding model.
2. Generate document embeddings.
3. Normalize document vectors.
4. Generate query embeddings.
5. Calculate cosine similarity.
6. Return the highest-ranked documents.

For the initial 5,183-document corpus, exact similarity calculations using NumPy are sufficient.

FAISS or another approximate nearest-neighbor index may be introduced if corpus size or latency eventually warrants it.

### 7.5 Reciprocal Rank Fusion

RRF will combine the rankings generated by BM25, TF-IDF, and dense retrieval.

The initial formula:

\[
RRF(d)=\sum_{m \in M}
\frac{1}{k_0+rank_m(d)}
\]

Where:

- \(d\) is a candidate document.
- \(M\) is the set of retrieval methods.
- \(rank_m(d)\) is the document's rank for method \(m\).
- \(k_0=60\) is the initial rank constant.

Because each retriever ranks the full corpus (Section 7.1.1), every document receives a contribution from every retriever.

The combined results will be sorted by descending RRF score.

The initial ranking experiment will use the top 100 unique RRF candidates.

---

## 8. Machine Learning Pipeline Architecture

### 8.1 Feature Engineering

For each query-document candidate pair, generate a feature vector containing:

1. BM25 score.
2. TF-IDF similarity.
3. Dense embedding similarity.
4. BM25 rank.
5. TF-IDF rank.
6. Dense retrieval rank.
7. Term overlap.
8. Query length.
9. Document length.
10. Per-query max-normalized score for each retriever (score ÷ the query's maximum score for that retriever).
11. Per-query z-score for each retriever, computed within the query's candidate list.
12. RRF score and RRF rank.

Raw lexical scores scale with query length, so normalized features make scores comparable across queries for pointwise models.

Scores and ranks come from full-corpus scoring, so no values are missing.

Per-query normalization uses only that query's own candidates and never uses labels.

All feature transformations must be fitted using training data only.

### 8.2 Training Dataset Construction

For each training query:

1. Generate the top 100 RRF candidates.
2. Retrieve available qrel judgments.
3. Assign positive labels to judged relevant candidates.
4. Treat remaining unjudged candidates as presumed negatives.
5. Sample up to 20 negatives per query.
6. Generate feature vectors.
7. Record query IDs for grouped validation.

All relevant candidates must be retained.

Queries without positive candidates in the RRF pool must be counted and reported.

### 8.3 Training

The initial ranking models will include:

- Logistic Regression (`sklearn.linear_model.LogisticRegression`) with standardized features.
- Histogram-based Gradient Boosting (`sklearn.ensemble.HistGradientBoostingClassifier`).

Logistic Regression will provide a relatively simple supervised baseline.

Histogram-based Gradient Boosting will provide a nonlinear comparison. It trains substantially faster than `GradientBoostingClassifier` on this data size.

Both models will use the same training examples and feature definitions.

Hyperparameter selection uses a small grid (approximately 2–3 values per parameter), for example:

| Model | Parameter | Candidate values |
|---|---|---|
| Logistic Regression | `C` | 0.1, 1.0, 10.0 |
| HistGradientBoosting | `learning_rate` | 0.05, 0.1 |
| HistGradientBoosting | `max_depth` | 3, None |
| HistGradientBoosting | `max_iter` | 100, 300 |

Selection uses 5-fold grouped cross-validation. For each fold, the model is fit on sampled training rows and evaluated by reranking each validation query's full top-100 candidate list. The selection metric is mean NDCG@10. The selected configuration is refit on the full training split before test evaluation.

Grouping (`ranking.cv_grouping`):

- `query`: each query is its own group (the original Phase 3 protocol).
- `document` (default since v0.3): queries that share any relevant document are joined into one group (connected components of the query–document relevance graph). Whole groups are assigned to folds, largest first, to the currently smallest fold. On SciFact train this gives 490 groups (largest: 8 queries) and folds of 161–162 queries. Reason: with query grouping, folds share relevant documents, so CV rewarded a model that memorized documents (see DEV_LOG, 2026-12-06).

### 8.3.1 Feature sets and schema

Named feature subsets live in `ml/features.py` (`FEATURE_SETS`): `full` (17), `no_doc_length` (16), and `query_relative` (11: log ranks, per-query max-normalized scores and z-scores, RRF log rank, term overlap). `query_relative` is the default (`ranking.feature_set`) because the ablation showed it generalizes to unseen documents at almost no overall cost.

`FEATURE_SCHEMA_VERSION` is incremented whenever feature definitions or their order change. Saved models record the version, feature set, and feature names; `ml/registry.load_reranker` refuses a model whose version differs or whose features the current code does not produce.

### 8.4 Ranking Inference

At inference time:

1. Generate RRF candidates.
2. Calculate ranking features.
3. Load the selected trained model.
4. Generate relevance scores.
5. Sort candidates by descending relevance score.
6. Return the reranked results.

The model output is a ranking score, not a guarantee of calibrated relevance probability.

---

## 9. Evaluation Architecture

### 9.1 Evaluation Pipeline

The evaluation system will compare:

- BM25.
- TF-IDF.
- Dense retrieval.
- RRF.
- RRF + Logistic Regression.
- RRF + Gradient Boosting.

All learned rerankers will operate on the same RRF top-100 candidate pool.

### 9.2 Data Leakage Prevention

The evaluation pipeline must enforce the following rules:

1. Official test queries and qrels are reserved for final evaluation.
2. Training and validation are separated by query ID.
3. Negative sampling uses training data only.
4. Feature scaling is fitted on training data only.
5. Hyperparameter selection never accesses test labels.
6. Test results are calculated after model selection is complete.

The shared document corpus may be used to build unsupervised retrieval indexes because the document collection itself is not the supervised test-label information.

### 9.3 Evaluation Metrics

The evaluation module will implement:

- NDCG@10.
- Precision@5.
- Recall@100.
- MRR@10.

All metrics will be macro-averaged across queries.

Candidate Recall@100 will be reported separately from reranking quality.

### 9.4 Experiment Results

Each experiment should produce:

- Machine-readable metrics.
- Model configuration.
- Dataset information.
- Random seed.
- Runtime measurements.
- Optional per-query results.

Suggested output:

```text
experiments/results/
└── scifact/
    └── run_001/
        ├── metrics.json
        ├── config.json
        ├── per_query_results.csv
        └── summary.md
```

Results should be reproducible through a single benchmark execution script.

---

## 10. Configuration Management

Experiment configurations should be separated from implementation code.

Initial configuration:

`configs/scifact.toml`

Configuration files are read with Python 3.12's built-in `tomllib`. No additional configuration dependency is required.

Conceptual example:

```toml
[dataset]
name = "scifact"
source_url = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
split_train = "train"
split_test = "test"

[preprocessing]
document_fields = ["title", "text"]
lowercase = true
token_pattern = "\\b\\w+\\b"
remove_stopwords = true
stemming = false

[embedding]
model = "sentence-transformers/all-MiniLM-L6-v2"
normalize = true
batch_size = 32

[retrieval]
top_k = 100
rrf_k = 60

[ranking]
models = ["logistic_regression", "hist_gradient_boosting"]
negative_samples_per_query = 20
cv_folds = 5
selection_metric = "ndcg@10"

[ranking.logistic_regression]
C = [0.1, 1.0, 10.0]

[ranking.hist_gradient_boosting]
learning_rate = [0.05, 0.1]
max_depth = [3, 0]       # 0 = unlimited, mapped to None (TOML has no null)
max_iter = [100, 300]

[evaluation]
metrics = ["ndcg@10", "precision@5", "recall@100", "mrr@10"]

[experiment]
random_seed = 42
```

Actual model hyperparameters and other implementation-specific options should be added as experiments evolve.

---

## 11. External Interfaces

### 11.1 REST API

Future FastAPI implementation.

Potential endpoints:

| Endpoint | Purpose |
|---|---|
| `POST /search` | Retrieve documents |
| `POST /context` | Construct context packages |
| `POST /documents` | Add documents |
| `DELETE /documents/{id}` | Delete documents |
| `POST /feedback` | Submit retrieval feedback |
| `GET /health` | Check service status |

### 11.2 MCP Integration

Future MCP server implementation.

Potential tools:

- `search_context`
- `build_context`
- `store_memory`
- `update_memory`
- `inspect_memory`
- `provide_feedback`

The MCP implementation must invoke the same core interfaces as the REST API.

### 11.3 Local LLM Integration

Future integration with local model servers such as LM Studio.

Cortex will provide retrieved and ranked information. The external LLM will remain responsible for reasoning and generating responses.

---

## 12. Testing Architecture

Testing will be organized into three categories.

### 12.0 Continuous Integration

`.github/workflows/ci.yml` runs `ruff check`, `mypy src`, and `pytest` on every push to `main` and on pull requests, with Python 3.12 and `pip install -e ".[dev]"`. PyTorch is not installed in CI: tests use a stand-in encoder, and real-data tests skip when the dataset is absent.

### 12.1 Unit Tests

Validate individual components:

- Document preprocessing.
- Tokenization.
- BM25 ranking.
- TF-IDF similarity.
- Embedding generation.
- RRF calculations.
- Feature extraction.
- Metric calculations.

### 12.2 Integration Tests

Validate interactions between components:

- Document ingestion and database storage.
- Database retrieval and index construction.
- Combined retrieval pipelines.
- Ranking model loading and inference.
- Full benchmark execution.

### 12.3 Evaluation Tests

Validate experimental correctness:

- Query-level train/test separation.
- Negative sampling.
- Feature consistency.
- Metric calculations against known examples.
- Candidate recall calculations.
- Reproducibility under fixed seeds.

Tests must include controlled examples with known expected outcomes.

---

## 13. Development Priorities

### Academic Implementation

**Phase 0:** Repository and environment.

**Phase 1:** SciFact ingestion and preprocessing.

**Phase 2:** BM25, TF-IDF, dense retrieval, and RRF.

**Phase 3:** Feature engineering, supervised ranking, and evaluation.

These components constitute the initial academic implementation.

### Long-Term Application

**Phase 4:** Document chunking and context construction.

**Phase 5:** REST and MCP integration.

**Phase 6:** Adaptive ranking and feedback.

**Phase 7:** Memory management and user modeling.

**Phase 8:** Dashboard, monitoring, and external integrations.

---

## 14. Query-Time Engine (v0.4, thin slice)

The engine makes Cortex usable on the user's own documents. Modules:

| Module | Responsibility |
|---|---|
| `store/chunking.py` | Frontmatter parsing; Markdown split on headings (code fences respected), then packed to ~220 words with ~30-word overlap; `chunk_pages` packs PDF pages with page-range headings |
| `store/pdf.py` | PDF text-layer extraction with pypdf (per page; cleans surrogates/control characters); generic embedded titles fall back to the file name; extraction method recorded in document metadata |
| `store/db.py` | SQLite (stdlib `sqlite3`): `documents`, `chunks`, `embeddings`; foreign keys cascade chunk deletion |
| `store/ingest.py` | Folder sync into a scope: add new, re-chunk changed (SHA-256 of content), skip unchanged, remove deleted |
| `core/engine.py` | `Cortex`: builds the in-memory index from the store, scoped `search()`, optional reranker, `build_context()` |
| `context/builder.py` | MMR selection, token budget, `<source>` rendering with provenance, untrusted-content header and tag neutralization |
| `interfaces/commands.py` | `cortex ingest / search / context / docs` |
| `interfaces/mcp_server.py` | MCP stdio server (JSON-RPC 2.0, stdlib only): `search_context`, `build_context`, `list_scopes` |

Design decisions:

- **IDs.** `document_id = "<scope>:<relative path>"`; `chunk_id = "<document_id>#<ordinal>"`. Stable across re-ingestion.
- **Index lifecycle.** BM25 and TF-IDF are refit from the store when the engine first searches (well under a second for thousands of chunks). Dense embeddings are cached in SQLite, keyed by the SHA-256 of the exact model input and the model identifier; only new or changed chunks are embedded, and unused embeddings are pruned.
- **Scope enforcement.** Out-of-scope chunks get a score of minus infinity in every retriever before ranking and fusion, so in-scope ranks equal ranks computed on the in-scope subset alone. The MCP server takes an allowlist at startup; a tool call can only narrow it. Known limitation: BM25/TF-IDF IDF statistics are computed over all scopes.
- **Reranker.** `engine.reranker = "latest"` loads the newest model in `models_dir` that passes `load_reranker`'s schema check, and falls back to RRF otherwise. It needs all three retrievers. It was trained on SciFact; transfer to personal notes is unmeasured (roadmap B5).
- **No new dependencies.** SQLite and the MCP server use only the standard library; the official MCP SDK can replace the hand-written server later if its features are needed.

## 15. Architectural Constraints and Future Considerations

- The initial implementation targets Python 3.12.
- Phase 1 uses file-based dataset storage; SQLite is introduced with general-purpose document ingestion.
- Exact vector similarity is preferred over approximate indexing until performance requires otherwise.
- Embedding models must be replaceable.
- Retrieval algorithms must share a common interface.
- Ranking models must be independently trainable and replaceable.
- The initial implementation must not depend on a specific LLM.
- Dataset and model artifacts must remain separate from source code.
- Scope filtering must be enforced before retrieval results are returned.
- Retrieved documents must be treated as untrusted information.

Future architecture changes should preserve these principles unless a documented technical reason justifies a change.

---

**End of Architecture Specification — Version 0.4.0**