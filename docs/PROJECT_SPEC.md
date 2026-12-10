# Cortex — Project Specification

**Project:** Cortex: Adaptive ML Context Engine  
**Version:** 0.3.1  
**Status:** Academic prototype specification (Track A) — **complete** (Phases 0–3, December 2026). Kept as the
record of the course project's scope and methodology. Long-term direction now lives in the owner's *Cortex Project
Charter* (local notes, to be added to `docs/` after review); current implementation is described in
`ARCHITECTURE.md`, usage in `USER_MANUAL.md`.  
**Project Type:** Applied Machine Learning / Information Retrieval / NLP / AI Infrastructure  
**Primary Language:** Python 3.12  
**Deployment Target:** Local-first, initially Windows 10/11  
**License:** MIT (proposed)

---

## 1. Project Overview

### 1.1 Purpose

Cortex is a locally deployable, machine learning-based context processing engine designed to improve information retrieval, relevance ranking, and context selection for large language models (LLMs) and AI agents.

Rather than functioning as an independent conversational AI, Cortex provides specialized machine learning capabilities through reusable software interfaces.

The system will retrieve relevant information from locally stored knowledge sources, rank candidate information using machine learning, and eventually construct optimized context packages for downstream AI applications.

### 1.2 Problem Statement

LLMs have limitations when working with persistent, user-specific information and large collections of external knowledge.

Common challenges include:

- Limited effective context capacity.
- Inefficient retrieval of relevant information.
- Poor prioritization of retrieved information.
- Redundant or outdated contextual information.
- Difficulty maintaining persistent knowledge.
- Lack of user-specific adaptation.
- Privacy concerns associated with external information storage.

Existing retrieval-augmented generation (RAG) systems address some of these problems but often rely on relatively simple retrieval and ranking strategies.

Cortex will investigate whether specialized machine learning models can improve retrieval relevance and context efficiency while operating locally.

### 1.3 Proposed Solution

Develop a modular machine learning system incorporating:

1. Document ingestion and preprocessing.
2. Lexical and semantic information retrieval.
3. Hybrid retrieval using reciprocal rank fusion.
4. Supervised machine learning-based relevance ranking.
5. Context selection and optimization.
6. Privacy-aware information management.
7. Standardized interfaces for external AI applications.

The initial academic implementation will prioritize information retrieval and supervised ranking. Context optimization, adaptive personalization, and agent integration will follow as separate development phases.

---

## 2. Project Objectives

### 2.1 Academic Objectives

**AO1 – Information Retrieval**

Implement and compare traditional lexical retrieval and semantic embedding-based retrieval.

**AO2 – Hybrid Retrieval**

Implement reciprocal rank fusion to combine results from multiple retrieval approaches.

**AO3 – Machine Learning-Based Ranking**

Train and evaluate supervised ranking models using labeled query-document relevance data.

**AO4 – Experimental Evaluation**

Measure retrieval and ranking performance using established information retrieval metrics and a reproducible evaluation pipeline.

**AO5 – Local Execution**

Demonstrate that the retrieval and ranking pipeline can operate without external inference services.

### 2.2 Long-Term Software Objectives

- Context construction and token-budget optimization.
- Feedback-based retrieval improvements.
- User preference modeling.
- Persistent memory management.
- Context scope isolation.
- REST API and MCP integration.
- Multiple embedding and ranking model support.

---

## 3. Development Tracks and Scope

Cortex has two distinct development tracks.

### 3.1 Track A: Academic Research Prototype

**Primary deliverable:** A reproducible machine learning experiment demonstrating the effectiveness and limitations of supervised relevance ranking.

The academic implementation includes:

| ID | Feature | Priority |
|---|---|---|
| A001 | BEIR SciFact dataset ingestion | Critical |
| A002 | Document and query preprocessing | Critical |
| A003 | BM25 retrieval | Critical |
| A004 | TF-IDF retrieval | Critical |
| A005 | Dense embedding retrieval | Critical |
| A006 | Reciprocal rank fusion | High |
| A007 | Labeled ranking dataset generation | Critical |
| A008 | Logistic Regression ranking | Critical |
| A009 | Histogram-based Gradient Boosting ranking | High |
| A010 | Retrieval evaluation framework | Critical |
| A011 | Reproducible experiment pipeline | Critical |
| A012 | Results visualization and documentation | High |

### 3.2 Track B: Full Cortex Application

The long-term application will expand the research prototype into reusable local AI infrastructure.

Planned features:

- General-purpose document ingestion.
- Configurable document chunking.
- Context construction and token-budget optimization.
- REST API.
- MCP server.
- Adaptive user modeling.
- Feedback-based learning.
- Persistent memory management.
- Privacy and context scope controls.
- Local LLM integration.
- Optional graphical dashboard.

Track B must not unnecessarily delay Track A.

### 3.3 Out of Scope for the Academic Prototype

- Full conversational AI implementation.
- Training or fine-tuning large language models.
- User psychological or medical profiling.
- Multi-user authentication.
- Cloud-based inference.
- Production-grade context management.
- Full REST/MCP integration.
- Automated online learning.

---

## 4. Dataset and Data Management

### 4.1 Primary Dataset

**Dataset:** BEIR SciFact

Source: https://github.com/beir-cellar/beir

SciFact is a scientific information retrieval benchmark containing approximately:

- 5,183 scientific abstracts.
- Official training and test query splits.
- 300 held-out test queries.
- Relevance judgments (qrels) identifying relevant documents.

The official training and test splits will be used for supervised model development and independent evaluation.

Exact dataset counts will be recorded by the ingestion script rather than hardcoded.

The dataset will be downloaded and stored locally. Original dataset files will not be committed to the Git repository.

### 4.2 Training and Evaluation Splits

- Training: Official SciFact training queries and relevance judgments.
- Validation: Grouped cross-validation within the training split.
- Testing: Official SciFact test queries and relevance judgments.

Test labels must not be used during training, feature selection, hyperparameter tuning, or model selection.

Training and validation partitions must be separated by query ID, not individual query-document rows.

### 4.3 Relevance Labels

Each query-document pair will be associated with its dataset relevance judgment.

For the initial ranking experiment:

- Relevant documents with positive qrel scores are positive examples.
- Retrieved documents without positive qrels are treated as presumed negatives.
- Unjudged documents must not be represented as definitively known irrelevant documents in research reporting.

### 4.4 Negative Sampling

Candidate documents will be generated using the top 100 RRF results per query, where each retriever first scores the full corpus (Section 6.7).

For each training query:

- Retain all relevant documents found in the candidate set.
- Sample up to 20 presumed negatives uniformly at random from the remaining candidates.
- Use a fixed random seed for reproducibility.
- Apply class weighting or sample weighting where appropriate.

Negative sampling applies only to rows used for model fitting. Validation and test queries are always evaluated by reranking their complete top-100 candidate lists, never a subsample (Section 7.3).

Queries without a retrieved positive candidate will not contribute positive training pairs. Their number and the resulting positive-candidate coverage must be reported.

### 4.5 Text Preprocessing

Preprocessing choices materially affect lexical retrieval results and shall be recorded in the experiment configuration.

Initial settings:

| Setting | Lexical retrieval (BM25, TF-IDF) | Dense retrieval |
|---|---|---|
| Document text | `title + " " + text` | `title + " " + text` |
| Query text | Original query text | Original query text |
| Lowercasing | Yes | No (handled by model tokenizer) |
| Tokenization | Regular expression word tokens (`\b\w+\b`) | Model tokenizer |
| Stopword removal | Yes (scikit-learn English stopword list) | No |
| Stemming | No (configurable; may be evaluated later) | No |

BM25 and TF-IDF shall share the same tokenizer so that differences between them reflect the scoring model rather than preprocessing.

### 4.6 Known Dataset Characteristics

Recorded from the Phase 1 run (see `data/processed/scifact/dataset_manifest.json`):

- 5,183 documents; 809 training queries (919 qrels); 300 test queries (339 qrels).
- All relevance labels are binary (relevance = 1); approximately 1.13 relevant documents per query.
- SciFact claims frequently occur in near-paraphrase or negated pairs that share evidence documents. 181 of 283 relevant test documents are also relevant to at least one training query, and for 193 of 300 test queries all relevant documents appear in the training qrels.

Consequences:

- Ranking features must not include document identifiers or any per-document prior derived from training labels.
- Phase 3 test results will be reported overall and separately for test queries whose relevant documents were or were not seen in the training qrels (Section 7.3).

### 4.7 Future Custom Datasets

A separate synthetic or manually curated dataset may eventually be used to demonstrate personalized retrieval.

Personal conversations, private documents, and sensitive information will not be included in the public academic dataset.

---

## 5. Functional Requirements

### 5.1 Dataset Ingestion

**FR-001:** The system shall download or load the official SciFact corpus, queries, and relevance judgments.

**FR-002:** The system shall preserve original document and query identifiers.

**FR-003:** The system shall validate dataset integrity and document counts.

**FR-004:** The system shall maintain separate training and test query collections.

**FR-005:** The system shall store dataset metadata and provenance.

**FR-006:** The system shall support future ingestion of TXT, Markdown, and CSV documents.

For CSV ingestion, each row shall initially represent one document, with configurable identifier, title, and text columns.

### 5.2 Information Retrieval

**FR-007:** The system shall support BM25 retrieval.

**FR-008:** The system shall support TF-IDF retrieval.

**FR-009:** The system shall support dense semantic retrieval.

**FR-010:** The system shall support reciprocal rank fusion.

**FR-011:** Retrieval methods shall expose a shared interface.

**FR-012:** Retrieval shall support configurable candidate counts.

**FR-013:** Retrieval results shall preserve document identifiers, scores, and ranks.

### 5.3 Machine Learning Ranking

**FR-014:** The system shall generate labeled query-document training pairs.

**FR-015:** The system shall support supervised relevance classification.

**FR-016:** The system shall implement Logistic Regression and histogram-based Gradient Boosting ranking approaches.

**FR-017:** The system shall prevent query-level data leakage.

**FR-018:** The system shall support reproducible model training.

**FR-019:** The system shall save and load trained model artifacts.

### 5.4 Evaluation

**FR-020:** The system shall calculate NDCG@10.

**FR-021:** The system shall calculate Precision@5.

**FR-022:** The system shall calculate Recall@100.

**FR-023:** The system shall calculate MRR@10.

**FR-024:** The system shall evaluate lexical, dense, hybrid, and learned ranking approaches.

**FR-025:** The system shall preserve experiment configurations and results.

**FR-026:** The system shall support reproducible execution of the complete benchmark.

### 5.5 Long-Term Application Requirements

**FR-027:** The system shall eventually support document updates and deletion.

**FR-028:** The system shall rebuild affected retrieval indexes when underlying documents change.

**FR-029:** The system shall support context construction with configurable token budgets.

**FR-030:** The system shall support context scope filtering enforced within the retrieval layer.

**FR-031:** The system shall expose core functionality through interchangeable interfaces.

**FR-032:** The system shall eventually support explicit retrieval feedback and adaptive ranking.

---

## 6. Machine Learning Methodology

### 6.1 Primary Research Question

Can a locally deployed, machine learning-based relevance ranking system improve information retrieval performance compared to conventional lexical, semantic, and hybrid retrieval methods?

### 6.2 Research Hypotheses

**H1:** Dense semantic retrieval (`all-MiniLM-L6-v2`) will achieve a higher mean NDCG@10 than BM25 and TF-IDF on the official SciFact test queries.

**H2:** A supervised ranking model (Logistic Regression or histogram-based Gradient Boosting) that reranks the RRF top-100 candidates will achieve a higher mean NDCG@10 than the RRF ordering of the same candidates on the official SciFact test queries.

MRR@10 and Precision@5 will be reported as supporting evidence for both hypotheses.

Previously published BEIR results show strong lexical baselines on SciFact, with BM25 performing comparably to or better than small dense models. H1 is therefore a genuine test rather than an expected outcome, and published BM25 results serve as a sanity check for the local implementation.

These hypotheses are subject to experimental validation. Negative or inconclusive findings remain valid research outcomes.

### 6.3 Baseline Retrieval Approaches

| Approach | Description |
|---|---|
| BM25 | Probabilistic lexical retrieval |
| TF-IDF | Statistical lexical retrieval |
| Dense retrieval | Sentence embedding similarity |
| RRF | Reciprocal rank fusion of the three retrieval methods |

RRF will use a configurable rank constant, initially set to 60.

### 6.4 Embedding Model

Default model:

`sentence-transformers/all-MiniLM-L6-v2`

The model will be downloaded and cached locally.

The model identifier and revision shall be recorded in experiment configuration.

Embeddings will be normalized and compared using cosine similarity or equivalent dot-product calculations.

Alternative embedding models may be evaluated later.

### 6.5 Ranking Algorithms

Initial supervised algorithms:

1. Logistic Regression (`sklearn.linear_model.LogisticRegression`).
2. Histogram-based Gradient Boosting (`sklearn.ensemble.HistGradientBoostingClassifier`).

Both models use a small hyperparameter grid (approximately 2–3 values per parameter) selected by grouped cross-validation (Section 7.3).

Optional advanced comparison:

`cross-encoder/ms-marco-MiniLM-L-6-v2`

The cross-encoder is an optional stretch goal and is not required for academic completion.

### 6.6 Ranking Features

Each query-document candidate pair may include:

| Feature | Description |
|---|---|
| BM25 score | Lexical retrieval score |
| TF-IDF score | Vector-space similarity |
| Dense score | Embedding cosine similarity |
| BM25 rank | Position in BM25 results |
| TF-IDF rank | Position in TF-IDF results |
| Dense rank | Position in semantic results |
| Term overlap | Query-document lexical overlap |
| Query length | Query token or word count |
| Document length | Document token or word count |
| Normalized scores | Each retriever's score divided by the query's maximum score for that retriever |
| Standardized scores | Each retriever's score as a z-score within the query's candidate list |
| RRF score and rank | Fused score and position in the RRF candidate list |

Raw lexical scores scale with query length and are not directly comparable across queries. Per-query normalized features address this for pointwise models.

Every candidate receives a score and rank from every retriever (Section 6.7), so no missing-value imputation is required.

Feature scaling and preprocessing must be fitted on training data only. Per-query normalization uses only the query's own candidate list and does not use labels.

### 6.7 Candidate Generation

For each query:

1. Score every corpus document using BM25.
2. Score every corpus document using TF-IDF.
3. Score every corpus document using dense embeddings.
4. Compute each document's full-corpus rank for each retriever.
5. Combine the full rankings using RRF.
6. Select the top 100 unique candidate documents.
7. Generate ranking features from the full-corpus scores and ranks.
8. Associate candidates with available relevance judgments.

Full-corpus scoring is computationally inexpensive for the SciFact corpus and guarantees that every candidate has a score and rank from every retriever.

The same candidate-generation procedure will be applied to held-out test queries.

### 6.8 Model Validation

Use 5-fold grouped cross-validation by query ID within the official training split.

The model selection metric is mean NDCG@10 over validation queries, computed using the protocol in Section 7.3.

Hyperparameter selection must not use the official test split.

Use fixed random seeds for candidate generation, negative sampling, and model initialization where applicable.

---

## 7. Evaluation Methodology

### 7.1 Primary Metrics

| Metric | Purpose |
|---|---|
| NDCG@10 | Ranking quality with relevance positions |
| Precision@5 | Proportion of relevant documents in the first five results |
| Recall@100 | Coverage of relevant documents in the candidate pool |
| MRR@10 | Position of the first relevant document |

Metrics will be calculated per query and macro-averaged across the evaluation set.

### 7.2 Comparison Groups

The evaluation will compare:

1. BM25.
2. TF-IDF.
3. Dense retrieval.
4. RRF.
5. RRF followed by Logistic Regression reranking.
6. RRF followed by histogram-based Gradient Boosting reranking.

All rerankers will operate on the same top-100 RRF candidate set.

Candidate Recall@100 will be reported separately because reranking cannot recover documents absent from the candidate set. Because reranking only reorders the same 100 candidates, Recall@100 is identical for RRF and both rerankers by construction and will be reported once for those rows.

### 7.3 Evaluation Protocol

Validation and testing use the same procedure so that model selection optimizes the reported objective:

1. Fit the model on sampled training rows (all positives plus up to 20 presumed negatives per query) from the training folds.
2. For each held-out query, score all of its top-100 RRF candidates.
3. Sort candidates by model score and compute per-query metrics.
4. Macro-average metrics across held-out queries.

During cross-validation the held-out queries are the validation fold. For final evaluation, the selected configuration is refit on the full training split and the held-out queries are the official test queries.

The official test split is evaluated once, after model selection is complete. Row-level classification metrics such as accuracy or AUC on sampled rows shall not be used for model selection.

Queries with no relevant document in the candidate set receive a score of zero for ranking metrics and remain in the macro-average.

Test results for learned rerankers will additionally be reported for two subgroups: test queries whose relevant documents all appear in the training qrels ("seen") and the remaining queries ("unseen"). A reranker that improves only the seen subgroup indicates memorization rather than generalizable ranking.

### 7.4 Experimental Reproducibility

Every experiment shall record:

- Dataset and split.
- Dataset source and version.
- Model identifiers.
- Random seeds.
- Feature configuration.
- Ranking algorithm.
- Hyperparameters.
- Evaluation metrics.
- Software versions.

### 7.5 Future Context Optimization Research

A future hypothesis will investigate whether relevance-aware context selection improves relevant information coverage under a fixed token budget.

A proposed metric is relevant-chunk recall per 1,000 tokens.

End-to-end LLM answer evaluation may be introduced as a separate experiment using a fixed local model and controlled evaluation questions.

Neither experiment is required for the initial academic prototype.

---

## 8. Architecture and Technology

### 8.1 Architecture Principles

- Modular monolithic architecture.
- Separation of ML implementation and application interfaces.
- Replaceable retrieval and ranking algorithms.
- Local-first data management.
- Reproducible experimental pipelines.
- Extensible document and retrieval abstractions.

### 8.2 Technology Stack

| Component | Technology |
|---|---|
| Language | Python 3.12 |
| Environment | venv |
| Package management | pip |
| Project metadata | pyproject.toml |
| ML | scikit-learn |
| Deep learning | PyTorch |
| Embeddings | Sentence Transformers |
| Retrieval | BM25, TF-IDF, NumPy |
| Configuration | TOML via Python 3.12 built-in `tomllib` |
| Database | SQLite (Track B; not required for Phase 1) |
| Data processing | NumPy, Pandas, SciPy |
| Dataset benchmark | BEIR SciFact data files (direct download; the `beir` Python package is not used) |
| API | FastAPI (future phase) |
| Agent integration | MCP (future phase) |
| Testing | pytest |
| Code quality | Ruff, mypy |
| Version control | Git / GitHub |

The `beir` Python package is intentionally avoided because it depends on `pytrec_eval`, which requires native build tools on Windows. Dataset parsing and evaluation metrics are implemented directly and verified with unit tests.

FAISS is not required for the initial implementation. Exact similarity search using NumPy or scikit-learn is sufficient for the SciFact corpus.

PyTorch installation instructions shall account for platform-specific CUDA builds. The CUDA-enabled installation should be performed using the appropriate PyTorch package index before installing dependent ML packages.

### 8.3 Dataset and Index Maintenance

The canonical corpus will be stored separately from derived retrieval indexes.

When documents are modified or deleted, affected indexes shall initially be rebuilt rather than relying on unsupported incremental updates.

---

## 9. Development Phases

### Track A: Academic Prototype

| Phase | Description | Completion Criteria |
|---|---|---|
| 0 | Project foundation | Repository, environment, specification |
| 1 | Dataset ingestion | SciFact corpus, queries, qrels |
| 2 | Retrieval | BM25, TF-IDF, dense, RRF |
| 3 | ML ranking and evaluation | Trained models, reproducible results |

**Academic completion is defined by the successful completion of Phases 0–3.**

#### Phase 1 Definition: Dataset Ingestion

**Objective:** Establish a reproducible local SciFact dataset pipeline.

**Acceptance criteria:**

- Download the official SciFact dataset without installing the BEIR Python package.
- Parse corpus, queries, and relevance judgments.
- Preserve document and query identifiers.
- Preserve official train/test separation.
- Validate document references in qrels.
- Record actual dataset counts.
- Store downloaded and processed data locally.
- Add tests for parsing, identifiers, and split integrity.
- Document dataset provenance and processing decisions.

**Explicitly excluded:** SQLite, embeddings, retrieval algorithms, and ranking models.

Phase 1 uses file-based storage. SQLite will be introduced with general-purpose document ingestion in Track B.

A context builder and REST API are not required for the academic submission.

### Track B: Full Application

| Phase | Description |
|---|---|
| 4 | Context construction and optimization |
| 5 | REST API and MCP integration |
| 6 | Feedback and adaptive learning |
| 7 | Memory management and personalization |
| 8 | Dashboard, monitoring, and portfolio development |

Track B extends the academic implementation.

---

## 10. Academic Acceptance Criteria

The academic prototype is complete when:

1. The official SciFact dataset is ingested and validated.
2. BM25, TF-IDF, and dense retrieval are implemented.
3. RRF combines retrieval results.
4. Training pairs are generated from the official training qrels.
5. Query-level data leakage is prevented.
6. Logistic Regression and histogram-based Gradient Boosting models are trained and compared.
7. Evaluation is conducted on the untouched official test split.
8. NDCG@10, Precision@5, Recall@100, and MRR@10 are reported.
9. A reproducible experiment script produces the final results table.
10. Findings, limitations, and conclusions are documented.

---

## 11. Future Development Opportunities

Potential extensions include:

- Document chunking and hierarchical retrieval.
- Token-budget-aware context optimization.
- Temporal knowledge modeling.
- Adaptive user preference learning.
- Contextual bandit-based retrieval optimization.
- Knowledge graph integration.
- Multi-agent knowledge sharing.
- Robotics and sensor data integration.
- Automated retrieval strategy selection.

These features should be evaluated independently rather than assumed to be part of the core project.

---

## 12. Project Success Criteria

Cortex will be considered successful as an academic machine learning project if it demonstrates:

1. A functional local information retrieval pipeline.
2. A reproducible supervised ML training process.
3. Quantitative comparisons between established retrieval baselines and learned ranking models.
4. Evidence supporting or rejecting the research hypotheses.
5. Clear documentation of methodology and limitations.
6. A foundation for future integration into external AI applications.

The primary measure of success is not the number of implemented features, but whether the machine learning components provide measurable improvements over established baselines.

---

**End of Project Specification — Version 0.3.0**