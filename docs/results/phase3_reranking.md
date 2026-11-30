# Phase 3 reranking results — SciFact

Snapshot of run `20261130-005009_phase3_reranking` (full outputs and trained models are kept locally under `experiments/results/` and `models/`, which are not committed). Bold marks the best value in each column.

## Test split (300 queries, evaluated once)

| Method | NDCG@10 | P@5 | R@100 | MRR@10 |
|---|---:|---:|---:|---:|
| BM25 | 0.6701 | 0.1580 | 0.8859 | 0.6386 |
| TF-IDF | 0.5800 | 0.1413 | 0.8882 | 0.5426 |
| Dense | 0.6451 | 0.1640 | 0.9250 | 0.6047 |
| RRF | 0.6835 | 0.1633 | **0.9517** | 0.6478 |
| RRF + LR | 0.7163 | 0.1733 | **0.9517** | 0.6804 |
| RRF + HGB | **0.7314** | **0.1747** | **0.9517** | **0.6944** |

Rerankers reorder the same top-100 RRF candidates, so their R@100 equals RRF's by construction.

## Paired comparison against RRF (test)

| Model | Queries | Metric | Δ mean | 95% bootstrap CI | Wilcoxon p | wins / ties / losses |
|---|---|---|---:|---|---:|---|
| RRF + LR | all (300) | NDCG@10 | +0.0328 | [+0.0146, +0.0512] | 0.000468 | 63 / 209 / 28 |
| RRF + LR | all (300) | MRR@10 | +0.0326 | [+0.0124, +0.0533] | 0.00206 | 55 / 218 / 27 |
| RRF + LR | seen (193) | NDCG@10 | +0.0406 | [+0.0188, +0.0632] | 0.000379 | 42 / 136 / 15 |
| RRF + LR | unseen (107) | NDCG@10 | +0.0187 | [-0.0127, +0.0515] | 0.269 | 21 / 73 / 13 |
| RRF + HGB | all (300) | NDCG@10 | +0.0479 | [+0.0284, +0.0690] | 8.4e-06 | 64 / 212 / 24 |
| RRF + HGB | all (300) | MRR@10 | +0.0465 | [+0.0248, +0.0693] | 2.71e-05 | 55 / 224 / 21 |
| RRF + HGB | seen (193) | NDCG@10 | +0.0638 | [+0.0408, +0.0895] | 4.85e-07 | 50 / 130 / 13 |
| RRF + HGB | unseen (107) | NDCG@10 | +0.0193 | [-0.0148, +0.0575] | 0.459 | 14 / 82 / 11 |

## Seen vs. unseen relevant documents (test)

*Seen*: every relevant document for the test query is also relevant to some training query.

### Seen (193 queries)

| Method | NDCG@10 | P@5 | R@100 | MRR@10 |
|---|---:|---:|---:|---:|
| BM25 | 0.6634 | 0.1534 | 0.8964 | 0.6248 |
| RRF | 0.6717 | 0.1585 | **0.9585** | 0.6288 |
| RRF + LR | 0.7123 | 0.1710 | **0.9585** | 0.6735 |
| RRF + HGB | **0.7355** | **0.1782** | **0.9585** | **0.6901** |

### Unseen (107 queries)

| Method | NDCG@10 | P@5 | R@100 | MRR@10 |
|---|---:|---:|---:|---:|
| BM25 | 0.6822 | 0.1664 | 0.8670 | 0.6636 |
| RRF | 0.7048 | 0.1720 | **0.9393** | 0.6822 |
| RRF + LR | 0.7235 | **0.1776** | **0.9393** | 0.6928 |
| RRF + HGB | **0.7241** | 0.1682 | **0.9393** | **0.7021** |

## Model selection (grouped CV on train only)

| Model | Selected parameters | CV NDCG@10 | RRF on same folds |
|---|---|---:|---:|
| RRF + LR | C=1.0 | 0.7227 ± 0.0148 | 0.6884 |
| RRF + HGB | learning_rate=0.1, max_depth=0, max_iter=100 | 0.7343 ± 0.0204 | 0.6884 |

## Top features (permutation importance on training rows)

- RRF + LR: `dense_max_norm` (0.112), `bm25_max_norm` (0.108), `bm25_zscore` (0.082), `dense_zscore` (0.051), `bm25_log_rank` (0.013)
- RRF + HGB: `bm25_max_norm` (0.162), `dense_max_norm` (0.078), `doc_log_length` (0.035), `bm25_zscore` (0.033), `rrf_log_rank` (0.025)

## Notes

- Candidate recall@100 (relevant documents found / all relevant, pooled over queries; R@100 in the tables is averaged per query): train 0.9434, test 0.9558. Train queries with no relevant candidate: 41 of 809 (they add no positive rows).
- Training rows: 17047 (867 positive), up to 20 presumed negatives per query, class_weight=balanced.
- CV: 5-fold KFold over training query IDs (shuffled, seed 42); fit on sampled rows; rerank full candidate lists of held-out queries.
- Runtime: 107.6 s.
