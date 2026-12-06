# Phase 3 reranking results — SciFact

Snapshot of run `20261206-061438_phase3_reranking`. Current defaults: `query_relative` features, document-grouped CV, seed 42. The original 17-feature result is in `phase3_reranking.md`.

## Test split (300 queries, evaluated once)

| Method | NDCG@10 | P@5 | R@100 | MRR@10 |
|---|---:|---:|---:|---:|
| BM25 | 0.6701 | 0.1580 | 0.8859 | 0.6386 |
| TF-IDF | 0.5800 | 0.1413 | 0.8882 | 0.5426 |
| Dense | 0.6451 | 0.1640 | 0.9250 | 0.6047 |
| RRF | 0.6835 | 0.1633 | **0.9517** | 0.6478 |
| RRF + LR | 0.7145 | **0.1740** | **0.9517** | 0.6793 |
| RRF + HGB | **0.7279** | 0.1713 | **0.9517** | **0.6903** |

Rerankers reorder the same top-100 RRF candidates, so their R@100 equals RRF's by construction.

## Paired comparison against RRF (test)

| Model | Queries | Metric | Δ mean | 95% bootstrap CI | Wilcoxon p | wins / ties / losses |
|---|---|---|---:|---|---:|---|
| RRF + LR | all (300) | NDCG@10 | +0.0310 | [+0.0135, +0.0492] | 0.000677 | 60 / 212 / 28 |
| RRF + LR | all (300) | MRR@10 | +0.0315 | [+0.0119, +0.0515] | 0.00202 | 52 / 221 / 27 |
| RRF + LR | seen (193) | NDCG@10 | +0.0363 | [+0.0147, +0.0585] | 0.000953 | 39 / 138 / 16 |
| RRF + LR | unseen (107) | NDCG@10 | +0.0214 | [-0.0090, +0.0533] | 0.183 | 21 / 74 / 12 |
| RRF + HGB | all (300) | NDCG@10 | +0.0444 | [+0.0263, +0.0635] | 4.3e-06 | 61 / 211 / 28 |
| RRF + HGB | all (300) | MRR@10 | +0.0425 | [+0.0214, +0.0643] | 0.000104 | 53 / 222 / 25 |
| RRF + HGB | seen (193) | NDCG@10 | +0.0446 | [+0.0238, +0.0666] | 4.31e-05 | 41 / 137 / 15 |
| RRF + HGB | unseen (107) | NDCG@10 | +0.0441 | [+0.0110, +0.0817] | 0.0298 | 20 / 74 / 13 |

## Seen vs. unseen relevant documents (test)

*Seen*: every relevant document for the test query is also relevant to some training query.

### Seen (193 queries)

| Method | NDCG@10 | P@5 | R@100 | MRR@10 |
|---|---:|---:|---:|---:|
| BM25 | 0.6634 | 0.1534 | 0.8964 | 0.6248 |
| RRF | 0.6717 | 0.1585 | **0.9585** | 0.6288 |
| RRF + LR | 0.7080 | **0.1720** | **0.9585** | 0.6674 |
| RRF + HGB | **0.7163** | 0.1710 | **0.9585** | **0.6757** |

### Unseen (107 queries)

| Method | NDCG@10 | P@5 | R@100 | MRR@10 |
|---|---:|---:|---:|---:|
| BM25 | 0.6822 | 0.1664 | 0.8670 | 0.6636 |
| RRF | 0.7048 | 0.1720 | **0.9393** | 0.6822 |
| RRF + LR | 0.7262 | **0.1776** | **0.9393** | 0.7009 |
| RRF + HGB | **0.7489** | 0.1720 | **0.9393** | **0.7168** |

## Model selection (grouped CV on train only)

| Model | Selected parameters | CV NDCG@10 | RRF on same folds |
|---|---|---:|---:|
| RRF + LR | C=10.0 | 0.7216 ± 0.0486 | 0.6883 |
| RRF + HGB | learning_rate=0.1, max_depth=3, max_iter=300 | 0.7152 ± 0.0469 | 0.6883 |

## Top features (permutation importance on training rows)

- RRF + LR: `bm25_max_norm` (0.125), `bm25_zscore` (0.107), `dense_max_norm` (0.072), `dense_zscore` (0.054), `bm25_log_rank` (0.014)
- RRF + HGB: `bm25_max_norm` (0.121), `dense_max_norm` (0.091), `bm25_zscore` (0.037), `dense_zscore` (0.026), `rrf_log_rank` (0.017)

## Notes

- Candidate recall@100 (relevant documents found / all relevant, pooled over queries; R@100 in the tables is averaged per query): train 0.9434, test 0.9558. Train queries with no relevant candidate: 41 of 809 (they add no positive rows).
- Training rows: 17047 (867 positive), up to 20 presumed negatives per query, class_weight=balanced.
- Feature set: `query_relative` (11 features, schema v1).
- CV: 5-fold CV over training queries, grouped so queries sharing a relevant document stay together (seed 42); fit on sampled rows; rerank full candidate lists of held-out queries.
- Runtime: 82.1 s.
