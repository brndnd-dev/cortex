# Phase 2 baseline results — SciFact

Snapshot of run `20261130-000816_phase2_baselines` (full outputs are kept locally under `experiments/results/`, which is not committed). Bold marks the best value in each column.

## test split (300 queries)

| Method | NDCG@10 | P@5 | R@100 | MRR@10 | ms/query |
|---|---:|---:|---:|---:|---:|
| BM25 | 0.6701 | 0.1580 | 0.8859 | 0.6386 | 0.08 |
| TF-IDF | 0.5800 | 0.1413 | 0.8882 | 0.5426 | 0.09 |
| Dense | 0.6451 | **0.1640** | 0.9250 | 0.6047 | 0.48 |
| RRF | **0.6835** | 0.1633 | **0.9517** | **0.6478** | 1.74 |

## train split (809 queries)

| Method | NDCG@10 | P@5 | R@100 | MRR@10 | ms/query |
|---|---:|---:|---:|---:|---:|
| BM25 | 0.6642 | 0.1595 | 0.9112 | 0.6318 | 0.06 |
| TF-IDF | 0.5979 | 0.1459 | 0.9027 | 0.5564 | 0.06 |
| Dense | 0.6602 | 0.1637 | 0.9324 | 0.6261 | 0.35 |
| RRF | **0.6884** | **0.1666** | **0.9442** | **0.6516** | 1.53 |

## Notes

- Dense model: `sentence-transformers/all-MiniLM-L6-v2` (revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`), dim 384.
- RRF k = 60.0, fused over full-corpus rankings of BM25, TF-IDF, dense.
- Latency is batched scoring time divided by the number of queries (full corpus scored per query),
  measured after a warm-up query; model loading is included in setup seconds.
- Setup seconds (index build or cache load, plus warm-up): {'bm25': 0.959, 'tfidf': 0.898, 'dense': 12.332}.
