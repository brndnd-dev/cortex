# Phase 2 baseline results — SciFact

Snapshot of run `20261129-231629_phase2_baselines` (full outputs are kept locally under `experiments/results/`, which is not committed). Bold marks the best value in each column.

## test split (300 queries)

| Method | NDCG@10 | P@5 | R@100 | MRR@10 | ms/query |
|---|---:|---:|---:|---:|---:|
| BM25 | 0.6701 | 0.1580 | 0.8859 | 0.6386 | 0.10 |
| TF-IDF | 0.5800 | 0.1413 | 0.8882 | 0.5426 | 0.10 |
| Dense | 0.6451 | **0.1640** | 0.9250 | 0.6047 | 0.42 |
| RRF | **0.6835** | 0.1633 | **0.9517** | **0.6478** | 1.76 |

## train split (809 queries)

| Method | NDCG@10 | P@5 | R@100 | MRR@10 | ms/query |
|---|---:|---:|---:|---:|---:|
| BM25 | 0.6642 | 0.1595 | 0.9112 | 0.6318 | 0.07 |
| TF-IDF | 0.5979 | 0.1459 | 0.9027 | 0.5564 | 0.07 |
| Dense | 0.6602 | 0.1637 | 0.9324 | 0.6261 | 0.40 |
| RRF | **0.6884** | **0.1666** | **0.9442** | **0.6516** | 1.66 |

## Notes

- Dense model: `sentence-transformers/all-MiniLM-L6-v2` (revision `unknown`), dim 384.
- RRF k = 60.0, fused over full-corpus rankings of BM25, TF-IDF, dense.
- Latency is batched scoring time divided by the number of queries (full corpus scored per query).
- Index build seconds: {'bm25': 0.956, 'tfidf': 0.9, 'dense': 43.083}.
