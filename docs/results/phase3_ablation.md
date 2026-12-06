# Phase 3 feature ablation — SciFact

Snapshot of run `20261206-051502_phase3_ablation`. Interpretation in `docs/DEV_LOG.md` (2026-12-06).

Does the reranker's gain on *seen* test queries come from memorizing documents? Each feature set
gets its own CV model selection on train and one test evaluation. Post-hoc analysis on the
already-used test split.

## Feature sets

| Set | Features | What it tests |
|---|---:|---|
| `full` | 17 | All 17 features (the Phase 3 model). |
| `no_doc_length` | 16 | Drops doc_log_length, the one feature that describes the document alone. |
| `query_relative` | 11 | Only ranks, per-query normalized scores and term overlap: no raw scores, no lengths. Values depend on the query's other candidates, so they can hardly identify a document. |

## Test NDCG@10 by subgroup

RRF baseline: all 0.6835, seen 0.6717, unseen 0.7048.

| Model | Feature set | CV NDCG@10 | Test all | Seen | Unseen |
|---|---|---:|---:|---:|---:|
| RRF + LR | `full` | 0.7227 | 0.7163 | 0.7123 | 0.7235 |
| RRF + HGB | `full` | 0.7343 | 0.7314 | 0.7355 | 0.7241 |
| RRF + LR | `no_doc_length` | 0.7210 | 0.7143 | 0.7106 | 0.721 |
| RRF + HGB | `no_doc_length` | 0.7249 | 0.7207 | 0.723 | 0.7166 |
| RRF + LR | `query_relative` | 0.7221 | 0.7145 | 0.708 | 0.7262 |
| RRF + HGB | `query_relative` | 0.7214 | 0.7279 | 0.7163 | 0.7489 |

## Gain over RRF (NDCG@10, mean difference [95% CI], Wilcoxon p)

| Model | Feature set | All | Seen | Unseen |
|---|---|---|---|---|
| RRF + LR | `full` | +0.0328 [+0.0146, +0.0512], p=0.000468 | +0.0406 [+0.0188, +0.0632], p=0.000379 | +0.0187 [-0.0127, +0.0515], p=0.269 |
| RRF + HGB | `full` | +0.0479 [+0.0284, +0.0690], p=8.4e-06 | +0.0638 [+0.0408, +0.0895], p=4.85e-07 | +0.0193 [-0.0148, +0.0575], p=0.459 |
| RRF + LR | `no_doc_length` | +0.0308 [+0.0121, +0.0499], p=0.00186 | +0.0389 [+0.0158, +0.0627], p=0.00133 | +0.0162 [-0.0154, +0.0487], p=0.358 |
| RRF + HGB | `no_doc_length` | +0.0372 [+0.0162, +0.0595], p=0.00157 | +0.0513 [+0.0265, +0.0784], p=0.000123 | +0.0118 [-0.0253, +0.0530], p=0.85 |
| RRF + LR | `query_relative` | +0.0310 [+0.0135, +0.0491], p=0.000677 | +0.0363 [+0.0147, +0.0585], p=0.000953 | +0.0214 [-0.0090, +0.0532], p=0.183 |
| RRF + HGB | `query_relative` | +0.0444 [+0.0263, +0.0635], p=4.3e-06 | +0.0446 [+0.0238, +0.0666], p=4.31e-05 | +0.0441 [+0.0110, +0.0817], p=0.0298 |

## Change versus the full feature set (NDCG@10)

| Model | Feature set | All | Seen | Unseen |
|---|---|---|---|---|
| RRF + LR | `no_doc_length` | -0.0020 [-0.0082, +0.0041], p=0.443 | -0.0017 [-0.0097, +0.0065], p=0.637 | -0.0025 [-0.0125, +0.0064], p=0.688 |
| RRF + HGB | `no_doc_length` | -0.0107 [-0.0227, +0.0014], p=0.049 | -0.0124 [-0.0269, +0.0022], p=0.0217 | -0.0075 [-0.0290, +0.0133], p=0.571 |
| RRF + LR | `query_relative` | -0.0018 [-0.0059, +0.0022], p=0.219 | -0.0043 [-0.0094, -0.0005], p=0.0588 | +0.0027 [-0.0037, +0.0117], p=0.844 |
| RRF + HGB | `query_relative` | -0.0035 [-0.0168, +0.0099], p=0.506 | -0.0192 [-0.0354, -0.0029], p=0.00864 | +0.0248 [+0.0023, +0.0477], p=0.0396 |

## How identifying is document length?

Among 5176 candidate documents, 65 (1.3%) have a token length no other candidate shares; 344 distinct lengths in total.

## Notes

- 5-fold KFold over training query IDs (shuffled, seed 42); up to 20 presumed negatives per query.
- Runtime: 275.3 s.
