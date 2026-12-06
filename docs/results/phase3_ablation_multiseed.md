# Phase 3 feature ablation — SciFact

Snapshot of run `20261206-062845_phase3_ablation`. Five seeds, document-grouped CV. Interpretation in `docs/DEV_LOG.md` (2026-12-06, multi-seed entry).

Does the reranker's gain on *seen* test queries come from memorizing documents? Each feature set
gets its own CV model selection on train and one test evaluation per seed. Post-hoc analysis on
the already-used test split.

Seeds: 1, 2, 3, 4, 5 · CV: 5-fold CV over training queries, grouped so queries sharing a relevant document stay together (seeded per run).

## Feature sets

| Set | Features | What it tests |
|---|---:|---|
| `full` | 17 | All 17 features (the original Phase 3 model). |
| `query_relative` | 11 | Only ranks, per-query normalized scores and term overlap: no raw scores, no lengths. Values depend on the query's other candidates, so they can hardly identify a document. |

RRF baseline NDCG@10: all 0.6835 (300 queries), seen 0.6717 (193), unseen 0.7048 (107).

## Across 5 seeds: gain over RRF (NDCG@10, mean ± std across seeds)

The last columns count seeds whose 95% bootstrap CI for the gain is entirely above zero.

| Model | Feature set | CV | Test all | Gain all | Gain seen | Gain unseen | CI>0 seen | CI>0 unseen |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| RRF + LR | `full` | 0.7230 ± 0.0006 | 0.7166 ± 0.0012 | +0.0331 ± 0.0012 | +0.0396 ± 0.0015 | +0.0215 ± 0.0016 | 5/5 | 0/5 |
| RRF + HGB | `full` | 0.7201 ± 0.0025 | 0.7255 ± 0.0016 | +0.0421 ± 0.0016 | +0.0467 ± 0.0033 | +0.0336 ± 0.0030 | 5/5 | 1/5 |
| RRF + LR | `query_relative` | 0.7216 ± 0.0008 | 0.7163 ± 0.0011 | +0.0328 ± 0.0011 | +0.0366 ± 0.0010 | +0.0259 ± 0.0018 | 5/5 | 1/5 |
| RRF + HGB | `query_relative` | 0.7145 ± 0.0018 | 0.7248 ± 0.0028 | +0.0413 ± 0.0028 | +0.0428 ± 0.0022 | +0.0386 ± 0.0042 | 5/5 | 4/5 |

Per-seed details are in `metrics.json`. The tables below show seed 1.

## Test NDCG@10 by subgroup (seed 1)

| Model | Feature set | CV NDCG@10 | Test all | Seen | Unseen |
|---|---|---:|---:|---:|---:|
| RRF + LR | `full` | 0.7223 | 0.7147 | 0.7084 | 0.726 |
| RRF + HGB | `full` | 0.7163 | 0.7248 | 0.7158 | 0.7411 |
| RRF + LR | `query_relative` | 0.7212 | 0.7146 | 0.7062 | 0.7297 |
| RRF + HGB | `query_relative` | 0.7137 | 0.7287 | 0.7179 | 0.748 |

## Gain over RRF (NDCG@10, mean difference [95% CI], Wilcoxon p; seed 1)

| Model | Feature set | All | Seen | Unseen |
|---|---|---|---|---|
| RRF + LR | `full` | +0.0312 [+0.0138, +0.0495], p=0.000567 | +0.0368 [+0.0146, +0.0594], p=0.000779 | +0.0212 [-0.0088, +0.0531], p=0.201 |
| RRF + HGB | `full` | +0.0413 [+0.0219, +0.0622], p=4.79e-05 | +0.0441 [+0.0217, +0.0677], p=9.99e-05 | +0.0363 [+0.0009, +0.0764], p=0.111 |
| RRF + LR | `query_relative` | +0.0311 [+0.0135, +0.0493], p=0.000607 | +0.0346 [+0.0132, +0.0560], p=0.00117 | +0.0249 [-0.0062, +0.0574], p=0.137 |
| RRF + HGB | `query_relative` | +0.0452 [+0.0269, +0.0648], p=4.22e-06 | +0.0463 [+0.0243, +0.0691], p=7.04e-05 | +0.0432 [+0.0120, +0.0802], p=0.0263 |

## Change versus the full feature set (NDCG@10; seed 1)

| Model | Feature set | All | Seen | Unseen |
|---|---|---|---|---|
| RRF + LR | `query_relative` | -0.0001 [-0.0056, +0.0056], p=0.779 | -0.0022 [-0.0082, +0.0037], p=0.251 | +0.0037 [-0.0077, +0.0156], p=0.375 |
| RRF + HGB | `query_relative` | +0.0038 [-0.0065, +0.0139], p=0.709 | +0.0022 [-0.0108, +0.0149], p=0.931 | +0.0069 [-0.0097, +0.0240], p=0.546 |

## How identifying is document length?

Among 5176 candidate documents, 65 (1.3%) have a token length no other candidate shares; 344 distinct lengths in total.

## Notes

- Up to 20 presumed negatives per query.
- Runtime: 788.0 s.
