"""Paired significance tests on per-query metric values."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy import stats


def paired_comparison(
    treatment: Sequence[float], baseline: Sequence[float], *, n_bootstrap: int = 10_000, seed: int = 42
) -> dict[str, Any]:
    """Compare per-query scores of two systems on the same queries.

    Returns the mean difference (treatment - baseline), a 95% paired bootstrap
    confidence interval, a two-sided Wilcoxon signed-rank p-value, and
    win/tie/loss counts.
    """
    a = np.asarray(treatment, dtype=np.float64)
    b = np.asarray(baseline, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1 or len(a) == 0:
        raise ValueError("Inputs must be non-empty 1-D sequences of equal length")
    diff = a - b
    rng = np.random.default_rng(seed)
    boot = diff[rng.integers(0, len(diff), size=(n_bootstrap, len(diff)))].mean(axis=1)
    nonzero = diff[diff != 0]
    p_value = float(stats.wilcoxon(nonzero).pvalue) if len(nonzero) > 0 else 1.0
    return {
        "n_queries": int(len(diff)),
        "mean_treatment": float(a.mean()),
        "mean_baseline": float(b.mean()),
        "mean_difference": float(diff.mean()),
        "ci95_low": float(np.percentile(boot, 2.5)),
        "ci95_high": float(np.percentile(boot, 97.5)),
        "wilcoxon_p": p_value,
        "wins": int((diff > 0).sum()),
        "ties": int((diff == 0).sum()),
        "losses": int((diff < 0).sum()),
    }
