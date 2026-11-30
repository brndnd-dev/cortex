"""Information retrieval metrics, implemented directly (no pytrec_eval).

All functions take a ranked list of document IDs (best first) and a mapping of
judged document IDs to integer relevance. Documents with relevance <= 0 or
without a judgment count as non-relevant. NDCG uses linear gain
(``rel / log2(rank + 1)``), matching trec_eval's ``ndcg_cut``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence

Qrels = Mapping[str, int]
MetricFn = Callable[[Sequence[str], Qrels, int], float]


def _relevant(qrels: Qrels) -> set[str]:
    return {d for d, r in qrels.items() if r > 0}


def ndcg_at_k(ranked: Sequence[str], qrels: Qrels, k: int) -> float:
    dcg = sum(max(qrels.get(d, 0), 0) / math.log2(i + 2) for i, d in enumerate(ranked[:k]))
    ideal = sorted((r for r in qrels.values() if r > 0), reverse=True)[:k]
    idcg = sum(r / math.log2(i + 2) for i, r in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0


def precision_at_k(ranked: Sequence[str], qrels: Qrels, k: int) -> float:
    relevant = _relevant(qrels)
    return sum(1 for d in ranked[:k] if d in relevant) / k


def recall_at_k(ranked: Sequence[str], qrels: Qrels, k: int) -> float:
    relevant = _relevant(qrels)
    if not relevant:
        return 0.0
    return sum(1 for d in ranked[:k] if d in relevant) / len(relevant)


def mrr_at_k(ranked: Sequence[str], qrels: Qrels, k: int) -> float:
    relevant = _relevant(qrels)
    for i, d in enumerate(ranked[:k], start=1):
        if d in relevant:
            return 1.0 / i
    return 0.0


METRICS: dict[str, MetricFn] = {
    "ndcg": ndcg_at_k,
    "precision": precision_at_k,
    "recall": recall_at_k,
    "mrr": mrr_at_k,
}


def parse_metric(spec: str) -> tuple[str, int]:
    """Parse ``"ndcg@10"`` into ``("ndcg", 10)``."""
    name, sep, cutoff = spec.lower().partition("@")
    if not sep or name not in METRICS or not cutoff.isdigit() or int(cutoff) < 1:
        raise ValueError(f"Invalid metric spec {spec!r}; expected e.g. 'ndcg@10' ({sorted(METRICS)})")
    return name, int(cutoff)


def max_cutoff(specs: Sequence[str]) -> int:
    return max(parse_metric(s)[1] for s in specs)


def evaluate_run(
    run: Mapping[str, Sequence[str]],
    qrels: Mapping[str, Qrels],
    metrics: Sequence[str],
) -> tuple[dict[str, dict[str, float]], dict[str, float]]:
    """Evaluate a run over every query in ``qrels``.

    Queries missing from ``run`` score zero. Returns per-query metrics and
    their macro-averages.
    """
    parsed = [(spec, *parse_metric(spec)) for spec in metrics]
    per_query: dict[str, dict[str, float]] = {}
    for qid, judgments in qrels.items():
        ranked = run.get(qid, [])
        per_query[qid] = {spec: METRICS[name](ranked, judgments, k) for spec, name, k in parsed}
    n = len(per_query)
    means = {spec: (sum(m[spec] for m in per_query.values()) / n if n else 0.0) for spec in metrics}
    return per_query, means
