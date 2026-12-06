"""Query-document ranking features for RRF candidates.

For each query, the top-``depth`` RRF candidates are taken from full-corpus
rankings, and each candidate gets a feature vector built from every
retriever's score and rank. Features never use document IDs or labels, and
per-query normalization uses only that query's own candidate list.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace

import numpy as np

RETRIEVERS = ("bm25", "tfidf", "dense")

# Bump when feature definitions or their order change; saved models record it and
# refuse to load against a different version.
FEATURE_SCHEMA_VERSION = 1

FEATURE_NAMES: list[str] = (
    [f"{m}_score" for m in RETRIEVERS]
    + [f"{m}_log_rank" for m in RETRIEVERS]
    + [f"{m}_max_norm" for m in RETRIEVERS]
    + [f"{m}_zscore" for m in RETRIEVERS]
    + ["rrf_score", "rrf_log_rank", "term_overlap", "query_length", "doc_log_length"]
)

QUERY_RELATIVE_FEATURES: list[str] = (
    [f"{m}_log_rank" for m in RETRIEVERS]
    + [f"{m}_max_norm" for m in RETRIEVERS]
    + [f"{m}_zscore" for m in RETRIEVERS]
    + ["rrf_log_rank", "term_overlap"]
)

# Named feature subsets. "query_relative" is the default since the Phase 3 ablation showed the
# full set lets gradient boosting partly memorize documents (DEV_LOG, 2026-12-06).
FEATURE_SETS: dict[str, list[str]] = {
    "full": list(FEATURE_NAMES),
    "no_doc_length": [f for f in FEATURE_NAMES if f != "doc_log_length"],
    "query_relative": QUERY_RELATIVE_FEATURES,
}
DEFAULT_FEATURE_SET = "query_relative"


def resolve_feature_set(name_or_features: str | Sequence[str] | None) -> tuple[str, list[str]]:
    """Return ``(label, features)`` for a named set, an explicit list, or ``None`` (the default set)."""
    if name_or_features is None:
        return DEFAULT_FEATURE_SET, list(FEATURE_SETS[DEFAULT_FEATURE_SET])
    if isinstance(name_or_features, str):
        if name_or_features not in FEATURE_SETS:
            raise ValueError(
                f"Unknown feature set {name_or_features!r}; expected one of {sorted(FEATURE_SETS)}"
            )
        return name_or_features, list(FEATURE_SETS[name_or_features])
    features = list(name_or_features)
    unknown = [f for f in features if f not in FEATURE_NAMES]
    if unknown or not features:
        raise ValueError(f"Unknown or empty features: {unknown or features}")
    return "custom", features


@dataclass
class CandidateSet:
    """Candidate rows for one split. Rows for a query are contiguous, in RRF order."""

    split: str
    query_ids: list[str]
    offsets: np.ndarray  # shape (n_queries + 1,); rows of query i are offsets[i]:offsets[i+1]
    row_query: np.ndarray  # query index per row
    row_doc: np.ndarray  # document ID per row (object array)
    rrf_rank: np.ndarray  # full-corpus RRF rank per row (tie-breaker when reranking)
    X: np.ndarray
    y: np.ndarray
    feature_names: list[str]
    relevant_per_query: np.ndarray  # number of relevant documents in qrels per query

    @property
    def n_rows(self) -> int:
        return int(self.X.shape[0])

    def rows(self, query_index: int) -> slice:
        return slice(int(self.offsets[query_index]), int(self.offsets[query_index + 1]))

    def rows_for(self, query_indices: Sequence[int] | np.ndarray) -> np.ndarray:
        """Row indices for the given query indices (concatenated, in query order)."""
        if len(query_indices) == 0:
            return np.empty(0, dtype=np.int64)
        return np.concatenate([np.arange(self.offsets[i], self.offsets[i + 1]) for i in query_indices])

    def select(self, features: Sequence[str]) -> CandidateSet:
        """A copy restricted to ``features`` (in the given order). Rows, labels and IDs are shared."""
        unknown = [f for f in features if f not in self.feature_names]
        if unknown or not features:
            raise ValueError(f"Unknown or empty feature selection: {unknown or features}")
        cols = [self.feature_names.index(f) for f in features]
        return replace(self, X=self.X[:, cols], feature_names=list(features))

    def coverage(self) -> dict[str, float | int]:
        """How many queries have at least one / all relevant documents in their candidates."""
        found = np.add.reduceat(self.y, self.offsets[:-1]) if self.n_rows else np.zeros(0)
        n = len(self.query_ids)
        return {
            "queries": n,
            "queries_with_positive_candidate": int((found > 0).sum()),
            "queries_without_positive_candidate": int((found == 0).sum()),
            "positive_rows": int(self.y.sum()),
            "candidate_rows": self.n_rows,
            "relevant_documents": int(self.relevant_per_query.sum()),
            "candidate_recall": round(float(found.sum() / max(self.relevant_per_query.sum(), 1)), 4),
        }


def _per_query_max_norm(s: np.ndarray) -> np.ndarray:
    m = s.max(axis=1, keepdims=True)
    return np.divide(s, m, out=np.zeros_like(s), where=m > 0)


def _per_query_zscore(s: np.ndarray) -> np.ndarray:
    mu = s.mean(axis=1, keepdims=True)
    sd = s.std(axis=1, keepdims=True)
    return np.divide(s - mu, sd, out=np.zeros_like(s), where=sd > 0)


def build_candidates(
    *,
    split: str,
    query_ids: Sequence[str],
    query_texts: Sequence[str],
    scores: Mapping[str, np.ndarray],
    ranks: Mapping[str, np.ndarray],
    rrf_scores: np.ndarray,
    rrf_ranks: np.ndarray,
    document_ids: Sequence[str],
    doc_tokens: Sequence[set[str]],
    doc_lengths: np.ndarray,
    tokenizer: Callable[[str], list[str]],
    qrels: Mapping[str, Mapping[str, int]],
    depth: int = 100,
) -> CandidateSet:
    """Build features and labels for the top-``depth`` RRF candidates of every query.

    ``scores``/``ranks`` hold full-corpus matrices of shape ``(n_queries, n_documents)``
    for each retriever in :data:`RETRIEVERS`, aligned to ``document_ids``.
    """
    n_q = len(query_ids)
    depth = min(depth, len(document_ids))
    cand = np.argsort(rrf_ranks, axis=1, kind="stable")[:, :depth]  # ranks are unique per row
    rows = np.arange(n_q)[:, None]

    blocks: list[np.ndarray] = []
    gathered = {m: scores[m][rows, cand] for m in RETRIEVERS}
    blocks += [gathered[m] for m in RETRIEVERS]
    blocks += [np.log1p(ranks[m][rows, cand].astype(np.float64)) for m in RETRIEVERS]
    blocks += [_per_query_max_norm(gathered[m]) for m in RETRIEVERS]
    blocks += [_per_query_zscore(gathered[m]) for m in RETRIEVERS]
    cand_rrf_rank = rrf_ranks[rows, cand]
    blocks += [rrf_scores[rows, cand], np.log1p(cand_rrf_rank.astype(np.float64))]

    overlap = np.zeros((n_q, depth))
    qlen = np.zeros((n_q, depth))
    for i, text in enumerate(query_texts):
        q_terms = set(tokenizer(text))
        qlen[i, :] = len(tokenizer(text))
        if q_terms:
            for j, d in enumerate(cand[i]):
                overlap[i, j] = len(q_terms & doc_tokens[d]) / len(q_terms)
    blocks += [overlap, qlen, np.log1p(doc_lengths[cand].astype(np.float64))]

    X = np.stack(blocks, axis=-1).reshape(n_q * depth, len(FEATURE_NAMES))
    doc_ids = np.asarray(document_ids, dtype=object)[cand].reshape(-1)
    row_query = np.repeat(np.arange(n_q), depth)
    y = np.fromiter(
        (
            1 if qrels.get(query_ids[int(q)], {}).get(d, 0) > 0 else 0
            for q, d in zip(row_query, doc_ids, strict=True)
        ),
        dtype=np.int8,
        count=n_q * depth,
    )
    relevant = np.array([sum(1 for r in qrels.get(q, {}).values() if r > 0) for q in query_ids])
    return CandidateSet(
        split=split,
        query_ids=list(query_ids),
        offsets=np.arange(0, n_q * depth + 1, depth),
        row_query=row_query,
        row_doc=doc_ids,
        rrf_rank=cand_rrf_rank.reshape(-1),
        X=X,
        y=y,
        feature_names=list(FEATURE_NAMES),
        relevant_per_query=relevant,
    )
