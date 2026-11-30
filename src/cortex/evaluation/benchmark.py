"""Phase 2 baseline benchmark: BM25, TF-IDF, dense, and RRF on SciFact.

Usage::

    python -m cortex.evaluation.benchmark [--config configs/scifact.toml] [--splits test train]
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import platform
import sys
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np

from cortex import __version__
from cortex.config.settings import load_config, resolve_path
from cortex.data.beir_scifact import MANIFEST_FILE, ScifactDataset, load_processed
from cortex.evaluation.metrics import evaluate_run, max_cutoff
from cortex.retrieval.base import BaseRetriever, sort_indices
from cortex.retrieval.bm25 import BM25Retriever
from cortex.retrieval.dense import DenseRetriever, Encoder
from cortex.retrieval.fusion import RRFRetriever
from cortex.retrieval.preprocessing import Tokenizer
from cortex.retrieval.tfidf import TfidfRetriever

logger = logging.getLogger(__name__)

METHOD_LABELS = {"bm25": "BM25", "tfidf": "TF-IDF", "dense": "Dense", "rrf": "RRF"}


def build_retrievers(
    config: dict[str, Any], *, encoder: Encoder | None = None, cache_dir: Path | None = None
) -> dict[str, BaseRetriever]:
    """Construct (unfitted) retrievers from configuration."""
    pre = config.get("preprocessing", {})
    fields = tuple(pre.get("document_fields", ["title", "text"]))
    tokenizer = Tokenizer.from_config(pre)
    ret = config.get("retrieval", {})
    bm25_cfg, tfidf_cfg = ret.get("bm25", {}), ret.get("tfidf", {})
    emb = config.get("embedding", {})
    bm25 = BM25Retriever(
        tokenizer,
        k1=bm25_cfg.get("k1", 1.5),
        b=bm25_cfg.get("b", 0.75),
        epsilon=bm25_cfg.get("epsilon", 0.25),
        fields=fields,
    )
    tfidf = TfidfRetriever(tokenizer, sublinear_tf=tfidf_cfg.get("sublinear_tf", False), fields=fields)
    dense = DenseRetriever(
        emb.get("model", "sentence-transformers/all-MiniLM-L6-v2"),
        encoder=encoder,
        batch_size=emb.get("batch_size", 32),
        normalize=emb.get("normalize", True),
        device=emb.get("device", "auto"),
        revision=emb.get("revision", ""),
        cache_dir=cache_dir,
        fields=fields,
        show_progress=True,
    )
    return {"bm25": bm25, "tfidf": tfidf, "dense": dense}


def _package_versions() -> dict[str, str]:
    versions = {"python": platform.python_version(), "cortex": __version__, "platform": platform.platform()}
    for pkg in ("numpy", "scipy", "scikit-learn", "torch", "sentence-transformers", "transformers"):
        try:
            versions[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            versions[pkg] = "not installed"
    return versions


def score_split(
    dataset: ScifactDataset,
    split: str,
    retrievers: dict[str, BaseRetriever],
    rrf: RRFRetriever,
) -> tuple[list[str], dict[str, np.ndarray], dict[str, float]]:
    """Full-corpus score matrices for every query in ``split`` (plus RRF) and per-query latency (ms)."""
    qids = list(dataset.queries[split])
    texts = [dataset.queries[split][q].text for q in qids]
    scores: dict[str, np.ndarray] = {}
    latency: dict[str, float] = {}
    for name, retriever in retrievers.items():
        start = time.perf_counter()
        scores[name] = retriever.score_many(texts)
        latency[name] = (time.perf_counter() - start) * 1000 / max(len(qids), 1)
    start = time.perf_counter()
    scores["rrf"] = rrf.fuse({n: scores[n] for n in retrievers})
    latency["rrf"] = sum(latency[n] for n in retrievers) + (time.perf_counter() - start) * 1000 / max(
        len(qids), 1
    )
    return qids, scores, latency


def top_k_run(
    qids: Sequence[str], scores: np.ndarray, retriever: BaseRetriever, depth: int
) -> dict[str, list[str]]:
    order = sort_indices(scores, retriever._tie_keys)[:, :depth]
    ids = retriever.document_ids
    return {qid: [ids[i] for i in row] for qid, row in zip(qids, order, strict=True)}


def run_baselines(
    config: dict[str, Any],
    *,
    splits: Sequence[str] = ("test",),
    encoder: Encoder | None = None,
    save: bool = True,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Fit all baseline retrievers, evaluate them, and optionally save results."""
    processed_dir = resolve_path(config, config["paths"]["processed_dir"])
    dataset = load_processed(processed_dir)
    documents = list(dataset.documents.values())
    default_metrics = ["ndcg@10", "precision@5", "recall@100", "mrr@10"]
    metrics = list(config.get("evaluation", {}).get("metrics", default_metrics))
    top_k = int(config.get("retrieval", {}).get("top_k", 100))
    depth = max(max_cutoff(metrics), top_k)

    retrievers = build_retrievers(config, encoder=encoder, cache_dir=processed_dir / "dense")
    build_seconds: dict[str, float] = {}
    for name, retriever in retrievers.items():
        start = time.perf_counter()
        retriever.fit(documents)
        # Warm-up query so one-time costs (e.g. loading the dense model after an embedding
        # cache hit) count toward setup time rather than per-query latency.
        retriever.score_many(["warm-up query"])
        build_seconds[name] = round(time.perf_counter() - start, 3)
        logger.info("Fitted %s in %.1fs", name, build_seconds[name])
    rrf = RRFRetriever(list(retrievers.values()), k=float(config.get("retrieval", {}).get("rrf_k", 60)))
    rrf.fit(documents)  # components already fitted on the same corpus; only aligns IDs

    results: dict[str, Any] = {"metrics": {}, "latency_ms_per_query": {}, "per_query": {}}
    for split in splits:
        qids, scores, latency = score_split(dataset, split, retrievers, rrf)
        results["latency_ms_per_query"][split] = {k: round(v, 3) for k, v in latency.items()}
        results["metrics"][split] = {}
        results["per_query"][split] = {}
        for method, matrix in scores.items():
            run = top_k_run(qids, matrix, rrf, depth)
            per_query, means = evaluate_run(run, dataset.qrels[split], metrics)
            results["metrics"][split][method] = {m: round(v, 4) for m, v in means.items()}
            results["per_query"][split][method] = per_query

    manifest = json.loads((processed_dir / MANIFEST_FILE).read_text(encoding="utf-8"))
    run_config = {
        "stage": "phase2_baselines",
        "dataset": {
            "name": manifest.get("dataset"),
            "archive_sha256": manifest.get("archive", {}).get("sha256"),
            "counts": manifest.get("counts"),
        },
        "splits": list(splits),
        "metrics": metrics,
        "retrieval_depth": depth,
        "retrievers": {n: r.describe() for n, r in retrievers.items()} | {"rrf": rrf.describe()},
        "preprocessing": Tokenizer.from_config(config.get("preprocessing", {})).describe()
        | {"document_fields": config.get("preprocessing", {}).get("document_fields", ["title", "text"])},
        "index_build_seconds": build_seconds,
        "random_seed": config.get("experiment", {}).get("random_seed"),
        "software": _package_versions(),
        "created_at": datetime.now(UTC).replace(microsecond=0).isoformat(),
    }
    results["config"] = run_config

    if save:
        results_root = resolve_path(config, config["paths"].get("results_dir", "experiments/results/scifact"))
        run_id = run_id or datetime.now().strftime("%Y%m%d-%H%M%S") + "_phase2_baselines"
        out = results_root / run_id
        save_results(results, out)
        results["output_dir"] = str(out)
    return results


def summary_markdown(results: dict[str, Any]) -> str:
    cfg = results["config"]
    metrics = cfg["metrics"]
    lines = ["# Phase 2 baseline results — SciFact", ""]
    for split, by_method in results["metrics"].items():
        n = cfg["dataset"]["counts"]["splits"][split]["queries"] if cfg["dataset"]["counts"] else "?"
        lines += [f"## {split} split ({n} queries)", ""]
        headers = [m.upper().replace("PRECISION", "P").replace("RECALL", "R") for m in metrics]
        lines.append("| Method | " + " | ".join(headers) + " | ms/query |")
        lines.append("|---|" + "---:|" * (len(metrics) + 1))
        best = {m: max(v[m] for v in by_method.values()) for m in metrics}
        for method, values in by_method.items():
            cells = [f"**{values[m]:.4f}**" if values[m] == best[m] else f"{values[m]:.4f}" for m in metrics]
            ms = results["latency_ms_per_query"][split][method]
            lines.append(f"| {METHOD_LABELS.get(method, method)} | " + " | ".join(cells) + f" | {ms:.2f} |")
        lines.append("")
    dense = cfg["retrievers"]["dense"]
    lines += [
        "## Notes",
        "",
        f"- Dense model: `{dense['model']}` (revision `{dense['model_revision']}`), "
        f"dim {dense['dimension']}.",
        f"- RRF k = {cfg['retrievers']['rrf']['k']}, fused over full-corpus rankings of BM25, TF-IDF, dense.",
        "- Latency is batched scoring time divided by the number of queries (full corpus scored per query),",
        "  measured after a warm-up query; model loading is included in setup seconds.",
        f"- Setup seconds (index build or cache load, plus warm-up): {cfg['index_build_seconds']}.",
        "",
    ]
    return "\n".join(lines)


def save_results(results: dict[str, Any], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    payload = {"metrics": results["metrics"], "latency_ms_per_query": results["latency_ms_per_query"]}
    (out / "metrics.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    (out / "config.json").write_text(
        json.dumps(results["config"], indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    metrics = results["config"]["metrics"]
    with (out / "per_query_results.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(["split", "method", "query_id", *metrics])
        for split, by_method in results["per_query"].items():
            for method, per_query in by_method.items():
                for qid, values in per_query.items():
                    writer.writerow([split, method, qid, *(f"{values[m]:.6f}" for m in metrics)])
    (out / "summary.md").write_text(summary_markdown(results), encoding="utf-8", newline="\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Phase 2 retrieval baselines on SciFact.")
    parser.add_argument("--config", default=None)
    parser.add_argument("--splits", nargs="+", default=["test"], help="Splits to evaluate (default: test)")
    parser.add_argument("--no-save", action="store_true", help="Print results without writing files")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    config = load_config(args.config)
    results = run_baselines(config, splits=args.splits, save=not args.no_save)
    print(summary_markdown(results))
    if "output_dir" in results:
        print(f"Saved to {results['output_dir']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
