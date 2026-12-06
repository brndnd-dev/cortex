"""Feature ablation for the Phase 3 rerankers, optionally repeated over several seeds.

Question: does the reranker's gain on test queries whose relevant documents were
seen in training come from memorizing documents? If document-identifying
features drive the gain, removing them should shrink the "seen" gain while the
"unseen" gain stays.

Candidates are built once; each (seed, feature set, model) then gets its own
hyperparameter selection (grouped CV on train) and a test evaluation. A seed
changes CV fold assignment, negative sampling, and model initialization.

This is post-hoc analysis on a test split that was already used for the H2
result, so it explains that result rather than making a new held-out claim.

Usage::

    python -m cortex.evaluation.ablation [--seeds 1 2 3 4 5] [--models hist_gradient_boosting]
                                         [--feature-sets full query_relative]
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
import time
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from cortex.config.settings import load_config, resolve_path
from cortex.core.provenance import package_versions
from cortex.evaluation.metrics import evaluate_run
from cortex.evaluation.rerank_experiment import (
    DEFAULT_METRICS,
    PreparedCandidates,
    _seen_unseen,
    cv_description,
    prepare_candidates,
)
from cortex.evaluation.significance import paired_comparison
from cortex.ml.features import FEATURE_SETS
from cortex.ml.training import (
    MODEL_LABELS,
    cross_validate,
    fit_final,
    model_scores,
    param_grid,
    rerank_run,
    select_best,
)
from cortex.retrieval.dense import Encoder

logger = logging.getLogger(__name__)

DEFAULT_FEATURE_SETS = FEATURE_SETS

FEATURE_SET_NOTES = {
    "full": "All 17 features (the original Phase 3 model).",
    "no_doc_length": "Drops doc_log_length, the one feature that describes the document alone.",
    "query_relative": "Only ranks, per-query normalized scores and term overlap: no raw scores, "
    "no lengths. Values depend on the query's other candidates, so they can hardly identify a document.",
}
GROUPS = ("all", "seen", "unseen")


def length_uniqueness(prep: PreparedCandidates) -> dict[str, float | int]:
    """How identifying is document length? Share of candidate documents with a unique length value."""
    col = prep.train.feature_names.index("doc_log_length")
    lengths: dict[str, float] = {}
    for cands in (prep.train, prep.test):
        for doc, value in zip(cands.row_doc, cands.X[:, col], strict=True):
            lengths[str(doc)] = float(value)
    values, counts = np.unique(np.round(list(lengths.values()), 9), return_counts=True)
    unique_docs = int(counts[counts == 1].sum())
    return {
        "documents": len(lengths),
        "distinct_lengths": int(len(values)),
        "documents_with_unique_length": unique_docs,
        "share_unique": round(unique_docs / max(len(lengths), 1), 4),
        "median_documents_per_length": float(np.median(counts)),
    }


def _mean(per_query: Mapping[str, Mapping[str, float]], qids: Sequence[str], metric: str) -> float | None:
    return round(float(np.mean([per_query[q][metric] for q in qids])), 4) if qids else None


def aggregate(variants: Sequence[Mapping[str, Any]], metric: str) -> list[dict[str, Any]]:
    """Mean and standard deviation across seeds for each (feature set, model)."""
    keys: list[tuple[str, str]] = []
    for v in variants:
        key = (v["feature_set"], v["model"])
        if key not in keys:
            keys.append(key)
    out = []
    for fs, model in keys:
        runs = [v for v in variants if v["feature_set"] == fs and v["model"] == model]
        rec: dict[str, Any] = {"feature_set": fs, "model": model, "n_seeds": len(runs)}
        for group in GROUPS:
            scores = [r["groups"][group][metric] for r in runs if group in r["groups"]]
            gains = [r["vs_rrf"][group]["mean_difference"] for r in runs if group in r["vs_rrf"]]
            sig = [r["vs_rrf"][group]["ci95_low"] > 0 for r in runs if group in r["vs_rrf"]]
            rec[group] = {
                "score_mean": round(float(np.mean(scores)), 4) if scores else None,
                "score_std": round(float(np.std(scores)), 4) if scores else None,
                "gain_mean": round(float(np.mean(gains)), 4) if gains else None,
                "gain_std": round(float(np.std(gains)), 4) if gains else None,
                "seeds_ci_above_zero": int(sum(sig)),
            }
        cv = [r["cv_mean"] for r in runs]
        rec["cv_mean"], rec["cv_std"] = round(float(np.mean(cv)), 4), round(float(np.std(cv)), 4)
        out.append(rec)
    return out


def run_ablation(
    config: dict[str, Any],
    *,
    encoder: Encoder | None = None,
    feature_sets: Mapping[str, Sequence[str]] | None = None,
    models: Sequence[str] | None = None,
    seeds: Sequence[int] | None = None,
    save: bool = True,
    run_id: str | None = None,
) -> dict[str, Any]:
    started = time.perf_counter()
    ranking_cfg = config.get("ranking", {})
    model_names = list(models or ranking_cfg.get("models", ["logistic_regression", "hist_gradient_boosting"]))
    n_neg = int(ranking_cfg.get("negative_samples_per_query", 20))
    n_splits = int(ranking_cfg.get("cv_folds", 5))
    metric = str(ranking_cfg.get("selection_metric", "ndcg@10"))
    grouping = str(ranking_cfg.get("cv_grouping", "document"))
    metrics = list(config.get("evaluation", {}).get("metrics", DEFAULT_METRICS))
    seed_list = list(seeds or [int(config.get("experiment", {}).get("random_seed", 42))])
    chosen = feature_sets or config.get("ablation", {}).get("feature_sets") or DEFAULT_FEATURE_SETS
    # "full" goes first so the other sets can be compared against it.
    sets = {k: list(v) for k, v in sorted(chosen.items(), key=lambda kv: kv[0] != "full")}

    prep = prepare_candidates(config, encoder=encoder)
    train_qrels = prep.dataset.qrels[prep.split_train]
    test_qrels = prep.dataset.qrels[prep.split_test]
    groups = {"all": list(test_qrels), **_seen_unseen(test_qrels, train_qrels)}
    rrf_pq, _ = evaluate_run(prep.baseline_runs["rrf"], test_qrels, metrics)

    variants: list[dict[str, Any]] = []
    per_query_rows: list[list[Any]] = []
    for seed in seed_list:
        full_pq: dict[str, dict[str, dict[str, float]]] = {}
        for set_name, features in sets.items():
            train_c, test_c = prep.train.select(features), prep.test.select(features)
            for name in model_names:
                records = cross_validate(
                    train_c, train_qrels, name, param_grid(name, ranking_cfg),
                    n_splits=n_splits, negatives_per_query=n_neg, seed=seed, metric=metric,
                    grouping=grouping,
                )
                best = select_best(records)
                model = fit_final(train_c, name, best["params"], negatives_per_query=n_neg, seed=seed)
                run = rerank_run(test_c, model_scores(model, test_c.X))
                pq, means = evaluate_run(run, test_qrels, metrics)
                if set_name == "full":
                    full_pq[name] = pq
                variant: dict[str, Any] = {
                    "seed": seed,
                    "feature_set": set_name,
                    "model": name,
                    "n_features": len(features),
                    "features": features,
                    "params": best["params"],
                    "cv_mean": round(best["mean"], 4),
                    "cv_std": round(best["std"], 4),
                    "test": {m: round(v, 4) for m, v in means.items()},
                    "groups": {},
                    "vs_rrf": {},
                    "vs_full": {},
                }
                for group, qids in groups.items():
                    variant["groups"][group] = {"n_queries": len(qids), metric: _mean(pq, qids, metric)}
                    if not qids:
                        continue
                    ours = [pq[q][metric] for q in qids]
                    variant["vs_rrf"][group] = paired_comparison(
                        ours, [rrf_pq[q][metric] for q in qids], seed=seed
                    )
                    if set_name != "full" and name in full_pq:
                        variant["vs_full"][group] = paired_comparison(
                            ours, [full_pq[name][q][metric] for q in qids], seed=seed
                        )
                variants.append(variant)
                for qid, values in pq.items():
                    per_query_rows.append([seed, set_name, name, qid, *(f"{values[m]:.6f}" for m in metrics)])
                logger.info("seed %s / %s / %s: test %s=%.4f", seed, set_name, name, metric, means[metric])

    results: dict[str, Any] = {
        "config": {
            "stage": "phase3_feature_ablation",
            "feature_sets": sets,
            "feature_set_notes": {k: FEATURE_SET_NOTES.get(k, "") for k in sets},
            "models": model_names,
            "seeds": seed_list,
            "selection_metric": metric,
            "cv": cv_description(grouping, n_splits, 0).replace("seed 0", "seeded per run"),
            "cv_grouping": grouping,
            "negatives_per_query": n_neg,
            "dataset_archive_sha256": prep.archive_sha256,
            "software": package_versions(),
            "created_at": datetime.now(UTC).replace(microsecond=0).isoformat(),
            "note": "Post-hoc analysis on an already-used test split; explains the H2 result.",
        },
        "rrf": {g: _mean(rrf_pq, q, metric) for g, q in groups.items()},
        "group_sizes": {g: len(q) for g, q in groups.items()},
        "length_uniqueness": length_uniqueness(prep),
        "variants": variants,
        "aggregate": aggregate(variants, metric),
        "metrics": metrics,
        "per_query_rows": per_query_rows,
    }
    results["config"]["runtime_seconds"] = round(time.perf_counter() - started, 1)

    if save:
        run_id = run_id or datetime.now().strftime("%Y%m%d-%H%M%S") + "_phase3_ablation"
        out = resolve_path(config, config["paths"].get("results_dir", "experiments/results/scifact")) / run_id
        save_results(results, out)
        results["output_dir"] = str(out)
    return results


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #


def _label(model: str) -> str:
    return MODEL_LABELS.get(model, model)


def _delta(s: Mapping[str, Any] | None) -> str:
    if not s:
        return "—"
    ci = f"[{s['ci95_low']:+.4f}, {s['ci95_high']:+.4f}]"
    return f"{s['mean_difference']:+.4f} {ci}, p={s['wilcoxon_p']:.3g}"


def _pm(mean: float | None, std: float | None, signed: bool = False) -> str:
    if mean is None:
        return "—"
    return f"{mean:+.4f} ± {std:.4f}" if signed else f"{mean:.4f} ± {std:.4f}"


def summary_markdown(results: dict[str, Any]) -> str:
    cfg = results["config"]
    metric = cfg["selection_metric"]
    m = metric.upper()
    lu, rrf, sizes = results["length_uniqueness"], results["rrf"], results["group_sizes"]
    seeds = cfg["seeds"]
    lines = [
        "# Phase 3 feature ablation — SciFact",
        "",
        "Does the reranker's gain on *seen* test queries come from memorizing documents? Each feature set",
        "gets its own CV model selection on train and one test evaluation per seed. Post-hoc analysis on",
        "the already-used test split.",
        "",
        f"Seeds: {', '.join(str(s) for s in seeds)} · CV: {cfg['cv']}.",
        "",
        "## Feature sets",
        "",
        "| Set | Features | What it tests |",
        "|---|---:|---|",
    ]
    for name, feats in cfg["feature_sets"].items():
        lines.append(f"| `{name}` | {len(feats)} | {cfg['feature_set_notes'].get(name, '')} |")
    lines += [
        "",
        f"RRF baseline {m}: all {rrf['all']} ({sizes['all']} queries), seen {rrf.get('seen')} "
        f"({sizes.get('seen')}), unseen {rrf.get('unseen')} ({sizes.get('unseen')}).",
        "",
    ]
    if len(seeds) > 1:
        lines += [
            f"## Across {len(seeds)} seeds: gain over RRF ({m}, mean ± std across seeds)",
            "",
            "The last columns count seeds whose 95% bootstrap CI for the gain is entirely above zero.",
            "",
            "| Model | Feature set | CV | Test all | Gain all | Gain seen | Gain unseen "
            "| CI>0 seen | CI>0 unseen |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for a in results["aggregate"]:
            lines.append(
                f"| {_label(a['model'])} | `{a['feature_set']}` | {_pm(a['cv_mean'], a['cv_std'])} | "
                f"{_pm(a['all']['score_mean'], a['all']['score_std'])} | "
                f"{_pm(a['all']['gain_mean'], a['all']['gain_std'], True)} | "
                f"{_pm(a['seen']['gain_mean'], a['seen']['gain_std'], True)} | "
                f"{_pm(a['unseen']['gain_mean'], a['unseen']['gain_std'], True)} | "
                f"{a['seen']['seeds_ci_above_zero']}/{a['n_seeds']} | "
                f"{a['unseen']['seeds_ci_above_zero']}/{a['n_seeds']} |"
            )
        lines += ["", f"Per-seed details are in `metrics.json`. The tables below show seed {seeds[0]}.", ""]

    first = [v for v in results["variants"] if v["seed"] == seeds[0]]
    lines += [
        f"## Test {m} by subgroup (seed {seeds[0]})",
        "",
        f"| Model | Feature set | CV {m} | Test all | Seen | Unseen |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for v in first:
        g = v["groups"]
        lines.append(
            f"| {_label(v['model'])} | `{v['feature_set']}` | {v['cv_mean']:.4f} | "
            f"{g['all'][metric]:.4f} | {g.get('seen', {}).get(metric)} | "
            f"{g.get('unseen', {}).get(metric)} |"
        )
    lines += [
        "",
        f"## Gain over RRF ({m}, mean difference [95% CI], Wilcoxon p; seed {seeds[0]})",
        "",
        "| Model | Feature set | All | Seen | Unseen |",
        "|---|---|---|---|---|",
    ]
    for v in first:
        r = v["vs_rrf"]
        lines.append(
            f"| {_label(v['model'])} | `{v['feature_set']}` | "
            f"{_delta(r.get('all'))} | {_delta(r.get('seen'))} | {_delta(r.get('unseen'))} |"
        )
    if any(v["vs_full"] for v in first):
        lines += [
            "",
            f"## Change versus the full feature set ({m}; seed {seeds[0]})",
            "",
            "| Model | Feature set | All | Seen | Unseen |",
            "|---|---|---|---|---|",
        ]
        for v in first:
            if v["vs_full"]:
                f = v["vs_full"]
                lines.append(
                    f"| {_label(v['model'])} | `{v['feature_set']}` | "
                    f"{_delta(f.get('all'))} | {_delta(f.get('seen'))} | {_delta(f.get('unseen'))} |"
                )
    lines += [
        "",
        "## How identifying is document length?",
        "",
        f"Among {lu['documents']} candidate documents, {lu['documents_with_unique_length']} "
        f"({lu['share_unique']:.1%}) have a token length no other candidate shares; {lu['distinct_lengths']} "
        f"distinct lengths in total.",
        "",
        "## Notes",
        "",
        f"- Up to {cfg['negatives_per_query']} presumed negatives per query.",
        f"- Runtime: {cfg['runtime_seconds']} s.",
        "",
    ]
    return "\n".join(lines)


def save_results(results: dict[str, Any], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    payload = {k: v for k, v in results.items() if k != "per_query_rows"}
    (out / "metrics.json").write_text(
        json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8", newline="\n"
    )
    with (out / "per_query_results.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(["seed", "feature_set", "model", "query_id", *results["metrics"]])
        writer.writerows(results["per_query_rows"])
    (out / "summary.md").write_text(summary_markdown(results), encoding="utf-8", newline="\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Feature ablation for the Phase 3 rerankers.")
    parser.add_argument("--config", default=None)
    parser.add_argument("--models", nargs="+", default=None, help="Subset of models (default: config)")
    parser.add_argument("--seeds", nargs="+", type=int, default=None, help="Seeds (default: config seed)")
    parser.add_argument(
        "--feature-sets", nargs="+", default=None, choices=sorted(FEATURE_SETS), help="Subset of feature sets"
    )
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    sets = {k: FEATURE_SETS[k] for k in args.feature_sets} if args.feature_sets else None
    results = run_ablation(
        load_config(args.config),
        models=args.models,
        seeds=args.seeds,
        feature_sets=sets,
        save=not args.no_save,
    )
    print(summary_markdown(results))
    if "output_dir" in results:
        print(f"Saved to {results['output_dir']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
