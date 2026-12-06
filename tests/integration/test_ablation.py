"""End-to-end feature ablation on the generated dataset (fake encoder)."""

from __future__ import annotations

from pathlib import Path

from test_rerank_experiment import METRICS, generated_dataset

from cortex.data.beir_scifact import prepare_scifact
from cortex.evaluation.ablation import DEFAULT_FEATURE_SETS, run_ablation


def test_run_ablation_end_to_end(tmp_path: Path, scifact_config, make_scifact_zip, fake_encoder) -> None:
    corpus, queries, train, test = generated_dataset()
    prepare_scifact(scifact_config, archive=make_scifact_zip(corpus, queries, train, test))
    config = scifact_config | {
        "paths": scifact_config["paths"] | {"results_dir": str(tmp_path / "results")},
        "preprocessing": {"document_fields": ["title", "text"]},
        "embedding": {"model": "fake/encoder"},
        "retrieval": {"top_k": 30, "rrf_k": 60},
        "ranking": {
            "negative_samples_per_query": 10,
            "cv_folds": 3,
            "logistic_regression": {"C": [1.0]},
            "hist_gradient_boosting": {"learning_rate": [0.1], "max_depth": [3], "max_iter": [30]},
        },
        "evaluation": {"metrics": METRICS},
        "experiment": {"random_seed": 7},
    }
    results = run_ablation(
        config,
        encoder=fake_encoder,
        models=["logistic_regression", "hist_gradient_boosting"],
        seeds=[7, 8],
        run_id="abl",
    )
    variants = results["variants"]
    assert len(variants) == 2 * 2 * len(DEFAULT_FEATURE_SETS)
    by_key = {(v["seed"], v["feature_set"], v["model"]): v for v in variants}
    assert by_key[(7, "query_relative", "logistic_regression")]["n_features"] == 11
    assert "doc_log_length" not in by_key[(8, "no_doc_length", "hist_gradient_boosting")]["features"]
    assert by_key[(7, "full", "logistic_regression")]["vs_full"] == {}
    assert "all" in by_key[(8, "no_doc_length", "logistic_regression")]["vs_full"]
    agg = {(a["feature_set"], a["model"]): a for a in results["aggregate"]}
    assert agg[("full", "hist_gradient_boosting")]["n_seeds"] == 2
    assert results["config"]["cv_grouping"] == "document"
    assert results["length_uniqueness"]["documents"] > 0
    out = tmp_path / "results" / "abl"
    for name in ("metrics.json", "per_query_results.csv", "summary.md"):
        assert (out / name).is_file()
    summary = (out / "summary.md").read_text(encoding="utf-8")
    assert "Across 2 seeds" in summary and "How identifying is document length?" in summary


def test_ablation_puts_full_first(tmp_path: Path, scifact_config, make_scifact_zip, fake_encoder) -> None:
    corpus, queries, train, test = generated_dataset()
    prepare_scifact(scifact_config, archive=make_scifact_zip(corpus, queries, train, test))
    config = scifact_config | {
        "preprocessing": {"document_fields": ["title", "text"]},
        "embedding": {"model": "fake/encoder"},
        "retrieval": {"top_k": 20, "rrf_k": 60},
        "ranking": {"cv_folds": 3, "logistic_regression": {"C": [1.0]}},
        "evaluation": {"metrics": METRICS},
    }
    sets = {"query_relative": DEFAULT_FEATURE_SETS["query_relative"], "full": DEFAULT_FEATURE_SETS["full"]}
    results = run_ablation(
        config, encoder=fake_encoder, models=["logistic_regression"], feature_sets=sets, save=False
    )
    assert [v["feature_set"] for v in results["variants"]] == ["full", "query_relative"]
    assert results["variants"][1]["vs_full"]
