"""End-to-end Phase 3 experiment on a generated SciFact-format dataset (fake encoder)."""

from __future__ import annotations

import json
import random
from pathlib import Path

from cortex.data.beir_scifact import prepare_scifact
from cortex.evaluation.rerank_experiment import run_reranking
from cortex.ml.registry import load_model, load_reranker

METRICS = ["ndcg@10", "precision@5", "recall@100", "mrr@10"]


def generated_dataset(seed: int = 0):
    rng = random.Random(seed)
    vocab = [f"term{i}" for i in range(300)]
    corpus = [
        {"_id": str(i), "title": f"doc {i}", "text": " ".join(rng.choices(vocab, k=25)), "metadata": {}}
        for i in range(120)
    ]
    queries, train, test = [], [], []
    for q in range(60):
        rel = rng.sample(range(120), k=rng.choice([1, 1, 2]))
        words = [w for r in rel for w in rng.sample(corpus[r]["text"].split(), 4)] + rng.choices(vocab, k=3)
        queries.append({"_id": f"q{q}", "text": " ".join(words), "metadata": {}})
        (train if q < 45 else test).extend((f"q{q}", str(r), 1) for r in rel)
    return corpus, queries, train, test


def test_run_reranking_end_to_end(tmp_path: Path, scifact_config, make_scifact_zip, fake_encoder) -> None:
    corpus, queries, train, test = generated_dataset()
    prepare_scifact(scifact_config, archive=make_scifact_zip(corpus, queries, train, test))
    config = scifact_config | {
        "paths": scifact_config["paths"]
        | {"results_dir": str(tmp_path / "results"), "models_dir": str(tmp_path / "models")},
        "preprocessing": {"document_fields": ["title", "text"]},
        "embedding": {"model": "fake/encoder"},
        "retrieval": {"top_k": 30, "rrf_k": 60},
        "ranking": {
            "models": ["logistic_regression", "hist_gradient_boosting"],
            "negative_samples_per_query": 10,
            "cv_folds": 3,
            "selection_metric": "ndcg@10",
            "logistic_regression": {"C": [1.0]},
            "hist_gradient_boosting": {"learning_rate": [0.1], "max_depth": [3], "max_iter": [30]},
        },
        "evaluation": {"metrics": METRICS},
        "experiment": {"random_seed": 7},
    }
    results = run_reranking(config, encoder=fake_encoder, run_id="run_test")

    overall = results["test"]["overall"]
    assert set(overall) == {"bm25", "tfidf", "dense", "rrf", "logistic_regression", "hist_gradient_boosting"}
    for method in ("logistic_regression", "hist_gradient_boosting"):
        # Rerankers reorder the same candidates as RRF (depth 30 here).
        assert overall[method]["recall@100"] == overall["rrf"]["recall@100"]
        assert set(results["test"]["significance"][method]) == {"ndcg@10", "mrr@10"}
    sub = results["test"]["subgroups"]
    assert sub["seen"]["n_queries"] + sub["unseen"]["n_queries"] == 15
    for group in ("seen", "unseen"):
        if sub[group]["n_queries"]:
            assert set(sub[group]["significance"]) == {"logistic_regression", "hist_gradient_boosting"}
    assert results["coverage"]["train"]["queries"] == 45
    assert len(results["cv"]["logistic_regression"][0]["fold_scores"]) == 3

    out = tmp_path / "results" / "run_test"
    for name in ["metrics.json", "config.json", "cv_results.json", "feature_importance.json",
                 "per_query_results.csv", "summary.md"]:
        assert (out / name).is_file(), name
    assert "Paired comparison against RRF" in (out / "summary.md").read_text(encoding="utf-8")
    cfg = json.loads((out / "config.json").read_text(encoding="utf-8"))
    assert cfg["selected"]["logistic_regression"] == {"C": 1.0}
    model, meta = load_model(tmp_path / "models" / "run_test", "hist_gradient_boosting")
    assert meta["features"] == cfg["features"] and hasattr(model, "predict_proba")
    # Defaults: query-relative features, document-grouped CV, schema version recorded.
    assert cfg["feature_set"] == "query_relative" and len(cfg["features"]) == 11
    assert results["cv"]["logistic_regression"][0]["grouping"] == "document"
    assert load_reranker(tmp_path / "models" / "run_test", "logistic_regression")[1]["feature_set"] == (
        "query_relative"
    )
