"""End-to-end Phase 2 benchmark on the synthetic dataset (fake encoder, no model download)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from cortex.data.beir_scifact import prepare_scifact
from cortex.evaluation.benchmark import run_baselines

METRICS = ["ndcg@10", "precision@5", "recall@100", "mrr@10"]


def test_run_baselines_end_to_end(tmp_path: Path, scifact_config, make_scifact_zip, fake_encoder) -> None:
    prepare_scifact(scifact_config, archive=make_scifact_zip())
    config = scifact_config | {
        "paths": scifact_config["paths"] | {"results_dir": str(tmp_path / "results")},
        "preprocessing": {"document_fields": ["title", "text"], "remove_stopwords": True},
        "embedding": {"model": "fake/encoder"},
        "retrieval": {"top_k": 100, "rrf_k": 60},
        "evaluation": {"metrics": METRICS},
    }
    results = run_baselines(config, splits=("test", "train"), encoder=fake_encoder, run_id="run_test")

    for split in ("test", "train"):
        assert set(results["metrics"][split]) == {"bm25", "tfidf", "dense", "rrf"}
        for values in results["metrics"][split].values():
            assert set(values) == set(METRICS)
            assert all(0.0 <= v <= 1.0 for v in values.values())
        # Tiny corpus: every relevant document is within the top 100.
        assert results["metrics"][split]["rrf"]["recall@100"] == 1.0

    out = tmp_path / "results" / "run_test"
    for name in ["metrics.json", "config.json", "per_query_results.csv", "summary.md"]:
        assert (out / name).is_file(), name
    cfg = json.loads((out / "config.json").read_text(encoding="utf-8"))
    assert cfg["retrievers"]["rrf"]["components"] == ["bm25", "tfidf", "dense"]
    assert cfg["dataset"]["counts"]["documents"] == 4
    with (out / "per_query_results.csv").open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 4 * (1 + 2)  # 4 methods x (1 test + 2 train queries)
    assert "| RRF |" in (out / "summary.md").read_text(encoding="utf-8")
    # Embeddings cached under the processed directory.
    assert (Path(scifact_config["paths"]["processed_dir"]) / "dense").is_dir()
