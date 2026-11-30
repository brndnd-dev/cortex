"""Saving and loading trained reranker artifacts with metadata."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib


def save_model(model: Any, metadata: dict[str, Any], directory: Path, name: str) -> Path:
    """Write ``<name>.joblib`` and ``<name>.json`` (metadata) into ``directory``."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.joblib"
    joblib.dump(model, path)
    (directory / f"{name}.json").write_text(
        json.dumps(metadata, indent=2, default=str) + "\n", encoding="utf-8", newline="\n"
    )
    return path


def load_model(directory: Path, name: str) -> tuple[Any, dict[str, Any]]:
    """Load a model saved by :func:`save_model`. Only load artifacts you created (joblib uses pickle)."""
    model = joblib.load(directory / f"{name}.joblib")
    metadata = json.loads((directory / f"{name}.json").read_text(encoding="utf-8"))
    return model, metadata
