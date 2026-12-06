"""Saving and loading trained reranker artifacts with metadata."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib

from cortex.ml.features import FEATURE_NAMES, FEATURE_SCHEMA_VERSION


class IncompatibleModelError(ValueError):
    """A saved model was built with a different feature schema than the current code."""


def save_model(model: Any, metadata: dict[str, Any], directory: Path, name: str) -> Path:
    """Write ``<name>.joblib`` and ``<name>.json`` (metadata) into ``directory``."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.joblib"
    joblib.dump(model, path)
    (directory / f"{name}.json").write_text(
        json.dumps(metadata, indent=2, default=str) + "\n", encoding="utf-8", newline="\n"
    )
    return path


def load_reranker(directory: Path, name: str) -> tuple[Any, dict[str, Any]]:
    """Load a saved reranker and check it matches the current feature schema.

    Raises :class:`IncompatibleModelError` if the schema version differs or the model
    expects features the current code does not produce.
    """
    model, metadata = load_model(directory, name)
    version = metadata.get("feature_schema_version")
    if version != FEATURE_SCHEMA_VERSION:
        raise IncompatibleModelError(
            f"{name}: feature schema {version!r} does not match current {FEATURE_SCHEMA_VERSION}; retrain it"
        )
    unknown = [f for f in metadata.get("features", []) if f not in FEATURE_NAMES]
    if unknown or not metadata.get("features"):
        raise IncompatibleModelError(f"{name}: unknown or missing features {unknown}")
    return model, metadata


def load_model(directory: Path, name: str) -> tuple[Any, dict[str, Any]]:
    """Load a model saved by :func:`save_model`. Only load artifacts you created (joblib uses pickle)."""
    model = joblib.load(directory / f"{name}.joblib")
    metadata = json.loads((directory / f"{name}.json").read_text(encoding="utf-8"))
    return model, metadata
