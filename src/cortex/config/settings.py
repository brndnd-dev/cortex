"""Configuration loading using Python's built-in ``tomllib``."""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any

DEFAULT_CONFIG = Path("configs") / "scifact.toml"


class ConfigError(ValueError):
    """Raised when a configuration file is missing or invalid."""


def find_project_root(start: Path | None = None) -> Path:
    """Return the nearest ancestor of ``start`` containing ``pyproject.toml``.

    Falls back to the current working directory if none is found.
    """
    current = (start or Path.cwd()).resolve()
    if current.is_file():
        current = current.parent
    for candidate in (current, *current.parents):
        if (candidate / "pyproject.toml").is_file():
            return candidate
    return Path.cwd().resolve()


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load a TOML configuration file.

    If ``path`` is relative and does not exist relative to the working
    directory, it is resolved against the project root.
    """
    config_path = Path(path) if path is not None else DEFAULT_CONFIG
    if not config_path.is_absolute() and not config_path.exists():
        config_path = find_project_root() / config_path
    if not config_path.is_file():
        raise ConfigError(f"Configuration file not found: {config_path}")
    try:
        with config_path.open("rb") as fh:
            config = tomllib.load(fh)
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"Invalid TOML in {config_path}: {exc}") from exc
    config["_meta"] = {
        "config_path": str(config_path.resolve()),
        "project_root": str(find_project_root(config_path)),
    }
    return config


def resolve_path(config: dict[str, Any], value: str | Path) -> Path:
    """Resolve a path from the config against the project root."""
    p = Path(value)
    if p.is_absolute():
        return p
    root = Path(config.get("_meta", {}).get("project_root", find_project_root()))
    return root / p
