"""Run provenance: software versions recorded with every experiment."""

from __future__ import annotations

import platform
from importlib import metadata

from cortex import __version__

TRACKED_PACKAGES = ("numpy", "scipy", "scikit-learn", "torch", "sentence-transformers", "transformers")


def package_versions() -> dict[str, str]:
    """Python, platform, Cortex, and key ML package versions ("not installed" when absent)."""
    versions = {"python": platform.python_version(), "cortex": __version__, "platform": platform.platform()}
    for pkg in TRACKED_PACKAGES:
        try:
            versions[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            versions[pkg] = "not installed"
    return versions
