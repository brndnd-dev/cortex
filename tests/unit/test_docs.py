"""Keep the user manual in step with the CLI: every command must be documented."""

from __future__ import annotations

from pathlib import Path

from cortex.cli import COMMANDS

ROOT = Path(__file__).resolve().parents[2]


def test_every_cli_command_is_in_the_user_manual() -> None:
    manual = (ROOT / "docs" / "USER_MANUAL.md").read_text(encoding="utf-8")
    missing = [name for name in COMMANDS if f"cortex {name}" not in manual]
    assert not missing, f"Document these commands in docs/USER_MANUAL.md: {missing}"


def test_readme_links_the_manual() -> None:
    assert "docs/USER_MANUAL.md" in (ROOT / "README.md").read_text(encoding="utf-8")
