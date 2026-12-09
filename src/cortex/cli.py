"""Command-line entry point: ``cortex <command> [options]``.

Each command forwards its remaining arguments to the corresponding module's ``main``.
"""

from __future__ import annotations

import importlib
import sys

COMMANDS = {
    # Using Cortex on your own documents
    "ingest": ("cortex.interfaces.commands:ingest_main", "Add or sync a folder of Markdown/TXT into a scope"),
    "search": ("cortex.interfaces.commands:search_main", "Search ingested documents"),
    "context": ("cortex.interfaces.commands:context_main", "Build a cited context package for an LLM"),
    "docs": ("cortex.interfaces.commands:docs_main", "List or remove stored documents and scopes"),
    "mcp": ("cortex.interfaces.mcp_server:main", "Run as an MCP server (stdio) for LLM clients"),
    # Research experiments (SciFact)
    "prepare": ("cortex.data.beir_scifact:main", "Download, validate and process BEIR SciFact"),
    "benchmark": ("cortex.evaluation.benchmark:main", "Phase 2: BM25, TF-IDF, dense and RRF baselines"),
    "rerank": ("cortex.evaluation.rerank_experiment:main", "Phase 3: train and evaluate rerankers"),
    "ablate": ("cortex.evaluation.ablation:main", "Feature ablation, optionally over several seeds"),
}


def usage() -> str:
    lines = ["usage: cortex <command> [options]", "", "commands:"]
    lines += [f"  {name:<10} {desc}" for name, (_, desc) in COMMANDS.items()]
    lines += ["", "Run 'cortex <command> --help' for a command's options."]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if not args or args[0] in ("-h", "--help"):
        print(usage())
        return 0
    command, rest = args[0], args[1:]
    if command not in COMMANDS:
        print(f"cortex: unknown command {command!r}\n\n{usage()}", file=sys.stderr)
        return 2
    module_name, _, func_name = COMMANDS[command][0].partition(":")
    func = getattr(importlib.import_module(module_name), func_name or "main")
    return int(func(rest))


if __name__ == "__main__":
    sys.exit(main())
