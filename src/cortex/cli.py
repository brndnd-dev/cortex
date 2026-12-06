"""Command-line entry point: ``cortex <command> [options]``.

Each command forwards its remaining arguments to the corresponding module's ``main``.
"""

from __future__ import annotations

import importlib
import sys

COMMANDS = {
    "prepare": ("cortex.data.beir_scifact", "Download, validate and process BEIR SciFact"),
    "benchmark": ("cortex.evaluation.benchmark", "Phase 2: BM25, TF-IDF, dense and RRF baselines"),
    "rerank": ("cortex.evaluation.rerank_experiment", "Phase 3: train and evaluate rerankers"),
    "ablate": ("cortex.evaluation.ablation", "Feature ablation, optionally over several seeds"),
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
    module = importlib.import_module(COMMANDS[command][0])
    return int(module.main(rest))


if __name__ == "__main__":
    sys.exit(main())
