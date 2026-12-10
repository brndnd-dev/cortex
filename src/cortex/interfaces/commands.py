"""CLI commands for the engine: ingest, search, context, docs."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from typing import Any

from cortex.core.engine import Cortex


def _common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", default=None, help="Engine config (default configs/cortex.toml)")
    parser.add_argument("-v", "--verbose", action="store_true", help="Show progress logs")


def _open(args: argparse.Namespace) -> Cortex:
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING, format="%(levelname)s %(message)s"
    )
    return Cortex.from_config(args.config)


def ingest_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="cortex ingest", description="Add or sync a folder into a scope.")
    parser.add_argument("folder", help="Folder of Markdown/TXT files (searched recursively)")
    parser.add_argument("--scope", required=True, help="Scope name, e.g. 'notes' or 'cs4320'")
    parser.add_argument("--no-sync", action="store_true", help="Keep documents whose files were deleted")
    parser.add_argument("--no-index", action="store_true", help="Skip building the index and embeddings now")
    _common(parser)
    args = parser.parse_args(argv)
    cortex = _open(args)
    report = cortex.ingest(args.folder, args.scope, sync=not args.no_sync)
    print(report.summary())
    for rel, reason in report.skip_reasons.items():
        print(f"  skipped {rel}: {reason}")
    if not args.no_index:
        chunks = cortex.build_index()  # embeds and caches new chunks now, not on the first search
        scopes = cortex.scopes()
        print(f"index ready: {chunks} chunks from {sum(scopes.values())} documents in {len(scopes)} scope(s)")
    return 0


def _print_results(results: list[Any], snippet: int) -> None:
    if not results:
        print("No results.")
        return
    for r in results:
        where = f"{r.title} › {r.heading}" if r.heading else r.title
        text = " ".join(r.text.split())
        print(f"[{r.rank}] {where}  ({r.scope}, score {r.score:.4f}, {r.ranker})")
        print(f"    {r.source_path}")
        print(f"    {text[:snippet]}{'…' if len(text) > snippet else ''}")


def search_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="cortex search", description="Search ingested documents.")
    parser.add_argument("query")
    parser.add_argument("--scope", action="append", dest="scopes", help="Limit to a scope (repeatable)")
    parser.add_argument("-k", type=int, default=5, help="Number of results (default 5)")
    parser.add_argument("--no-rerank", action="store_true", help="Use RRF order only")
    parser.add_argument("--json", action="store_true", help="Print results as JSON")
    parser.add_argument("--snippet", type=int, default=240, help="Characters of text to show")
    _common(parser)
    args = parser.parse_args(argv)
    cortex = _open(args)
    results = cortex.search(args.query, scopes=args.scopes, k=args.k, rerank=not args.no_rerank)
    if args.json:
        print(json.dumps([r.to_dict() for r in results], indent=2, ensure_ascii=False))
    else:
        _print_results(results, args.snippet)
    return 0


def context_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="cortex context", description="Build an LLM context package.")
    parser.add_argument("query")
    parser.add_argument("--scope", action="append", dest="scopes", help="Limit to a scope (repeatable)")
    parser.add_argument("--budget", type=int, default=None, help="Token budget (default from config)")
    parser.add_argument("--no-rerank", action="store_true")
    parser.add_argument("--json", action="store_true", help="Print the package and citations as JSON")
    _common(parser)
    args = parser.parse_args(argv)
    cortex = _open(args)
    pkg = cortex.build_context(
        args.query, scopes=args.scopes, token_budget=args.budget, rerank=not args.no_rerank
    )
    if args.json:
        print(json.dumps({"text": pkg.text, "tokens": pkg.tokens, "citations": pkg.citations()}, indent=2))
    else:
        print(pkg.text)
        print(f"\n--- {len(pkg.items)} sources, ~{pkg.tokens}/{pkg.budget} tokens", file=sys.stderr)
    return 0


def docs_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="cortex docs", description="Inspect or remove stored documents.")
    sub = parser.add_subparsers(dest="action", required=True)
    ls = sub.add_parser("list", help="List scopes, or documents in a scope")
    ls.add_argument("--scope", action="append", dest="scopes")
    rm = sub.add_parser("remove", help="Remove documents by ID, or a whole scope")
    rm.add_argument("document_ids", nargs="*")
    rm.add_argument("--scope", default=None, help="Remove every document in this scope")
    for p in (ls, rm):
        _common(p)
    args = parser.parse_args(argv)
    cortex = _open(args)
    if args.action == "list":
        if not args.scopes:
            scopes = cortex.scopes()
            if not scopes:
                print("No documents yet. Add some with: cortex ingest <folder> --scope <name>")
            for scope, count in scopes.items():
                print(f"{scope}: {count} documents")
        else:
            for d in cortex.documents(args.scopes):
                print(f"{d.document_id}\t{d.title}\t{d.updated_at}")
        return 0
    if not args.document_ids and not args.scope:
        parser.error("give document IDs or --scope")
    print(f"removed {cortex.remove(document_ids=args.document_ids, scope=args.scope)} documents")
    return 0
