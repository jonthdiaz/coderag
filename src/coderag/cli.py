"""Command line interface: ``coderag index | search | eval | serve | status``."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from coderag import __version__
from coderag.config import Config, ConfigError, load_config
from coderag.evals import load_golden, run_eval
from coderag.evals.golden import GoldenFileError
from coderag.evals.metrics import GRANULARITIES, METRICS
from coderag.evals.runner import EVAL_MODES, check_gate
from coderag.indexer import Indexer, index_status
from coderag.models import SearchResult
from coderag.search import MODES, Filters, IndexNotFound, Searcher

log = logging.getLogger("coderag")


def _config(args: argparse.Namespace, repo: Path) -> Config:
    return load_config(repo, path=Path(args.config) if args.config else None)


def _repo(value: str) -> Path:
    p = Path(value).resolve()
    if not p.is_dir():
        raise SystemExit(f"coderag: {value} is not a directory")
    return p


def _err(msg: str) -> None:
    print(msg, file=sys.stderr)


# index -----------------------------------------------------------------------------------


def cmd_index(args: argparse.Namespace) -> int:
    repo = _repo(args.path)
    cfg = _config(args, repo)
    progress = None if args.quiet else _err
    stats = Indexer(repo, cfg).run(full=args.full, progress=progress)
    if args.json:
        print(json.dumps(stats.to_dict(), indent=2))
        return 0
    print(
        f"indexed {repo}: {stats.files_scanned} files "
        f"({stats.files_added} new, {stats.files_changed} changed, "
        f"{stats.files_deleted} deleted, {stats.files_unchanged} unchanged); "
        f"{stats.chunks_embedded} chunks embedded, {stats.chunks_removed} removed "
        f"in {stats.seconds:.2f}s"
    )
    if stats.full_rebuild:
        print(f"full rebuild: {stats.rebuild_reason}")
    return 0


# search ----------------------------------------------------------------------------------


def _format_result(rank: int, r: SearchResult, show_code: int) -> str:
    where = ", ".join(f"{name} #{pos}" for name, pos in sorted(r.ranks.items()))
    label = f"{r.kind} {r.symbol}".strip()
    line = f"{rank:>3}  {r.score:8.4f}  {r.location}  {label}"
    if where:
        line += f"  [{where}]"
    if show_code and r.text:
        body = r.text.splitlines()[:show_code]
        line += "\n" + "\n".join("       | " + b for b in body)
    return line


def cmd_search(args: argparse.Namespace) -> int:
    repo = _repo(args.repo)
    cfg = _config(args, repo)
    searcher = Searcher(repo, cfg)
    filters = Filters(language=args.lang, kind=args.kind, path_glob=args.path)
    results = searcher.search(
        args.query,
        k=args.k,
        mode=args.mode,
        filters=filters,
        rerank=True if args.rerank else None,
        include_text=bool(args.json or args.code),
    )
    if args.json:
        print(json.dumps([r.to_dict() for r in results], indent=2))
        return 0
    if not results:
        print("no results")
        return 1
    for i, r in enumerate(results, 1):
        print(_format_result(i, r, args.code))
    return 0


# eval ------------------------------------------------------------------------------------


def cmd_eval(args: argparse.Namespace) -> int:
    repo = _repo(args.repo)
    cfg = _config(args, repo)
    golden = load_golden(Path(args.golden))
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    if not args.no_index:
        Indexer(repo, cfg).run(progress=None if args.quiet else _err)
    report = run_eval(Searcher(repo, cfg), golden, modes, k=args.k, granularity=args.granularity)

    md = report.to_markdown()
    print(
        f"golden set: {golden.name} ({len(golden.queries)} queries), "
        f"embedder: {report.embedder}, scored per {report.granularity}"
    )
    print(md)
    if args.show_misses:
        for m in report.modes:
            misses = report.misses(m.mode)
            print(f"{m.mode} misses ({len(misses)}): {', '.join(misses) or '-'}")
    if args.json:
        Path(args.json).write_text(report.to_json() + "\n")
    if args.markdown:
        Path(args.markdown).write_text(md + "\n")

    if args.fail_under is not None:
        gate_mode = args.gate_mode or modes[-1]
        ok, value = check_gate(report, gate_mode, args.metric, args.fail_under)
        verdict = "ok" if ok else "FAILED"
        print(f"gate {gate_mode} {args.metric} = {value:.4f} (min {args.fail_under}): {verdict}")
        if not ok:
            return 2
    return 0


# serve / status --------------------------------------------------------------------------


def cmd_serve(args: argparse.Namespace) -> int:
    from coderag.mcp_server import serve

    repo = _repo(args.repo)
    cfg = _config(args, repo)
    serve(
        repo,
        cfg,
        transport=args.transport,
        host=args.host,
        port=args.port,
        index_on_start=not args.no_index,
    )
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    repo = _repo(args.repo)
    print(json.dumps(index_status(repo, _config(args, repo)), indent=2))
    return 0


# parser ----------------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="coderag", description="Hybrid code search, retrieval evals and an MCP server."
    )
    p.add_argument("--version", action="version", version=f"coderag {__version__}")
    p.add_argument("--config", help="path to a coderag.toml (default: <repo>/coderag.toml)")
    p.add_argument("-v", "--verbose", action="store_true", help="debug logging on stderr")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("index", help="index (or incrementally update) a repository")
    s.add_argument("path", nargs="?", default=".")
    s.add_argument("--full", action="store_true", help="drop the index and rebuild it")
    s.add_argument("--json", action="store_true", help="print stats as JSON")
    s.add_argument("-q", "--quiet", action="store_true")
    s.set_defaults(func=cmd_index)

    s = sub.add_parser("search", help="search an indexed repository")
    s.add_argument("query")
    s.add_argument("--repo", default=".")
    s.add_argument("--mode", choices=MODES, default=None, help="default: from config (hybrid)")
    s.add_argument("-k", "--k", type=int, default=None, help="number of results")
    s.add_argument("--lang", help="filter by language, e.g. python, go, typescript")
    s.add_argument("--kind", help="filter by chunk kind: function, method, class, type, ...")
    s.add_argument("--path", help="filter by path glob, e.g. 'src/**' or '*.go'")
    s.add_argument("--rerank", action="store_true", help="rerank with a cross-encoder")
    s.add_argument(
        "--code",
        type=int,
        nargs="?",
        const=8,
        default=0,
        metavar="LINES",
        help="print the first LINES lines of each hit (default 8)",
    )
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_search)

    s = sub.add_parser("eval", help="score search quality against golden queries")
    s.add_argument("golden", help="YAML file of golden queries")
    s.add_argument("--repo", default=".")
    s.add_argument(
        "--modes",
        default="vector,bm25,hybrid",
        help=f"comma separated, from {', '.join(EVAL_MODES)}",
    )
    s.add_argument("-k", "--k", type=int, default=None, help="cutoff (default: from the file)")
    s.add_argument("--json", metavar="PATH", help="write the full report as JSON")
    s.add_argument("--markdown", metavar="PATH", help="write the summary table as Markdown")
    s.add_argument(
        "--fail-under",
        type=float,
        default=None,
        metavar="VALUE",
        help="exit 2 if the gate metric is below VALUE",
    )
    s.add_argument("--metric", choices=METRICS, default="mrr")
    s.add_argument("--gate-mode", default=None, help="mode to gate on (default: last mode)")
    s.add_argument(
        "--granularity",
        choices=GRANULARITIES,
        default="symbol",
        help="match expected symbols, or only expected files",
    )
    s.add_argument("--no-index", action="store_true", help="don't update the index first")
    s.add_argument("--show-misses", action="store_true", help="list queries with no hit")
    s.add_argument("-q", "--quiet", action="store_true")
    s.set_defaults(func=cmd_eval)

    s = sub.add_parser("serve", help="run the MCP server")
    s.add_argument("--repo", default=".")
    s.add_argument("--transport", choices=("stdio", "streamable-http"), default="stdio")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8765)
    s.add_argument("--no-index", action="store_true", help="don't refresh the index on start")
    s.set_defaults(func=cmd_serve)

    s = sub.add_parser("status", help="show what is indexed")
    s.add_argument("--repo", default=".")
    s.set_defaults(func=cmd_status)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        stream=sys.stderr,
        format="%(levelname)s %(name)s: %(message)s",
    )
    try:
        return args.func(args)
    except (IndexNotFound, ConfigError, GoldenFileError, ValueError) as exc:
        _err(f"coderag: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
