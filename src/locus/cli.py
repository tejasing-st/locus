"""Command-line interface."""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

from rich.console import Console
from rich.markup import escape
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeElapsedColumn
from rich.syntax import Syntax

from . import __version__
from .embed import DEFAULT_MODEL, get_embedder
from .indexer import discover_files, index_repo
from .parser import extract_symbols
from .search import Hit, search
from .errors import LocusError
from .store import Store, StoredSymbol, delete_index, find_index, index_path

# soft_wrap: never insert hard line breaks, so piped output (grep, less, files)
# keeps one result per line; terminals still wrap long lines visually.
console = Console(soft_wrap=True)
err = Console(stderr=True, soft_wrap=True)

# Everything printed through Rich is parsed as markup, and source code is full
# of brackets (`list[int]`, docstrings with "[/]"). Escape every value that
# comes from the repository or the user; only our own styling may be markup.
_e = escape


def _notify(message: str) -> None:
    err.print(f"[yellow]{_e(message)}[/]")


def _repo_root(path: Path) -> Path:
    """The git work tree containing `path`, or `path` itself."""
    try:
        out = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "--show-toplevel"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        return Path(out).resolve()
    except (OSError, subprocess.CalledProcessError):
        return path.resolve()


def _open_index(path_arg: str | None) -> tuple[Path, Store] | None:
    start = Path(path_arg or ".")
    root = find_index(start)
    if root is None:
        err.print(
            f"[red]No locus index found at or above {_e(str(start.resolve()))}.[/]\n"
            "Run [bold]locus index[/] in your repository first."
        )
        return None
    return root, Store(index_path(root))


# --- commands ------------------------------------------------------------------
def _cmd_index(args: argparse.Namespace) -> int:
    target = Path(args.path)
    if not target.is_dir():
        err.print(f"[red]{_e(str(target))} is not a directory.[/]")
        return 2
    root = _repo_root(target)
    if args.rebuild:
        delete_index(root)  # also recovers from a corrupt index file
    store = Store(index_path(root))
    try:
        model = args.model or store.get_meta("model") or DEFAULT_MODEL
        embedder = get_embedder(model, notify=_notify)
        err.print(f"Indexing [bold]{_e(str(root))}[/] with [cyan]{_e(model)}[/]")
        started = time.perf_counter()
        with Progress(
            TextColumn("[progress.description]{task.description}"),
            BarColumn(), MofNCompleteColumn(), TimeElapsedColumn(),
            console=err, transient=True,
        ) as bar:
            task = bar.add_task("Parsing & embedding files", total=None)

            def progress(done: int, total: int) -> None:
                bar.update(task, completed=done, total=total)

            stats = index_repo(root, store, embedder, rebuild=args.rebuild, progress=progress)
        took = time.perf_counter() - started
        err.print(
            f"[green]Done[/] in {took:.1f}s: {stats.added} added, {stats.updated} updated, "
            f"{stats.removed} removed, {stats.unchanged} unchanged files; "
            f"{stats.symbols} symbols indexed."
        )
        if stats.skipped:
            err.print(f"[yellow]Skipped {len(stats.skipped)} unreadable or oversized files.[/]")
    finally:
        store.close()
    return 0


GRAPH_LIMIT = 8  # neighbours shown per direction


def _ref(s: StoredSymbol) -> str:
    return f"{_e(s.qualname)} [cyan]{_e(s.path)}:{s.start_line}[/]"


def _ref_json(s: StoredSymbol) -> dict:
    return {"qualname": s.qualname, "path": s.path, "line": s.start_line}


def _print_graph(store: Store, s: StoredSymbol, indent: str = "    ") -> None:
    callers = store.callers(s.id)
    callees, external = store.callees(s.id)
    for label, items in (("called by", callers), ("calls", callees)):
        if not items:
            continue
        shown = ", ".join(_ref(x) for x in items[:GRAPH_LIMIT])
        more = f" [dim](+{len(items) - GRAPH_LIMIT} more)[/]" if len(items) > GRAPH_LIMIT else ""
        console.print(f"{indent}[blue]{label}:[/] {shown}{more}", highlight=False)
    if not callers and not callees:
        console.print(f"{indent}[dim]no indexed callers or callees[/]")


def _hit_json(rank: int, h: Hit, root: Path) -> dict:
    s = h.symbol
    return {
        "rank": rank, "name": s.name, "qualname": s.qualname, "kind": s.kind,
        "path": s.path, "abspath": str(root / s.path),
        "start_line": s.start_line, "end_line": s.end_line,
        "signature": s.signature, "docstring": s.docstring,
        "score": round(h.score, 6), "similarity": round(h.similarity, 4),
        "reasons": h.reasons,
    }


def _print_hit(rank: int, h: Hit, show_code: bool, explain: bool, code_lines: int,
               store: Store | None = None) -> None:
    s = h.symbol
    console.print(
        f"[bold yellow]{rank:>2}.[/] [bold]{_e(s.qualname)}[/] [dim]{s.kind}[/]  "
        f"[cyan]{_e(s.path)}:{s.start_line}[/]",
        highlight=False,
    )
    if s.docstring:
        console.print(f"    [green]{_e(s.docstring.splitlines()[0])}[/]", highlight=False)
    if show_code:
        lines = s.code.splitlines()
        snippet = "\n".join(lines[:code_lines])
        console.print(Syntax(snippet, "python", line_numbers=True, start_line=s.start_line,
                             theme="ansi_dark", word_wrap=False, padding=(0, 4)))
        if len(lines) > code_lines:
            console.print(f"    [dim]... {len(lines) - code_lines} more lines[/]")
    else:
        console.print(f"    [dim]{_e(s.signature)}[/]", highlight=False)
    if explain:
        console.print(
            f"    [magenta]score={h.score:.4f} cos={h.similarity:.3f} "
            f"({_e(', '.join(h.reasons) or 'no signal')})[/]",
            highlight=False,
        )
    if store is not None:
        _print_graph(store, s)


def _cmd_search(args: argparse.Namespace) -> int:
    opened = _open_index(args.index)
    if opened is None:
        return 1
    root, store = opened
    try:
        if store.counts()["symbols"] == 0:
            err.print("[yellow]The index is empty. Run `locus index`.[/]")
            return 1
        embedder = get_embedder(store.get_meta("model") or DEFAULT_MODEL, notify=_notify)
        query = " ".join(args.query)
        hits = search(
            store, embedder, query, k=args.limit,
            kinds=set(args.kind) if args.kind else None,
            path_glob=args.path, include_tests=not args.no_tests,
        )
        if args.json:
            out = []
            for i, h in enumerate(hits, 1):
                item = _hit_json(i, h, root)
                if args.graph:
                    callees, _ = store.callees(h.symbol.id)
                    item["callers"] = [_ref_json(x) for x in store.callers(h.symbol.id)]
                    item["callees"] = [_ref_json(x) for x in callees]
                out.append(item)
            print(json.dumps(out, indent=2))
            return 0
        if not hits:
            err.print("No matches.")
            return 1
        for i, h in enumerate(hits, 1):
            _print_hit(i, h, args.code, args.explain, args.lines,
                       store if args.graph else None)
            if i != len(hits):
                console.print()
    finally:
        store.close()
    return 0


def _cmd_calls(args: argparse.Namespace) -> int:
    opened = _open_index(args.index)
    if opened is None:
        return 1
    _, store = opened
    try:
        matches = store.symbols_named([args.symbol])
        if not matches:
            err.print(f"No symbol named [bold]{_e(args.symbol)}[/]. Try `locus search {_e(args.symbol)}`.")
            return 1
        for i, s in enumerate(matches):
            if i:
                console.print()
            console.print(f"[bold]{_e(s.qualname)}[/] [dim]{s.kind}[/]  [cyan]{_e(s.path)}:{s.start_line}[/]",
                          highlight=False)
            callers = store.callers(s.id)
            callees, external = store.callees(s.id)
            console.print(f"  [blue]called by ({len(callers)}):[/]")
            for c in callers:
                console.print(f"    {_ref(c)}", highlight=False)
            console.print(f"  [blue]calls ({len(callees)}):[/]")
            for c in callees:
                console.print(f"    {_ref(c)}", highlight=False)
            if external and args.all:
                console.print(f"  [blue]calls outside the index:[/] {_e(', '.join(external))}",
                              highlight=False)
        if len(matches) > 1:
            console.print(
                f"\n[dim]{len(matches)} symbols share this name; edges are matched by name, "
                "so they are approximate.[/]"
            )
    finally:
        store.close()
    return 0


def _cmd_status(args: argparse.Namespace) -> int:
    opened = _open_index(args.path)
    if opened is None:
        return 1
    root, store = opened
    try:
        c = store.counts()
        console.print(f"[bold]Index:[/]   {_e(str(store.path))}")
        console.print(f"[bold]Repo:[/]    {_e(str(root))}")
        console.print(f"[bold]Model:[/]   {_e(str(store.get_meta('model')))}")
        console.print(f"[bold]Files:[/]   {c['files']}")
        console.print(f"[bold]Symbols:[/] {c['symbols']}")
        console.print(f"[bold]Calls:[/]   {c['calls']}")
    finally:
        store.close()
    return 0


def _cmd_symbols(args: argparse.Namespace) -> int:
    target = Path(args.path).resolve()
    if target.is_file():
        files = [(target, target.name)]
    elif target.is_dir():
        # Same file selection as `locus index`: .gitignore respected, venvs skipped.
        files = [(target / rel, rel) for rel in discover_files(target)]
    else:
        err.print(f"[red]{_e(str(target))} does not exist.[/]")
        return 2
    for f, rel in files:
        for s in extract_symbols(f.read_bytes(), rel):
            doc = s.docstring.splitlines()[0] if s.docstring else ""
            console.print(
                f"[cyan]{_e(s.path)}:{s.start_line}[/] [bold]{_e(s.qualname)}[/] "
                f"[dim]({s.kind})[/] {_e(doc)}",
                highlight=False,
            )
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="locus", description="Semantic code search for Python repos.")
    p.add_argument("--version", action="version", version=f"locus {__version__}")
    sub = p.add_subparsers(dest="command", required=True, metavar="COMMAND")

    sp = sub.add_parser("index", help="Build or update the index for a repository.")
    sp.add_argument("path", nargs="?", default=".", help="Directory inside the repo (default: .)")
    sp.add_argument("--model", help=f"Embedding model (default: {DEFAULT_MODEL}, or the index's).")
    sp.add_argument("--rebuild", action="store_true", help="Discard the index and start over.")
    sp.set_defaults(func=_cmd_index)

    sp = sub.add_parser("search", help="Search the index with natural language or identifiers.")
    sp.add_argument("query", nargs="+", help='e.g. "where do we retry failed payments?"')
    sp.add_argument("-n", "--limit", type=int, default=10, help="Number of results (default 10).")
    sp.add_argument("-c", "--code", action="store_true", help="Show source for each hit.")
    sp.add_argument("--lines", type=int, default=15, help="Max source lines with --code.")
    sp.add_argument("--kind", action="append", choices=["function", "method", "class"],
                    help="Only this kind (repeatable).")
    sp.add_argument("--path", help="Only files matching this prefix or glob, e.g. 'src/billing/'.")
    sp.add_argument("--no-tests", action="store_true", help="Exclude test files.")
    sp.add_argument("--explain", action="store_true", help="Show why each hit ranked.")
    sp.add_argument("-g", "--graph", action="store_true", help="Show callers/callees of each hit.")
    sp.add_argument("--json", action="store_true", help="Machine-readable output.")
    sp.add_argument("--index", help="Directory to look for the index from (default: cwd).")
    sp.set_defaults(func=_cmd_search)

    sp = sub.add_parser("calls", help="Show callers and callees of a symbol.")
    sp.add_argument("symbol", help="Name or qualified name, e.g. charge or StripeGateway.charge")
    sp.add_argument("--all", action="store_true", help="Also list calls to unindexed names.")
    sp.add_argument("--index", help="Directory to look for the index from (default: cwd).")
    sp.set_defaults(func=_cmd_calls)

    sp = sub.add_parser("status", help="Show what the nearest index contains.")
    sp.add_argument("path", nargs="?", default=None)
    sp.set_defaults(func=_cmd_status)

    sp = sub.add_parser("symbols", help="List functions/classes the parser finds (no index needed).")
    sp.add_argument("path", nargs="?", default=".")
    sp.set_defaults(func=_cmd_symbols)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except KeyboardInterrupt:
        err.print("[yellow]Interrupted. Finished work is saved; re-run to continue.[/]")
        return 130
    except LocusError as exc:
        err.print(f"[red]{_e(str(exc))}[/]")
        return 1
    except sqlite3.DatabaseError as exc:
        err.print(
            f"[red]The locus index could not be read or written ({_e(str(exc))}).[/]\n"
            "Rebuild it with `locus index --rebuild`."
        )
        return 1
    except Exception as exc:
        if os.environ.get("LOCUS_DEBUG"):
            raise
        err.print(
            f"[red]locus failed: {_e(type(exc).__name__)}: {_e(str(exc))}[/]\n"
            "Re-run with LOCUS_DEBUG=1 for the full traceback, and please report it at "
            "https://github.com/tejasing-st/locus/issues"
        )
        return 1


if __name__ == "__main__":
    sys.exit(main())
