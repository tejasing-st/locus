"""Command-line interface."""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeElapsedColumn

from . import __version__
from .embed import DEFAULT_MODEL, get_embedder
from .indexer import index_repo
from .parser import extract_symbols
from .store import Store, find_index, index_path

console = Console()
err = Console(stderr=True)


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
            f"[red]No locus index found at or above {start.resolve()}.[/]\n"
            "Run [bold]locus index[/] in your repository first."
        )
        return None
    return root, Store(index_path(root))


# --- commands ------------------------------------------------------------------
def _cmd_index(args: argparse.Namespace) -> int:
    target = Path(args.path)
    if not target.is_dir():
        err.print(f"[red]{target} is not a directory.[/]")
        return 2
    root = _repo_root(target)
    store = Store(index_path(root))
    try:
        model = args.model or store.get_meta("model") or DEFAULT_MODEL
        embedder = get_embedder(model)
        err.print(f"Indexing [bold]{root}[/] with [cyan]{model}[/]")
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


def _cmd_status(args: argparse.Namespace) -> int:
    opened = _open_index(args.path)
    if opened is None:
        return 1
    root, store = opened
    try:
        c = store.counts()
        console.print(f"[bold]Index:[/]   {store.path}")
        console.print(f"[bold]Repo:[/]    {root}")
        console.print(f"[bold]Model:[/]   {store.get_meta('model')}")
        console.print(f"[bold]Files:[/]   {c['files']}")
        console.print(f"[bold]Symbols:[/] {c['symbols']}")
        console.print(f"[bold]Calls:[/]   {c['calls']}")
    finally:
        store.close()
    return 0


def _cmd_symbols(args: argparse.Namespace) -> int:
    root = Path(args.path).resolve()
    files = [root] if root.is_file() else sorted(root.rglob("*.py"))
    for f in files:
        rel = f.name if root.is_file() else f.relative_to(root).as_posix()
        for s in extract_symbols(f.read_bytes(), rel):
            doc = s.docstring.splitlines()[0] if s.docstring else ""
            console.print(
                f"[cyan]{s.path}:{s.start_line}[/] [bold]{s.qualname}[/] "
                f"[dim]({s.kind})[/] {doc}",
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
    except RuntimeError as exc:
        err.print(f"[red]{exc}[/]")
        return 1


if __name__ == "__main__":
    sys.exit(main())
