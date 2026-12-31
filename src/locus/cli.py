"""Command-line interface: `locus symbols`."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rich.console import Console

from . import __version__
from .parser import extract_symbols

console = Console()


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
    sub = p.add_subparsers(dest="command", required=True)

    sp = sub.add_parser("symbols", help="List functions/classes found by the parser (no index needed).")
    sp.add_argument("path", nargs="?", default=".")
    sp.set_defaults(func=_cmd_symbols)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
