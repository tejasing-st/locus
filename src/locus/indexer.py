"""Find Python files, parse them, embed their symbols and keep the index in sync.

Re-indexing is incremental: a file is re-parsed and re-embedded only when its
content hash changed, and files that disappeared are dropped.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .embed import Embedder, symbol_text
from .parser import Symbol, extract_symbols
from .store import Store

SKIP_DIRS = {
    ".git", ".hg", ".svn", ".locus", ".venv", "venv", "env", ".env", "node_modules",
    "__pycache__", ".tox", ".nox", ".mypy_cache", ".pytest_cache", ".ruff_cache",
    "build", "dist", "site-packages", ".eggs",
}
MAX_FILE_BYTES = 1_000_000  # skip generated/vendored giants
# Symbols embedded per write transaction: bounds memory and the work lost on Ctrl-C.
CHUNK_SYMBOLS = 256


@dataclass
class IndexStats:
    added: int = 0
    updated: int = 0
    removed: int = 0
    unchanged: int = 0
    symbols: int = 0
    skipped: list[str] = field(default_factory=list)


def _git_files(root: Path) -> list[str] | None:
    """Tracked + untracked-but-not-ignored .py files, or None if not a git repo."""
    try:
        out = subprocess.run(
            ["git", "-C", str(root), "ls-files", "-z", "--cached", "--others",
             "--exclude-standard", "--", "*.py"],
            capture_output=True, check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    paths = [p for p in out.decode("utf-8", errors="replace").split("\0") if p]
    return [p for p in paths if not (set(Path(p).parts[:-1]) & SKIP_DIRS)]


def _walk_files(root: Path) -> list[str]:
    found = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not d.endswith(".egg-info")]
        for fn in filenames:
            if fn.endswith(".py"):
                found.append(Path(dirpath, fn).relative_to(root).as_posix())
    return found


def discover_files(root: Path) -> list[str]:
    """Repo-relative paths (posix) of Python files to index, respecting .gitignore."""
    files = _git_files(root)
    if files is None:
        files = _walk_files(root)
    return sorted(p for p in files if (root / p).is_file())


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


ProgressFn = Callable[[int, int], None]  # (files_done, files_total)


def index_repo(
    root: Path,
    store: Store,
    embedder: Embedder,
    rebuild: bool = False,
    progress: ProgressFn | None = None,
) -> IndexStats:
    stats = IndexStats()
    stored_model = store.get_meta("model")
    if rebuild or (stored_model is not None and stored_model != embedder.name):
        store.clear()
    store.set_meta("model", embedder.name)
    store.commit()

    known = store.file_hashes()
    current = discover_files(root)

    for gone in sorted(set(known) - set(current)):
        store.delete_file(gone)
        stats.removed += 1
    store.commit()

    # Work out which files changed before doing any expensive embedding.
    pending: list[tuple[str, str, list[Symbol]]] = []
    for rel in current:
        path = root / rel
        try:
            if path.stat().st_size > MAX_FILE_BYTES:
                stats.skipped.append(rel)
                continue
            data = path.read_bytes()
        except OSError:
            stats.skipped.append(rel)
            continue
        sha = _sha(data)
        if known.get(rel) == sha:
            stats.unchanged += 1
            continue
        if rel in known:
            stats.updated += 1
        else:
            stats.added += 1
        pending.append((rel, sha, extract_symbols(data, rel)))

    total = len(pending)
    done = 0
    if progress:
        progress(0, total)
    chunk: list[tuple[str, str, list[Symbol]]] = []
    chunk_syms = 0
    for item in pending:
        chunk.append(item)
        chunk_syms += len(item[2])
        if chunk_syms >= CHUNK_SYMBOLS:
            _flush(store, embedder, chunk)
            done += len(chunk)
            if progress:
                progress(done, total)
            chunk, chunk_syms = [], 0
    if chunk:
        _flush(store, embedder, chunk)
        done += len(chunk)
        if progress:
            progress(done, total)

    stats.symbols = store.counts()["symbols"]
    return stats


def _flush(store: Store, embedder: Embedder, chunk: list[tuple[str, str, list[Symbol]]]) -> None:
    texts = [symbol_text(s) for _, _, syms in chunk for s in syms]
    vectors = embedder.embed_documents(texts) if texts else []
    i = 0
    for rel, sha, syms in chunk:
        store.replace_file(rel, sha, syms, vectors[i : i + len(syms)])
        i += len(syms)
    store.commit()
