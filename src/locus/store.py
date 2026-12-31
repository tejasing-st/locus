"""SQLite storage for files, symbols, embeddings, call edges and a full-text index."""

from __future__ import annotations

import json
import logging
import sqlite3
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .errors import LocusError
from .parser import Symbol
from .text import searchable_terms

log = logging.getLogger(__name__)

SCHEMA_VERSION = "1"
INDEX_DIR = ".locus"
INDEX_FILE = "index.db"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS files (
    id INTEGER PRIMARY KEY,
    path TEXT NOT NULL UNIQUE,
    sha TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS symbols (
    id INTEGER PRIMARY KEY,
    file_id INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    qualname TEXT NOT NULL,
    kind TEXT NOT NULL,
    start_line INTEGER NOT NULL,
    end_line INTEGER NOT NULL,
    signature TEXT NOT NULL,
    docstring TEXT NOT NULL,
    code TEXT NOT NULL,
    embedding BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS symbols_name ON symbols(name);
CREATE INDEX IF NOT EXISTS symbols_file ON symbols(file_id);
CREATE TABLE IF NOT EXISTS calls (
    caller_id INTEGER NOT NULL REFERENCES symbols(id) ON DELETE CASCADE,
    callee_name TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS calls_callee ON calls(callee_name);
CREATE INDEX IF NOT EXISTS calls_caller ON calls(caller_id);
-- rowid = symbols.id. Identifiers are expanded into sub-words at insert time.
CREATE VIRTUAL TABLE IF NOT EXISTS symbols_fts USING fts5(
    names, docstring, body, tokenize = 'porter unicode61'
);
"""


@dataclass
class StoredSymbol:
    id: int
    path: str
    name: str
    qualname: str
    kind: str
    start_line: int
    end_line: int
    signature: str
    docstring: str
    code: str


_SYMBOL_COLS = (
    "s.id, f.path, s.name, s.qualname, s.kind, s.start_line, s.end_line, "
    "s.signature, s.docstring, s.code"
)


def index_path(root: Path) -> Path:
    return root / INDEX_DIR / INDEX_FILE


def delete_index(root: Path) -> None:
    """Remove the index database (and SQLite's WAL side files) under `root`."""
    db = index_path(root)
    for f in (db, db.with_name(db.name + "-wal"), db.with_name(db.name + "-shm")):
        f.unlink(missing_ok=True)


def find_index(start: Path) -> Path | None:
    """Walk up from `start` to the nearest directory that holds an index."""
    start = start.resolve()
    for d in [start, *start.parents]:
        if index_path(d).is_file():
            return d
    return None


class Store:
    def __init__(self, db_path: Path):
        db_path.parent.mkdir(parents=True, exist_ok=True)
        gitignore = db_path.parent / ".gitignore"
        if not gitignore.exists():
            gitignore.write_text("*\n")  # keep the index out of the user's repo
        self.path = db_path
        try:
            self.conn = sqlite3.connect(db_path)
            self.conn.execute("PRAGMA foreign_keys = ON")
            self.conn.execute("PRAGMA journal_mode = WAL")
            self.conn.executescript(_SCHEMA)
        except sqlite3.DatabaseError as exc:
            raise LocusError(
                f"The index at {db_path} is unreadable ({exc}). "
                "Rebuild it with `locus index --rebuild`."
            ) from exc
        self._check_schema()

    def _check_schema(self) -> None:
        version = self.get_meta("schema_version")
        if version is None:
            self.set_meta("schema_version", SCHEMA_VERSION)
            self.conn.commit()
        elif version != SCHEMA_VERSION:
            raise LocusError(
                f"Index at {self.path} uses schema v{version}; this locus needs "
                f"v{SCHEMA_VERSION}. Rebuild it with `locus index --rebuild`."
            )

    def close(self) -> None:
        self.conn.close()

    # --- meta -----------------------------------------------------------------
    def get_meta(self, key: str) -> str | None:
        row = self.conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return row[0] if row else None

    def set_meta(self, key: str, value: str) -> None:
        self.conn.execute(
            "INSERT INTO meta(key, value) VALUES(?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, value),
        )

    # --- writes -----------------------------------------------------------------
    def file_hashes(self) -> dict[str, str]:
        return dict(self.conn.execute("SELECT path, sha FROM files"))

    def delete_file(self, path: str) -> None:
        self.conn.execute(
            "DELETE FROM symbols_fts WHERE rowid IN ("
            " SELECT s.id FROM symbols s JOIN files f ON f.id = s.file_id WHERE f.path = ?)",
            (path,),
        )
        self.conn.execute("DELETE FROM files WHERE path = ?", (path,))

    def replace_file(self, path: str, sha: str, symbols: list[Symbol], vectors: np.ndarray) -> None:
        """Atomically (with the caller's commit) swap in a file's new symbols."""
        self.delete_file(path)
        cur = self.conn.execute("INSERT INTO files(path, sha) VALUES(?, ?)", (path, sha))
        file_id = cur.lastrowid
        for sym, vec in zip(symbols, vectors):
            cur = self.conn.execute(
                "INSERT INTO symbols(file_id, name, qualname, kind, start_line, end_line,"
                " signature, docstring, code, embedding) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (
                    file_id, sym.name, sym.qualname, sym.kind, sym.start_line, sym.end_line,
                    sym.signature, sym.docstring, sym.code,
                    np.asarray(vec, dtype=np.float32).tobytes(),
                ),
            )
            sid = cur.lastrowid
            self.conn.executemany(
                "INSERT INTO calls(caller_id, callee_name) VALUES (?, ?)",
                [(sid, c) for c in sym.calls],
            )
            self.conn.execute(
                "INSERT INTO symbols_fts(rowid, names, docstring, body) VALUES (?,?,?,?)",
                (
                    sid,
                    searchable_terms(f"{sym.qualname} {sym.path.replace('/', ' ')}"),
                    sym.docstring,
                    searchable_terms(sym.code),
                ),
            )

    def clear(self) -> None:
        self.conn.execute("DELETE FROM symbols_fts")
        self.conn.execute("DELETE FROM files")
        self.conn.execute("DELETE FROM meta WHERE key != 'schema_version'")
        self.conn.commit()

    def commit(self) -> None:
        self.conn.commit()

    # --- reads ------------------------------------------------------------------
    def counts(self) -> dict[str, int]:
        q = lambda sql: self.conn.execute(sql).fetchone()[0]  # noqa: E731
        return {
            "files": q("SELECT COUNT(*) FROM files"),
            "symbols": q("SELECT COUNT(*) FROM symbols"),
            "calls": q("SELECT COUNT(*) FROM calls"),
        }

    def embeddings(self) -> tuple[np.ndarray, np.ndarray]:
        """All symbol ids and their (L2-normalized) embedding matrix."""
        rows = self.conn.execute("SELECT id, embedding FROM symbols ORDER BY id").fetchall()
        if not rows:
            return np.zeros(0, dtype=np.int64), np.zeros((0, 0), dtype=np.float32)
        ids = np.fromiter((r[0] for r in rows), dtype=np.int64, count=len(rows))
        mat = np.vstack([np.frombuffer(r[1], dtype=np.float32) for r in rows])
        return ids, mat

    def fts_search(self, match: str, limit: int,
                   only_ids: set[int] | None = None) -> list[tuple[int, float]]:
        """(symbol id, bm25) pairs, best first. Lower bm25 is better in SQLite.

        `only_ids` restricts the search in SQL, so filters (--path, --kind,
        --no-tests) don't starve the result list the way post-filtering would.
        """
        # Column weights: names matter most, then docstrings, then body text.
        sql = (
            "SELECT rowid, bm25(symbols_fts, 10.0, 4.0, 1.0) AS score FROM symbols_fts "
            "WHERE symbols_fts MATCH ?"
        )
        params: list = [match]
        if only_ids is not None:
            sql += " AND rowid IN (SELECT value FROM json_each(?))"
            params.append(json.dumps(sorted(only_ids)))
        sql += " ORDER BY score LIMIT ?"
        params.append(limit)
        try:
            return self.conn.execute(sql, params).fetchall()
        except sqlite3.OperationalError as exc:
            # Only reachable through an unexpected FTS syntax error; don't fail
            # the search, but don't hide it either.
            log.warning("keyword search failed for %r: %s", match, exc)
            return []

    def symbols_by_ids(self, ids: list[int]) -> dict[int, StoredSymbol]:
        if not ids:
            return {}
        marks = ",".join("?" * len(ids))
        rows = self.conn.execute(
            f"SELECT {_SYMBOL_COLS} FROM symbols s JOIN files f ON f.id = s.file_id "
            f"WHERE s.id IN ({marks})",
            ids,
        ).fetchall()
        return {r[0]: StoredSymbol(*r) for r in rows}

    def symbols_named(self, names: list[str]) -> list[StoredSymbol]:
        if not names:
            return []
        marks = ",".join("?" * len(names))
        rows = self.conn.execute(
            f"SELECT {_SYMBOL_COLS} FROM symbols s JOIN files f ON f.id = s.file_id "
            f"WHERE s.name IN ({marks}) OR s.qualname IN ({marks}) ORDER BY f.path, s.start_line",
            [*names, *names],
        ).fetchall()
        return [StoredSymbol(*r) for r in rows]

    def lower_names(self) -> dict[str, list[int]]:
        """Lower-cased symbol name -> symbol ids, for exact-match boosting."""
        out: dict[str, list[int]] = {}
        for sid, name in self.conn.execute("SELECT id, name FROM symbols"):
            out.setdefault(name.lower(), []).append(sid)
        return out

    # --- call graph -------------------------------------------------------------
    # Edges are stored by callee *name* and resolved at query time. This is
    # approximate (no type inference: `x.charge()` links to every `charge`), but
    # it survives incremental re-indexing without fix-ups and is right far more
    # often than not in application code.
    def callees(self, sid: int) -> tuple[list[StoredSymbol], list[str]]:
        """(resolved symbols this one calls, names that resolve to nothing indexed)."""
        names = [r[0] for r in self.conn.execute(
            "SELECT callee_name FROM calls WHERE caller_id = ? ORDER BY callee_name", (sid,)
        )]
        if not names:
            return [], []
        marks = ",".join("?" * len(names))
        rows = self.conn.execute(
            f"SELECT {_SYMBOL_COLS} FROM symbols s JOIN files f ON f.id = s.file_id "
            f"WHERE s.name IN ({marks}) AND s.id != ? ORDER BY s.name, f.path, s.start_line",
            [*names, sid],
        ).fetchall()
        resolved = [StoredSymbol(*r) for r in rows]
        found = {s.name for s in resolved}
        return resolved, [n for n in names if n not in found]

    def callers(self, sid: int) -> list[StoredSymbol]:
        """Symbols that call something with this symbol's name."""
        rows = self.conn.execute(
            f"SELECT DISTINCT {_SYMBOL_COLS} FROM calls c "
            f"JOIN symbols s ON s.id = c.caller_id JOIN files f ON f.id = s.file_id "
            f"WHERE c.callee_name = (SELECT name FROM symbols WHERE id = ?) AND s.id != ? "
            f"ORDER BY f.path, s.start_line",
            (sid, sid),
        ).fetchall()
        return [StoredSymbol(*r) for r in rows]
