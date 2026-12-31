"""Hybrid ranking: embeddings + BM25, fused with reciprocal rank fusion, plus exact-match boosts.

Why this shape:
  * Embeddings find code by meaning ("retry failed payments" -> a dunning loop
    that never says "retry").
  * BM25 over identifier sub-words keeps precise vocabulary matches strong,
    which embeddings alone tend to blur.
  * Reciprocal rank fusion combines the two lists without having to calibrate
    cosine similarity against BM25 scores.
  * When the query names a symbol outright (`reattempt_charge`, `DunningScheduler`),
    that symbol should win, so exact name matches get a large additive boost.
"""

from __future__ import annotations

import fnmatch
import re
from dataclasses import dataclass, field

import numpy as np

from .embed import Embedder
from .errors import LocusError
from .store import StoredSymbol, Store
from .text import identifiers, query_terms

CANDIDATES = 200  # per retriever
RRF_K = 60
EXACT_BOOST = 1.0  # beats any fused RRF score (max 2/61)

_TEST_PATH = re.compile(r"(^|/)(tests?|testing)/|(^|/)test_[^/]*\.py$|_test\.py$|(^|/)conftest\.py$")


@dataclass
class Hit:
    symbol: StoredSymbol
    score: float
    similarity: float  # cosine similarity to the query, -1..1
    vector_rank: int | None
    lexical_rank: int | None
    reasons: list[str] = field(default_factory=list)


def _looks_like_code(token: str) -> bool:
    return "_" in token or any(c.isupper() for c in token[1:])


def exact_targets(query: str) -> tuple[set[str], set[str]]:
    """Names the query asks for outright, lower-cased: (bare names, dotted qualnames).

    Identifier-shaped tokens (snake_case, camelCase, `backticked`) and single-word
    queries count; plain English words do not, so "progress bar" does not boost
    every symbol called `bar`. Dotted tokens (`Console.print`) must match the
    qualified name's suffix.
    """
    names: set[str] = set()
    dotted: set[str] = set()
    text = query
    for d in re.findall(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+", query):
        dotted.add(d.lower())
        text = text.replace(d, " ")
    for tick in re.findall(r"`([^`]+)`", text):
        names.update(t.lower() for t in identifiers(tick))
    words = identifiers(text)
    names.update(w.lower() for w in words if _looks_like_code(w))
    if len(words) == 1 and not dotted:
        names.add(words[0].lower())
    return names, dotted


def _qual_matches(qualname: str, dotted: str) -> bool:
    """`Console.print` matches `Console.print` and `rich.Console.print`, not `MyConsole.print`."""
    q = qualname.lower()
    return q == dotted or q.endswith("." + dotted)


def _fts_query(query: str) -> str | None:
    terms = query_terms(query)
    if not terms:
        return None
    return " OR ".join(f'"{t}"' for t in terms)


def _allowed(sym_path: str, kind: str, kinds: set[str] | None, path_glob: str | None,
             include_tests: bool) -> bool:
    if kinds and kind not in kinds:
        return False
    if path_glob and not (fnmatch.fnmatch(sym_path, path_glob) or sym_path.startswith(path_glob)):
        return False
    if not include_tests and _TEST_PATH.search(sym_path):
        return False
    return True


def search(
    store: Store,
    embedder: Embedder,
    query: str,
    k: int = 10,
    kinds: set[str] | None = None,
    path_glob: str | None = None,
    include_tests: bool = True,
) -> list[Hit]:
    query = query.strip()
    if not query:
        return []

    filtering = bool(kinds or path_glob or not include_tests)
    allowed: set[int] | None = None
    if filtering:
        allowed = {
            sid for sid, path, kind in store.conn.execute(
                "SELECT s.id, f.path, s.kind FROM symbols s JOIN files f ON f.id = s.file_id"
            )
            if _allowed(path, kind, kinds, path_glob, include_tests)
        }

    # 1. Dense retrieval.
    ids, mat = store.embeddings()
    sims: dict[int, float] = {}
    vector_rank: dict[int, int] = {}
    if len(ids):
        qv = embedder.embed_query(query)
        if qv.shape[0] != mat.shape[1]:
            raise LocusError(
                "Query embedding size does not match the index. "
                "Re-index with `locus index --rebuild`."
            )
        scores = mat @ qv
        if allowed is not None:
            mask = np.fromiter((i in allowed for i in ids), dtype=bool, count=len(ids))
            scores = np.where(mask, scores, -np.inf)
        n = min(CANDIDATES, len(ids))
        top = np.argpartition(-scores, n - 1)[:n]
        top = top[np.argsort(-scores[top])]
        for rank, idx in enumerate(top):
            if np.isfinite(scores[idx]):
                vector_rank[int(ids[idx])] = rank
        sims = {int(i): float(s) for i, s in zip(ids, scores) if np.isfinite(s)}

    # 2. Lexical retrieval (BM25 over names, docstrings, identifier sub-words).
    lexical_rank: dict[int, int] = {}
    match = _fts_query(query)
    if match:
        rows = store.fts_search(match, CANDIDATES * 2 if allowed is not None else CANDIDATES)
        rank = 0
        for sid, _ in rows:
            if allowed is not None and sid not in allowed:
                continue
            lexical_rank[sid] = rank
            rank += 1

    # 3. Exact-name candidates, even if neither retriever surfaced them.
    bare, dotted = exact_targets(query)
    by_name = store.lower_names()
    exact: set[int] = set()
    for target in bare:
        exact.update(by_name.get(target, []))
    dotted_ids: dict[int, str] = {}
    for target in dotted:
        for sid in by_name.get(target.rsplit(".", 1)[-1], []):
            dotted_ids[sid] = target
    if allowed is not None:
        exact &= allowed
        dotted_ids = {i: t for i, t in dotted_ids.items() if i in allowed}

    candidates = set(vector_rank) | set(lexical_rank) | exact | set(dotted_ids)
    syms = store.symbols_by_ids(list(candidates))

    hits: list[Hit] = []
    for sid in candidates:
        sym = syms.get(sid)
        if sym is None:
            continue
        reasons: list[str] = []
        score = 0.0
        if sid in vector_rank:
            score += 1.0 / (RRF_K + vector_rank[sid] + 1)
            reasons.append(f"semantic #{vector_rank[sid] + 1}")
        if sid in lexical_rank:
            score += 1.0 / (RRF_K + lexical_rank[sid] + 1)
            reasons.append(f"keyword #{lexical_rank[sid] + 1}")
        if sid in exact or (sid in dotted_ids and _qual_matches(sym.qualname, dotted_ids[sid])):
            score += EXACT_BOOST
            reasons.append("exact name")
        hits.append(Hit(sym, score, sims.get(sid, 0.0), vector_rank.get(sid),
                        lexical_rank.get(sid), reasons))

    hits.sort(key=lambda h: (-h.score, -h.similarity, h.symbol.path, h.symbol.start_line))
    return hits[:k]
