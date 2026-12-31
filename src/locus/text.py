"""Text helpers shared by indexing and ranking."""

from __future__ import annotations

import re

_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_CAMEL = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+\d*|[A-Z]+\d*|\d+")

STOPWORDS = frozenset(
    """a an and are as at be by can do does for from how i in is it of on or
    the this that to we what when where which who why with where's our my you
    your code function method class find show me get""".split()
)


def split_identifier(ident: str) -> list[str]:
    """`retryFailedPayment_v2` -> ['retry', 'failed', 'payment', 'v2']."""
    parts: list[str] = []
    for chunk in ident.split("_"):
        parts.extend(m.group(0).lower() for m in _CAMEL.finditer(chunk))
    return [p for p in parts if p]


def identifiers(text: str) -> list[str]:
    return _IDENT.findall(text)


def searchable_terms(text: str) -> str:
    """Expand identifiers into their sub-words so FTS can match natural language.

    "def retry_failed(invoice)" -> "def retry_failed retry failed invoice"
    """
    out: list[str] = []
    for ident in identifiers(text):
        out.append(ident.lower())
        sub = split_identifier(ident)
        if len(sub) > 1:
            out.extend(sub)
    return " ".join(out)


def query_terms(query: str) -> list[str]:
    """Meaningful lowercase terms from a natural-language or identifier query."""
    terms: list[str] = []
    for ident in identifiers(query):
        low = ident.lower()
        if low not in STOPWORDS and len(low) > 1:
            terms.append(low)
        sub = split_identifier(ident)
        if len(sub) > 1:
            terms.extend(t for t in sub if t not in STOPWORDS and len(t) > 1)
    # de-duplicate, keep order
    return list(dict.fromkeys(terms))
