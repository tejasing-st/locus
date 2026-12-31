"""Extract functions, methods and classes from Python source with tree-sitter.

Each symbol carries the metadata the search layer needs: a qualified name,
location, signature, docstring, source text, and the names it calls (used to
build an approximate call graph).
"""

from __future__ import annotations

import ast
import inspect
import textwrap
from dataclasses import dataclass, field
from functools import lru_cache

import tree_sitter_python as tspython
from tree_sitter import Language, Node, Parser

_SCOPE_NODES = ("function_definition", "class_definition")


@dataclass
class Symbol:
    name: str
    qualname: str  # e.g. "PaymentService.retry_failed"
    kind: str  # "function" | "method" | "class"
    path: str  # repo-relative, forward slashes
    start_line: int  # 1-based, inclusive (includes decorators)
    end_line: int  # 1-based, inclusive
    signature: str
    docstring: str
    code: str
    calls: list[str] = field(default_factory=list)


@lru_cache(maxsize=1)
def _parser() -> Parser:
    return Parser(Language(tspython.language()))


def _text(node: Node) -> str:
    return node.text.decode("utf-8", errors="replace")


def _docstring(body: Node | None) -> str:
    """Return the docstring if the first statement of `body` is a string literal."""
    if body is None:
        return ""
    for child in body.named_children:
        if child.type == "comment":
            continue
        if child.type == "expression_statement" and child.named_children:
            expr = child.named_children[0]
            if expr.type == "string":
                raw = _text(expr)
                try:
                    value = ast.literal_eval(raw)
                except (ValueError, SyntaxError):
                    return raw.strip("\"' \n")
                if isinstance(value, bytes):
                    value = value.decode("utf-8", errors="replace")
                return _clean_doc(str(value))
        return ""
    return ""


def _clean_doc(doc: str) -> str:
    return inspect.cleandoc(doc)


def _source(node: Node) -> str:
    """Node text, dedented. Tree-sitter text starts mid-line for nested defs."""
    return textwrap.dedent(" " * node.start_point[1] + _text(node))


def _signature(node: Node) -> str:
    """Header line(s) of a def/class: everything before the body, minus the colon."""
    body = node.child_by_field_name("body")
    end = body.start_byte if body is not None else node.end_byte
    header = node.text[: end - node.start_byte].decode("utf-8", errors="replace")
    header = " ".join(header.split())
    return header.rstrip(":").rstrip()


def _callee_name(call: Node) -> str | None:
    fn = call.child_by_field_name("function")
    if fn is None:
        return None
    if fn.type == "identifier":
        return _text(fn)
    if fn.type == "attribute":
        attr = fn.child_by_field_name("attribute")
        return _text(attr) if attr is not None else None
    return None


def _collect_calls(body: Node | None) -> list[str]:
    """Names called directly in `body`, not descending into nested defs/classes."""
    if body is None:
        return []
    seen: dict[str, None] = {}
    stack = list(body.named_children)
    while stack:
        node = stack.pop()
        if node.type in _SCOPE_NODES:
            continue
        if node.type == "decorated_definition":
            continue
        if node.type == "call":
            name = _callee_name(node)
            if name:
                seen.setdefault(name, None)
        stack.extend(node.named_children)
    return sorted(seen)


def extract_symbols(source: bytes | str, path: str) -> list[Symbol]:
    """Parse `source` and return every function, method and class in it."""
    if isinstance(source, str):
        source = source.encode("utf-8")
    tree = _parser().parse(source)
    symbols: list[Symbol] = []

    def visit(node: Node, scope: list[str], in_class: bool) -> None:
        for child in node.named_children:
            outer = child  # node whose span we report (includes decorators)
            target = child
            if child.type == "decorated_definition":
                target = child.child_by_field_name("definition")
                if target is None:
                    continue
            if target.type not in _SCOPE_NODES:
                # Recurse into compound statements (if/try/with at module or
                # class level) so conditionally defined symbols are found.
                if target.type not in ("expression_statement", "comment"):
                    visit(target, scope, in_class)
                continue

            name_node = target.child_by_field_name("name")
            if name_node is None:
                continue
            name = _text(name_node)
            body = target.child_by_field_name("body")
            is_class = target.type == "class_definition"
            kind = "class" if is_class else ("method" if in_class else "function")
            qual = ".".join([*scope, name])
            symbols.append(
                Symbol(
                    name=name,
                    qualname=qual,
                    kind=kind,
                    path=path,
                    start_line=outer.start_point[0] + 1,
                    end_line=outer.end_point[0] + 1,
                    signature=_signature(target),
                    docstring=_docstring(body),
                    code=_source(outer),
                    calls=[] if is_class else _collect_calls(body),
                )
            )
            if body is not None:
                visit(body, [*scope, name], in_class=is_class)

    visit(tree.root_node, [], in_class=False)
    return symbols
