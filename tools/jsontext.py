"""JSON as written: numbers keep their raw token text and objects keep their key order.

Shared by tools/compare_records.py (goldens) and tools/compare_replication.py (P4). `parse` reads a JSON text so that
5 and 5.0, 0.1 and 0.10000000000000001, NaN and null all stay distinct; `dumps` writes the exact text json.dumps
would have written for the original values (default separators, ensure_ascii), compact or with an indent.
"""
from __future__ import annotations

import json
from typing import Any, List, Optional, Tuple

INDENTS = (None, 1, 2, 4)


class Num:
    """A JSON number or NaN/Infinity constant, kept as its raw token text."""
    __slots__ = ("text",)

    def __init__(self, text: str) -> None:
        self.text = text

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Num) and other.text == self.text

    def __hash__(self) -> int:
        return hash(self.text)

    def __repr__(self) -> str:
        return self.text


class Obj(list):
    """A JSON object as an ordered list of (key, value) pairs."""


def parse(text: str) -> Any:
    return json.loads(text, object_pairs_hook=Obj, parse_int=Num, parse_float=Num, parse_constant=Num)


def dumps(node: Any, indent: Optional[int] = None, level: int = 0) -> str:
    """The text json.dumps(node, indent=indent) writes, with every number as its original token."""
    if isinstance(node, Num):
        return node.text
    if isinstance(node, Obj):
        if not node:
            return "{}"
        return _join("{", "}", [json.dumps(k) + ": " + dumps(v, indent, level + 1) for k, v in node], indent, level)
    if isinstance(node, list):
        if not node:
            return "[]"
        return _join("[", "]", [dumps(v, indent, level + 1) for v in node], indent, level)
    return json.dumps(node)


def _join(open_: str, close: str, items: List[str], indent: Optional[int], level: int) -> str:
    if indent is None:
        return open_ + ", ".join(items) + close
    pad = "\n" + " " * (indent * (level + 1))
    return open_ + pad + ("," + pad).join(items) + "\n" + " " * (indent * level) + close


def document_layout(text: str) -> Tuple[Any, Optional[int], str]:
    """(value, indent, trailing) of a one-document .json text that json.dumps wrote; ValueError if none reproduces it."""
    value = parse(text)
    for indent in INDENTS:
        body = dumps(value, indent)
        for trailing in ("\n", ""):
            if text == body + trailing:
                return value, indent, trailing
    raise ValueError("not reproducible as json.dumps (compact or indent 1, 2, 4)")


def rows_from_text(text: str, name: str, document: bool) -> Tuple[List[Any], List[str]]:
    """(rows, format problems). A row whose re-serialisation differs from its text is a format problem."""
    if document:
        try:
            value, _, _ = document_layout(text)
            return [value], []
        except ValueError as e:
            return [parse(text)], [f"{name}: {e}"]
    rows, bad = [], []
    for i, line in enumerate(text.splitlines()):
        if not line.strip():
            continue
        row = parse(line)
        if dumps(row) != line:
            bad.append(f"{name}: line {i + 1} not reproducible as json.dumps")
        rows.append(row)
    return rows, bad
