"""Dynamic SQL (PLAN.md §3.5).

- **Assembly.** String variables are followed across statements (``DECLARE @sql … = …``, ``SET @sql = …``,
  ``SET @sql += …``, ``SET @sql = @sql + …``). A value is a list of fragments: literal text, or ``None`` for
  anything not known statically (``QUOTENAME(@col)``, a parameter …).
- **Placeholders.** Unknown fragments become ``__dyn_<n>__`` before the text is parsed, so it stays
  syntactically valid. A placeholder in a column position gives a table-level ``dynamic_unresolved`` read of
  the sources in scope; in a table position, an unresolved dynamic object.
- **Literal scan.** Text that won't parse is scanned for catalog table / column names (``literal_mentions``).
- Resolved references carry ``via: dynamic`` (weight 0.3 in the graph) and the program is ``needs_review``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from sqlglot import exp

PLACEHOLDER = re.compile(r"__dyn_\d+__", re.IGNORECASE)

Fragments = list[str | None]


def is_placeholder(name: str) -> bool:
    return bool(PLACEHOLDER.fullmatch(name))


def string_fragments(node: exp.Expression | None, variables: dict) -> Fragments | None:
    """Fragments of a string-valued expression, or None when it isn't string-like at all."""
    if node is None:
        return None
    if isinstance(node, exp.Paren):
        return string_fragments(node.this, variables)
    if isinstance(node, (exp.Add, exp.DPipe)):
        left = string_fragments(node.this, variables)
        right = string_fragments(node.expression, variables)
        if left is None and right is None:
            return None
        return (left if left is not None else [None]) + (right if right is not None else [None])
    if isinstance(node, (exp.Concat, exp.ConcatWs)) or (isinstance(node, exp.Anonymous) and node.name.upper() == "CONCAT"):
        out: Fragments = []
        for a in node.expressions:
            out += string_fragments(a, variables) or [None]
        return out
    if isinstance(node, exp.National) or (isinstance(node, exp.Literal) and node.is_string):
        return [node.this]
    if isinstance(node, exp.Parameter):
        var = variables.get("@" + node.name.lower())
        return list(var.fragments) if var is not None and var.fragments is not None else [None]
    if isinstance(node, (exp.Cast, exp.TryCast)) and node.this is not None:
        return string_fragments(node.this, variables)
    return [None]


def assemble(fragments: Fragments) -> tuple[str, int]:
    """Join fragments, numbering unknown parts ``__dyn_1__``… Returns (text, placeholder count)."""
    out, n = [], 0
    for f in fragments:
        if f is None:
            n += 1
            out.append(f" __dyn_{n}__ ")
        else:
            out.append(f)
    return "".join(out), n


def parse_param_declarations(decl: str) -> dict[str, str]:
    """``N'@p NVARCHAR(100), @q INT OUTPUT'`` → ``{'@p': 'nvarchar(100)', '@q': 'int'}``."""
    out = {}
    for part in re.split(r",(?![^()]*\))", decl):
        m = re.match(r"\s*(@\w+)\s+(?:AS\s+)?([^\s].*?)(?:\s+(?:OUT|OUTPUT|READONLY))?\s*$", part, re.IGNORECASE)
        if m:
            out[m.group(1).lower()] = re.sub(r"\s*,\s*", ",", m.group(2)).lower()
    return out


@dataclass
class DynamicSql:
    line: int | None
    kind: str                           # sp_executesql | exec_string | exec_variable_proc
    text: str | None = None             # assembled text (placeholders included), None if nothing known
    placeholders: int = 0
    parsed: bool = False
    literal_mentions: list[str] = field(default_factory=list)
    unresolved_objects: list[str] = field(default_factory=list)


def literal_mentions(text: str, catalog) -> list[str]:
    """Catalog tables / columns whose names appear as words in ``text`` (fallback when it won't parse)."""
    words = {w.lower() for w in re.findall(r"[A-Za-z_][\w$#@]*", text)}
    found = []
    for t in catalog.tables.values():
        if t.name.name in words:
            found.append(t.id)
            found += [f"column:{t.name.canonical}.{c}" for c in t.columns if c in words]
    return sorted(set(found))
