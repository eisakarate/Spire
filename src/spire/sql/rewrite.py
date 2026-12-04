"""Pre-parse normalizations for sqlglot gaps (PLAN.md §3.2 / §6).

Spire resolves names itself (``lineage.py`` over ``symbols.py``) rather than through sqlglot's ``qualify()``,
so synonyms, TVF calls, locals and ``inserted``/``deleted`` are mapped to sources there. What remains here
are text fixes for statements sqlglot mis-parses. Every fix **blanks** the removed span with spaces (keeping
newlines), so character offsets and line numbers of everything else are unchanged.

- ``OUTPUT … INTO target [(cols)]``: sqlglot mangles the target and drops the rest of the statement
  (including ``WHERE``). The ``INTO`` part is removed and returned as ``OutputInto``.
- ``DELETE FROM alias FROM …``: sqlglot drops the second ``FROM``; becomes ``DELETE alias FROM …``.
- ``UPDATE(col)`` in a trigger ``IF`` condition: replaced by ``1=1``; the column is returned.
"""

from __future__ import annotations

from dataclasses import dataclass

from spire.sql.identifiers import ObjectName
from spire.sql.lexer import Tok, read_name, skip_parens, try_lex


def _blank(text: str, a: int, b: int, fill: str = "") -> str:
    """Replace text[a:b] by ``fill`` padded with spaces, preserving newlines."""
    span = text[a:b]
    pad = "".join("\n" if ch == "\n" else " " for ch in span[len(fill):])
    return text[:a] + fill + pad + text[b:]


@dataclass(frozen=True)
class OutputInto:
    target: ObjectName | str            # ObjectName, or '#t' / '@t'
    columns: tuple[str, ...]            # explicit column list (lower), empty = positional
    line: int                           # line in the given text


def _depth0(toks: list[Tok]):
    depth = 0
    for i, t in enumerate(toks):
        if t.type == "L_PAREN":
            depth += 1
        elif t.type == "R_PAREN":
            depth -= 1
        yield i, t, depth


def extract_output_into(text: str) -> tuple[str, OutputInto | None]:
    toks, err = try_lex(text)
    if err or not toks or not toks[0].kw("INSERT", "UPDATE", "DELETE", "MERGE", "WITH"):
        return text, None
    out_i = next((i for i, t, d in _depth0(toks) if d == 0 and t.kw("OUTPUT")), None)
    if out_i is None:
        return text, None
    into_i = next((i for i, t, d in _depth0(toks) if i > out_i and d == 0 and t.kw("INTO")), None)
    if into_i is None:
        return text, None
    target, j = read_name(toks, into_i + 1)
    if target is None:
        return text, None
    cols: tuple[str, ...] = ()
    end = toks[j - 1].end + 1
    if j < len(toks) and toks[j].type == "L_PAREN":
        close = skip_parens(toks, j)
        cols = tuple(t.text.lower() for t in toks[j + 1 : close - 1] if t.type in ("VAR", "IDENTIFIER"))
        end = toks[close - 1].end + 1
    return _blank(text, toks[into_i].start, end), OutputInto(target, cols, toks[into_i].line)


def fix_delete_from_from(text: str) -> str:
    """``DELETE FROM o FROM dbo.Orders o`` → ``DELETE      o FROM dbo.Orders o``."""
    toks, err = try_lex(text)
    if err or len(toks) < 4 or not toks[0].kw("DELETE") or not toks[1].kw("FROM"):
        return text
    _, j = read_name(toks, 2)
    if j < len(toks) and toks[j].kw("FROM"):
        return _blank(text, toks[1].start, toks[1].end + 1)
    return text


def extract_update_checks(text: str) -> tuple[str, list[tuple[str, int]]]:
    """Replace ``UPDATE(col)`` by ``1=1``; returns the text and ``[(column, line), …]``."""
    toks, err = try_lex(text)
    if err:
        return text, []
    found: list[tuple[str, int]] = []
    spans = []
    for i, t in enumerate(toks):
        if t.kw("UPDATE") and i + 3 < len(toks) and toks[i + 1].type == "L_PAREN" and toks[i + 3].type == "R_PAREN":
            found.append((toks[i + 2].text.lower(), t.line))
            spans.append((t.start, toks[i + 3].end + 1))
    for a, b in reversed(spans):
        text = _blank(text, a, b, "1=1")
    return text, found


def normalize_statement(text: str) -> tuple[str, OutputInto | None]:
    text = fix_delete_from_from(text)
    return extract_output_into(text)
