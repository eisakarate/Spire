"""SQL embedded in application code (PLAN.md §10.1).

A SQL template is a list of ``Piece``s: literal text with the source line it starts on, or a *hole* (an
interpolation, an unknown variable). ``normalize`` turns it into T-SQL that sqlglot can parse:

- **Value positions** — holes, and driver placeholders in the literal text (``?``, ``%s``, ``%(n)s``,
  ``:name``, ``{0}``) — become parameters ``@__p0``, ``@__p1``… They have no declared type, so they never
  cause a false ``literal_type_conflict``.
- **Name positions** (a hole after ``FROM`` / ``JOIN`` / ``INTO`` / ``UPDATE`` / ``EXEC`` / ``.``) become
  ``__dyn_<n>__``: the query is ``dynamic_unresolved``, ``needs_review``, and its refs are heuristic (0.5).
- ODBC call escapes ``{CALL dbo.p(?, ?)}`` are rewritten to ``EXEC dbo.p @__p0, @__p1``.
- **Line mapping**: each SQL line maps to a source line (literal start line + newline offset). When the next
  piece starts on a later source line (implicit concatenation, ``+``), a newline is inserted between pieces
  (outside SQL quotes) so lines stay distinct.

The normalized text goes through ``Analyzer.analyze_text`` — the same resolver as Batch 1 — so aliases, CTEs
and synonyms bind exactly as in T-SQL. Text that will not parse falls back to the literal-mention scan of
``dynamic_sql.py`` (heuristic refs).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from spire.code.models import SQL_REF_PREFIXES, AppRef
from spire.sql.dynamic_sql import literal_mentions
from spire.sql.identifiers import ObjectName
from spire.sql.lineage import Analyzer, Comparison, StatementLineage
from spire.sql.symbols import ProgramContext

APP_PROGRAM = ObjectName("__app__")
VALUE_STYLES = ("qmark", "format", "named", "dotnet")
_NAME_CONTEXT = re.compile(r"(?:\b(?:FROM|JOIN|INTO|UPDATE|TABLE|EXEC|EXECUTE|APPLY|USING|MERGE)|\.)\s*$",
                           re.IGNORECASE)
_ODBC_CALL = re.compile(r"^\s*\{\s*(?:\?\s*=\s*)?CALL\s+([\w.\[\]\"]+)\s*(?:\((.*)\))?\s*\}\s*;?\s*$",
                        re.IGNORECASE | re.DOTALL)
_FORMAT = re.compile(r"%\((\w+)\)s|%[sdf]")
_NAMED = re.compile(r":([A-Za-z_]\w*)")
_DOTNET = re.compile(r"\{\d+\}")
_EXEC = re.compile(r"\bEXEC(?:UTE)?\s+(?:@\w+\s*=\s*)?([\w.\[\]\"]+)(.*)$", re.IGNORECASE | re.DOTALL)


@dataclass(frozen=True)
class Piece:
    text: str | None                # None → hole
    line: int                       # source line the piece starts on
    label: str = ""                 # hole: the source expression

    @property
    def is_hole(self) -> bool:
        return self.text is None


def literal_text(pieces: list[Piece]) -> str | None:
    """The joined text when every piece is literal (proc names, ``{CALL}`` detection)."""
    if any(p.is_hole for p in pieces):
        return None
    return "".join(p.text or "" for p in pieces)


@dataclass
class Normalized:
    sql: str
    line_map: list[int]             # sql line (1-based index - 1) → source line
    value_holes: int = 0
    name_holes: int = 0
    quoted_holes: int = 0

    def source_line(self, n: int | None) -> int | None:
        if not n:
            return None
        return self.line_map[min(n, len(self.line_map)) - 1]


class _Out:
    def __init__(self, line: int) -> None:
        self.parts: list[str] = []
        self.line_map = [line]
        self.src_line = line
        self.quote: str | None = None
        self.values = 0
        self.names = 0
        self.quoted = 0

    def tail(self, n: int = 40) -> str:
        return "".join(self.parts[-n:])

    def emit(self, s: str) -> None:
        for ch in s:
            self.parts.append(ch)
            if ch == "\n":
                self.src_line += 1
                self.line_map.append(self.src_line)

    def newline_to(self, line: int) -> None:
        self.parts.append("\n")
        self.src_line = line
        self.line_map.append(line)

    def param(self) -> None:
        self.parts.append(f"@__p{self.values}")
        self.values += 1


def _literal(out: _Out, text: str, styles: tuple[str, ...]) -> None:
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if out.quote is not None:
            out.emit(ch)
            if ch == out.quote:
                if out.quote == "'" and i + 1 < n and text[i + 1] == "'":
                    out.emit("'")
                    i += 1
                else:
                    out.quote = None
            i += 1
            continue
        if ch in "'\"[":
            out.quote = "]" if ch == "[" else ch
            out.emit(ch)
            i += 1
            continue
        prev = text[i - 1] if i else (out.parts[-1] if out.parts else " ")
        if ch == "?" and "qmark" in styles:
            out.param()
            i += 1
            continue
        if ch == "%" and "format" in styles:
            if text.startswith("%%", i):
                out.emit("%")
                i += 2
                continue
            m = _FORMAT.match(text, i)
            if m:
                out.param()
                i = m.end()
                continue
        if ch == ":" and "named" in styles and not (prev.isalnum() or prev in "_:"):
            m = _NAMED.match(text, i)
            if m:
                out.param()
                i = m.end()
                continue
        if ch == "{" and "dotnet" in styles:
            m = _DOTNET.match(text, i)
            if m:
                out.param()
                i = m.end()
                continue
        out.emit(ch)
        i += 1


def rewrite_odbc_call(pieces: list[Piece]) -> list[Piece]:
    text = literal_text(pieces)
    if text is None or not pieces:
        return pieces
    m = _ODBC_CALL.match(text)
    if not m:
        return pieces
    args = (m.group(2) or "").strip()
    return [Piece(f"EXEC {m.group(1)}" + (f" {args}" if args else ""), pieces[0].line)]


def normalize(pieces: list[Piece], styles: tuple[str, ...] = ()) -> Normalized:
    if not pieces:
        return Normalized("", [1])
    out = _Out(pieces[0].line)
    for k, p in enumerate(pieces):
        if k and p.line > out.src_line and out.quote is None and out.parts and out.parts[-1] != "\n":
            out.newline_to(p.line)
        if not p.is_hole:
            _literal(out, p.text or "", styles)
            continue
        if out.quote is not None:              # inside a SQL string literal: part of the literal's value
            out.quoted += 1
            continue
        nxt = next((q.text for q in pieces[k + 1:] if not q.is_hole), "") or ""
        if _NAME_CONTEXT.search(out.tail()) or nxt.startswith("."):
            out.names += 1
            out.parts.append(f"__dyn_{out.names}__")
        else:
            out.param()
    return Normalized("".join(out.parts), out.line_map, out.values, out.names, out.quoted)


@dataclass
class EmbeddedQuery:
    api: str
    sql: str
    line: int
    end_line: int
    statements: list[StatementLineage] = field(default_factory=list)
    value_holes: int = 0
    name_holes: int = 0
    parsed: bool = True
    mentions: list[str] = field(default_factory=list)
    flags: set[str] = field(default_factory=set)

    @property
    def confidence_source(self) -> str:
        return "embedded_sql" if self.parsed and not self.name_holes else "heuristic"

    @property
    def select_star(self) -> bool:
        return any(c.wildcard for st in self.statements for c in (st.result_set or []))

    @property
    def comparisons(self) -> list[Comparison]:
        return [c for st in self.statements for c in st.comparisons]

    @property
    def unresolved(self) -> list[str]:
        return [u for st in self.statements for u in st.unresolved if "__dyn_" not in u]


def analyze_embedded(analyzer: Analyzer, pieces: list[Piece], *, api: str,
                     styles: tuple[str, ...] = ()) -> EmbeddedQuery | None:
    pieces = rewrite_odbc_call(pieces)
    norm = normalize(pieces, styles)
    if not norm.sql.strip():
        return None
    ctx = ProgramContext(program=APP_PROGRAM, dynamic=norm.name_holes > 0)
    sts = analyzer.analyze_text(norm.sql, ctx, norm.source_line)
    q = EmbeddedQuery(api, norm.sql, norm.line_map[0], norm.line_map[-1], sts, norm.value_holes, norm.name_holes)
    q.parsed = bool(sts) and all(st.parsed for st in sts)
    if not q.parsed:
        q.mentions = literal_mentions(norm.sql, analyzer.cat)
        q.flags |= {"needs_review", "embedded_sql_unparsed"}
    if norm.name_holes:
        q.flags |= {"dynamic_unresolved", "needs_review"}
    if norm.quoted_holes:
        q.flags.add("needs_review")
    if q.select_star:
        q.flags.add("select_star")
    return q


def exec_args(text: str) -> tuple[int | None, set[str], set[str]]:
    """``EXEC p @A = 1, @B = @x OUTPUT`` → (positional count | None, named params, output params)."""
    m = _EXEC.search(text)
    if not m:
        return 0, set(), set()
    args, depth, quote, buf = [], 0, None, []
    for ch in m.group(2):
        if quote:
            buf.append(ch)
            if ch == quote:
                quote = None
        elif ch in "'\"":
            quote = ch
            buf.append(ch)
        elif ch == "(":
            depth += 1
            buf.append(ch)
        elif ch == ")":
            depth -= 1
            buf.append(ch)
        elif ch == "," and depth == 0:
            args.append("".join(buf))
            buf = []
        elif ch == ";" and depth == 0:
            break
        else:
            buf.append(ch)
    args.append("".join(buf))
    args = [a.strip() for a in args if a.strip()]
    named, outputs, positional = set(), set(), 0
    for a in args:
        nm = re.match(r"(@\w+)\s*=", a)
        if nm:
            named.add(nm.group(1).lower())
        else:
            positional += 1
        if re.search(r"\bOUT(?:PUT)?\s*$", a, re.IGNORECASE) and nm:
            outputs.add(nm.group(1).lower())
    return (None if named and not positional else positional), named, outputs


def _keep(ref: str) -> bool:
    return ref.startswith(SQL_REF_PREFIXES) and "__dyn_" not in ref and "__local__" not in ref


def query_refs(q: EmbeddedQuery, target: str) -> list[AppRef]:
    """``app_reads`` / ``app_writes`` / ``app_calls_proc`` from one embedded query."""
    conf, out = q.confidence_source, []
    for st in q.statements:
        for ref, use in st.reads.items():
            if _keep(ref):
                out.append(AppRef("app_reads", ref, target, conf, q.api, set(use.lines)))
        for ref, use in st.object_reads.items():
            if _keep(ref):
                out.append(AppRef("app_reads", ref, target, conf, q.api, set(use.lines)))
        for ref, w in st.writes.items():
            if _keep(ref):
                out.append(AppRef("app_writes", ref, target, conf, q.api, set(w.lines), {"op": set(w.ops)}))
        for call in st.calls:
            if call.callee_id and call.callee_id.startswith("proc:") and not call.dynamic:
                positional, named, outputs = exec_args(st.text)
                outputs |= {k.lower() for k in call.output_bindings}
                outputs |= {a.param for a in call.args if a.output and a.param}
                out.append(AppRef("app_calls_proc", call.callee_id, target, conf, q.api,
                                  {call.line} if call.line else {q.line},
                                  {"param_bindings": named, "positional_args": positional,
                                   "output_params": outputs}))
        for udf in st.invokes:
            if _keep(udf.func_id):
                out.append(AppRef("app_reads", udf.func_id, target, conf, q.api,
                                  {udf.line} if udf.line else {q.line}))
    if not q.parsed:
        lines = set(range(q.line, q.end_line + 1))
        out += [AppRef("app_reads", m, target, "heuristic", q.api, set(lines)) for m in q.mentions if _keep(m)]
    return out


__all__ = ["APP_PROGRAM", "VALUE_STYLES", "EmbeddedQuery", "Normalized", "Piece", "analyze_embedded", "exec_args",
           "literal_text", "normalize", "query_refs", "rewrite_odbc_call"]
