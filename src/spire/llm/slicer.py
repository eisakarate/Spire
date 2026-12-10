"""AST-guided snippet slicer (PLAN.md §9.4).

When a candidate definition is estimated above ``budget.candidate_tokens``, only the lines that matter for the
event are sent to the model, with their **original line numbers**. The inputs are the statement spans that
lineage already produced (``StatementLineage.line`` / ``end_line``, file-absolute), their resolved refs, and
the program's symbol table.

Keep set (merged line ranges):

1. header: ``CREATE …`` up to the first statement (parameter list, ``AS``, ``BEGIN``);
2. every ``DECLARE`` and every ``CREATE TABLE #…``;
3. target statements: a resolved ref, read, write or derivation reaching a target id (aliases, synonyms and
   CTE names are already resolved to canonical ids);
4. transitive statements: statements that write a local relation whose columns derive from a target, and
   statements that use a variable whose value derives from a target (or from such a local);
5. CTE chains: a ``WITH …`` statement is one span, so the whole chain is kept;
6. ``context_lines`` around each kept statement;
7. the ``BEGIN TRY`` / ``BEGIN CATCH`` line enclosing a kept statement.

Gaps render as ``-- … lines N–M omitted (k statements, none reference <target>) …``.

Degradation ladder until the slice fits: context ±N → ±5 → 0; drop DECLAREs unrelated to the target
lineage; collapse long ``IN (…)`` / ``VALUES`` lists; finally keep only as many target statements as fit
(those on ``priority_lines`` first, then the earliest) and set ``context_truncated``.

The result is deterministic: the same inputs give byte-identical text.

**Application candidates** (§10.5, ``slice_app``) use the scanner's ``CodeStatement`` spans instead of
lineage. Always kept: the node's own header (attributes / decorators and the signature), nested class /
method / function signatures, ``using`` / ``import`` lines of data-access libraries, mapped property
declarations, and data-access lines (``SqlParameter``, ``Parameters.Add``, ``DynamicParameters``,
``CommandType``, ``cursor.execute``, ``callproc`` …); plus every statement whose refs reach a target, with
``context_lines`` around it. Ladder: context ±N → ±5 → 0; drop mappings and data-access lines unrelated to
the target; finally keep only as many target statements as fit (``context_truncated``). Gap markers use the
language's comment (``//`` or ``#``).
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from spire.llm.budget import estimate_tokens

_TRY = re.compile(r"^\s*BEGIN\s+(TRY|CATCH)\b", re.I)
_LIST = re.compile(r"(\bIN\s*\(|\bVALUES\s*)(\([^;]{120,}\)|[^;]{120,})", re.I)


@dataclass
class SliceResult:
    text: str                                   # numbered lines (and elision markers)
    kept: list[tuple[int, int]]                 # kept line ranges (file-absolute, inclusive)
    sliced: bool
    truncated: bool
    tokens: int
    context_lines: int
    omitted: list[tuple[int, int, int]] = field(default_factory=list)   # (first, last, statements)
    ladder: list[str] = field(default_factory=list)

    @property
    def sha(self) -> str:
        return hashlib.sha256(self.text.encode()).hexdigest()[:16]


def number_lines(lines: Mapping[int, str], keep: Iterable[int] | None = None) -> str:
    nums = sorted(lines) if keep is None else sorted(set(keep))
    return "\n".join(f"{n:>5}: {lines[n]}" for n in nums)


def _merge(lines: Iterable[int]) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for n in sorted(set(lines)):
        if out and n == out[-1][1] + 1:
            out[-1] = (out[-1][0], n)
        else:
            out.append((n, n))
    return out


def _span(st: Any) -> tuple[int, int] | None:
    if st.line is None:
        return None
    return st.line, st.end_line if st.end_line is not None else st.line


def _touches(st: Any, targets: set[str]) -> bool:
    if any(r.binds_to & targets for r in st.refs):
        return True
    if targets & set(st.reads) or targets & set(st.object_reads) or targets & set(st.writes):
        return True
    if any(w.derives & targets for w in st.writes.values()):
        return True
    if any(set(d) & targets for d in st.local_writes.values()):
        return True
    return any(c.left.refs & targets or c.right.refs & targets for c in st.comparisons)


def _is_declaration(st: Any) -> bool:
    k = (st.kind or "").upper()
    return k == "DECLARE" or (k == "CREATE" and "#" in st.text.split("(", 1)[0])


def _declared_names(st: Any) -> set[str]:
    return {m.lower() for m in re.findall(r"[@#]{1,2}\w+", st.text.split("=", 1)[0])}


def slice_definition(definition: str, start_line: int, statements: list[Any], targets: Iterable[str], *,
                     variables: Mapping[str, Any] | None = None, budget_tokens: int = 4500, context_lines: int = 15,
                     chars_per_token: float = 3.0, priority_lines: Iterable[int] = (),
                     target_label: str = "the target", force: bool = False) -> SliceResult:
    """Slice ``definition`` (whose first line is file line ``start_line``) for the given target ids."""
    raw = definition.split("\n")
    lines = {start_line + i: t for i, t in enumerate(raw)}
    last = start_line + len(raw) - 1
    full = number_lines(lines)
    full_tokens = estimate_tokens(full, chars_per_token)
    if full_tokens <= budget_tokens and not force:
        return SliceResult(full, [(start_line, last)], False, False, full_tokens, context_lines)

    tgt = set(targets)
    stmts = [(s, sp) for s in statements if (sp := _span(s)) and start_line <= sp[0] <= last]
    # 4. transitive: locals whose columns derive from a target, then variables deriving from either
    local_keys: set[str] = set()
    changed = True
    while changed:
        changed = False
        for s, _ in stmts:
            for key, derives in s.local_writes.items():
                if key not in local_keys and set(derives) & (tgt | local_keys):
                    local_keys.add(key)
                    changed = True
    local_names = {k.rsplit(".", 2)[-2].lower() for k in local_keys if k.count(".") >= 2}
    reach = tgt | local_keys
    var_names = {name.lower() for name, v in (variables or {}).items() if set(getattr(v, "derives", ()) or ()) & reach}
    var_re = re.compile("|".join(re.escape(v) + r"\b" for v in sorted(var_names)), re.I) if var_names else None

    target_spans: list[tuple[int, int]] = []
    decl_spans: list[tuple[tuple[int, int], bool]] = []        # (span, related to the target lineage)
    for s, sp in stmts:
        if _is_declaration(s):
            names = _declared_names(s)
            decl_spans.append((sp, bool(names & (var_names | local_names))))
            continue
        if _touches(s, reach) or (var_re is not None and var_re.search(s.text)):
            target_spans.append(sp)
    first_stmt = min((sp[0] for _, sp in stmts), default=last + 1)
    header = set(range(start_line, min(first_stmt, last + 1)))
    if not header:
        header = {start_line}
    stmt_starts = sorted(sp[0] for _, sp in stmts)

    def try_lines(spans: list[tuple[int, int]]) -> set[int]:
        out: set[int] = set()
        for a, _ in spans:
            for n in range(a - 1, start_line - 1, -1):
                if _TRY.match(lines[n]):
                    out.add(n)
                    break
        return out

    priority = set(priority_lines)

    def build(ctx: int, keep_unrelated_decls: bool, collapse: bool, spans: list[tuple[int, int]]) -> SliceResult:
        keep = set(header)
        for sp, related in decl_spans:
            if keep_unrelated_decls or related:
                keep.update(range(sp[0], sp[1] + 1))
        for a, b in spans:
            keep.update(range(max(start_line, a - ctx), min(last, b + ctx) + 1))
        keep |= try_lines(spans)
        kept = _merge(keep)
        parts: list[str] = []
        omitted: list[tuple[int, int, int]] = []
        prev = start_line - 1
        for a, b in kept:
            if a > prev + 1:
                k = sum(1 for n in stmt_starts if prev < n < a)
                omitted.append((prev + 1, a - 1, k))
                parts.append(f"-- … lines {prev + 1}–{a - 1} omitted ({k} statements, none reference {target_label}) …")
            for n in range(a, b + 1):
                text = lines[n]
                if collapse:
                    text = _LIST.sub(lambda m: m.group(1) + "(…)", text)
                parts.append(f"{n:>5}: {text}")
            prev = b
        if prev < last:
            k = sum(1 for n in stmt_starts if n > prev)
            omitted.append((prev + 1, last, k))
            parts.append(f"-- … lines {prev + 1}–{last} omitted ({k} statements, none reference {target_label}) …")
        text = "\n".join(parts)
        return SliceResult(text, kept, True, False, estimate_tokens(text, chars_per_token), ctx, omitted)

    ladder = []
    res = None
    for ctx in dict.fromkeys([context_lines, min(5, context_lines), 0]):
        res = build(ctx, True, False, target_spans)
        ladder.append(f"context ±{ctx}")
        if res.tokens <= budget_tokens:
            res.ladder = ladder
            return res
    ladder.append("dropped unrelated DECLAREs")
    res = build(0, False, False, target_spans)
    if res.tokens <= budget_tokens:
        res.ladder = ladder
        return res
    ladder.append("collapsed long lists")
    res = build(0, False, True, target_spans)
    if res.tokens <= budget_tokens:
        res.ladder = ladder
        return res
    # hard truncation: priority statements first, then the earliest
    ladder.append("truncated target statements")
    ordered = sorted(target_spans, key=lambda sp: (not any(sp[0] <= n <= sp[1] for n in priority), sp[0]))
    chosen: list[tuple[int, int]] = []
    best = build(0, False, True, [])
    for sp in ordered:
        trial = build(0, False, True, sorted([*chosen, sp]))
        if trial.tokens <= budget_tokens:
            chosen.append(sp)
            best = trial
    best.truncated = True
    best.ladder = ladder
    return best


def slice_program(model: Any, program_id: str, targets: Iterable[str], *, budget_tokens: int, context_lines: int,
                  chars_per_token: float, priority_lines: Iterable[int] = (), target_label: str = "the target",
                  force: bool = False) -> SliceResult:
    """Slice a Batch 1 program using its catalog definition and lineage."""
    info = model.catalog.programs[program_id.split(":", 1)[1]]
    pl = model.programs.get(program_id)
    return slice_definition(info.definition, info.start_line, pl.statements if pl else [], targets,
                            variables=pl.variables if pl else None, budget_tokens=budget_tokens,
                            context_lines=context_lines, chars_per_token=chars_per_token,
                            priority_lines=priority_lines, target_label=target_label, force=force)


_ATTR = re.compile(r"^\s*(\[|@)")
_SIG_CS = re.compile(r"^\s*(?:\[[^\]]*\]\s*)*(?:(?:public|private|protected|internal|static|async|override|virtual|"
                     r"sealed|partial|abstract|readonly|new)\s+)+[\w<>\[\],.?\s]*?\b(?:class|record|struct|interface)?\s*"
                     r"\w+\s*(?:<[^>]*>)?\s*\(|^\s*(?:(?:public|private|protected|internal|static|sealed|partial|"
                     r"abstract)\s+)*(?:class|record|struct|interface)\s+\w+")
_SIG_PY = re.compile(r"^\s*(?:async\s+)?def\s+\w+|^\s*class\s+\w+")
_IMPORT = re.compile(r"^\s*(?:using\s+(?:System\.Data|Microsoft\.Data|Microsoft\.EntityFrameworkCore|Dapper|"
                     r"System\.ComponentModel\.DataAnnotations)|(?:import|from)\s+(?:sqlalchemy|sqlmodel|django|pyodbc|"
                     r"pymssql|psycopg2?|sqlite3|aioodbc)\b)")
_DATA_API = re.compile(r"SqlParameter|Parameters\.Add|DynamicParameters|\.Add\(\s*\"@|CommandType|\.execute(?:many)?\(|"
                       r"callproc|exec_driver_sql|ExecuteSql|FromSql|SqlQuery|\bQuery\w*(?:Async)?\(|Execute\w*Async\(")


def _range(a: int, b: int) -> str:
    return f"line {a}" if a == b else f"lines {a}–{b}"


def slice_app(node: Any, targets: Iterable[str], *, budget_tokens: int = 4500, context_lines: int = 15,
              chars_per_token: float = 3.0, priority_lines: Iterable[int] = (), target_label: str = "the target",
              force: bool = False, statements: Iterable[Any] | None = None) -> SliceResult:
    """Slice an application node (``code.models.AppNode``: ``definition``, ``start_line``, ``statements``,
    ``language``) for the given SQL target ids. ``statements`` overrides the node's own (a class or module
    passes its members' statements too)."""
    raw = (node.definition or "").split("\n")
    start_line = node.start_line
    lines = {start_line + i: t for i, t in enumerate(raw)}
    last = start_line + len(raw) - 1
    full = number_lines(lines)
    full_tokens = estimate_tokens(full, chars_per_token)
    if full_tokens <= budget_tokens and not force:
        return SliceResult(full, [(start_line, last)], False, False, full_tokens, context_lines)

    comment = "#" if node.language == "python" else "//"
    sig = _SIG_PY if node.language == "python" else _SIG_CS
    tgt = set(targets)
    header: set[int] = set()
    for n in range(start_line, last + 1):
        header.add(n)
        if not _ATTR.match(lines[n]):
            if n < last and lines[n + 1].strip() in ("{", ":"):
                header.add(n + 1)
            break
    structural = {n for n in lines if n not in header and (sig.match(lines[n]) or _IMPORT.match(lines[n]))}
    for n in sorted(structural):            # attributes / decorators directly above a nested signature
        k = n - 1
        while k >= start_line and _ATTR.match(lines[k]):
            structural.add(k)
            k -= 1
    target_spans: list[tuple[int, int]] = []
    optional: set[int] = set()              # mappings and data-access lines unrelated to the target
    for st in (node.statements if statements is None else statements):
        span = (max(st.start_line, start_line), min(st.end_line, last))
        if span[0] > span[1]:
            continue
        if st.refs & tgt:
            target_spans.append(span)
        elif st.kind == "mapping":
            optional.update(range(span[0], span[1] + 1))
    optional |= {n for n in lines if _DATA_API.search(lines[n]) and not lines[n].lstrip().startswith(comment)}
    target_spans = sorted(set(target_spans))
    priority = set(priority_lines)

    def build(ctx: int, keep_optional: bool, spans: list[tuple[int, int]]) -> SliceResult:
        keep = set(header) | structural
        if keep_optional:
            keep |= optional
        for a, b in spans:
            keep.update(range(max(start_line, a - ctx), min(last, b + ctx) + 1))
        for k in sorted(keep):              # an attribute / decorator keeps the declaration it decorates
            while _ATTR.match(lines[k]) and k < last:
                k += 1
                keep.add(k)
        kept = _merge(keep)
        parts: list[str] = []
        omitted: list[tuple[int, int, int]] = []
        prev = start_line - 1
        for a, b in kept:
            if a > prev + 1:
                omitted.append((prev + 1, a - 1, 0))
                parts.append(f"{comment} … {_range(prev + 1, a - 1)} omitted (none reference {target_label}) …")
            parts += [f"{n:>5}: {lines[n]}" for n in range(a, b + 1)]
            prev = b
        if prev < last:
            omitted.append((prev + 1, last, 0))
            parts.append(f"{comment} … {_range(prev + 1, last)} omitted (none reference {target_label}) …")
        text = "\n".join(parts)
        return SliceResult(text, kept, True, False, estimate_tokens(text, chars_per_token), ctx, omitted)

    ladder: list[str] = []
    for ctx in dict.fromkeys([context_lines, min(5, context_lines), 0]):
        res = build(ctx, True, target_spans)
        ladder.append(f"context ±{ctx}")
        if res.tokens <= budget_tokens:
            res.ladder = ladder
            return res
    ladder.append("dropped unrelated mappings and data-access lines")
    res = build(0, False, target_spans)
    if res.tokens <= budget_tokens:
        res.ladder = ladder
        return res
    ladder.append("truncated target statements")
    ordered = sorted(target_spans, key=lambda sp: (not any(sp[0] <= n <= sp[1] for n in priority), sp[0]))
    chosen: list[tuple[int, int]] = []
    best = build(0, False, [])
    for sp in ordered:
        trial = build(0, False, sorted([*chosen, sp]))
        if trial.tokens <= budget_tokens:
            chosen.append(sp)
            best = trial
    best.truncated = True
    best.ladder = ladder
    return best


__all__ = ["SliceResult", "number_lines", "slice_app", "slice_definition", "slice_program"]
