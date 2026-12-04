"""Program flags (PLAN.md §4.2 node attributes), detected on tokens so they survive sqlglot gaps.

=====================  ============================================================================
flag                   set when
=====================  ============================================================================
has_select_star        ``SELECT *`` / ``t.*`` / ``TOP (n) *`` projection; not ``COUNT(*)``,
                       not ``EXISTS (SELECT * …)``, not multiplication
has_dynamic_sql        ``sp_executesql``, ``EXEC (…)``, ``EXEC @procName`` (but not ``EXEC @rc = p``
                       and not ``EXECUTE AS``)
uses_temp_tables       any ``#t`` or ``##t``
uses_table_vars        ``DECLARE @t [AS] TABLE`` (``RETURNS @Result TABLE`` does not count)
has_insert_exec        ``INSERT [INTO] target [(cols)] EXEC …``
has_positional_insert  ``INSERT [INTO] <catalog table>`` without a column list followed by
                       SELECT / EXEC / VALUES (inserts into ``#t`` / ``@t`` are not contracts)
uses_synonyms          a name resolving to one of the given synonyms
has_try_catch          ``BEGIN TRY``
=====================  ============================================================================

``evidence`` maps each set flag to the (file-absolute, given ``line_offset``) lines that triggered it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

from spire.sql.identifiers import ObjectName, parse_object_name
from spire.sql.lexer import OBJECT_KIND_WORDS, Tok, read_name, skip_parens, try_lex

FLAG_NAMES = (
    "has_select_star",
    "has_dynamic_sql",
    "uses_temp_tables",
    "uses_table_vars",
    "has_insert_exec",
    "has_positional_insert",
    "uses_synonyms",
    "has_try_catch",
)


@dataclass
class ProgramFlags:
    evidence: dict[str, list[int]] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def _hit(self, flag: str, line: int) -> None:
        lines = self.evidence.setdefault(flag, [])
        if line not in lines:
            lines.append(line)

    def __getattr__(self, name: str) -> bool:
        if name in FLAG_NAMES:
            return name in self.evidence
        raise AttributeError(name)

    def as_dict(self) -> dict[str, bool]:
        return {f: f in self.evidence for f in FLAG_NAMES}

    @property
    def set_flags(self) -> set[str]:
        return set(self.evidence)


def _governing_select(toks: list[Tok], i: int) -> int | None:
    """Index of the SELECT owning position ``i`` at the same paren depth, or None."""
    depth = 0
    for j in range(i - 1, -1, -1):
        t = toks[j]
        if t.type == "R_PAREN":
            depth += 1
        elif t.type == "L_PAREN":
            if depth == 0:
                return None
            depth -= 1
        elif depth == 0 and t.kw("SELECT"):
            return j
    return None


def _matching_lparen(toks: list[Tok], i: int) -> int | None:
    """``toks[i]`` is ``)``; index of its ``(``."""
    depth = 0
    for j in range(i, -1, -1):
        if toks[j].type == "R_PAREN":
            depth += 1
        elif toks[j].type == "L_PAREN":
            depth -= 1
            if depth == 0:
                return j
    return None


def _is_projection_star(toks: list[Tok], i: int) -> bool:
    prev = toks[i - 1] if i else None
    if prev is None:
        return False
    if prev.kw("SELECT", "DISTINCT", "ALL", "PERCENT", "TIES") or prev.type in ("COMMA", "DOT"):
        pass
    elif prev.type == "NUMBER" and i >= 2 and toks[i - 2].kw("TOP"):
        pass
    elif prev.type == "R_PAREN":
        lp = _matching_lparen(toks, i - 1)
        if lp is None or lp == 0 or not toks[lp - 1].kw("TOP"):
            return False
    else:
        return False
    sel = _governing_select(toks, i)
    if sel is None:
        return False
    # EXISTS (SELECT * …) / IF EXISTS(SELECT * …) is not a wildcard projection
    return not (sel >= 2 and toks[sel - 1].type == "L_PAREN" and toks[sel - 2].kw("EXISTS"))


def _is_sp_executesql(name: ObjectName | str | None) -> bool:
    return isinstance(name, ObjectName) and name.name == "sp_executesql"


def _scan_insert(toks: list[Tok], i: int, flags: ProgramFlags, line_offset: int) -> None:
    """``toks[i]`` is INSERT."""
    j = i + 1
    if j < len(toks) and toks[j].kw("INTO"):
        j += 1
    target, j2 = read_name(toks, j)
    if target is None:
        return  # MERGE … THEN INSERT (…) VALUES, GRANT INSERT ON, AFTER INSERT, …
    j = j2
    if j < len(toks) and toks[j].kw("WITH") and j + 1 < len(toks) and toks[j + 1].type == "L_PAREN":
        j = skip_parens(toks, j + 1)  # table hints
    has_list = False
    if j < len(toks) and toks[j].type == "L_PAREN":
        inner = toks[j + 1] if j + 1 < len(toks) else None
        if inner is not None and inner.kw("SELECT", "WITH"):
            pass  # INSERT INTO t (SELECT …) — parenthesised source, not a column list
        else:
            has_list = True
            j = skip_parens(toks, j)
    # skip an OUTPUT clause to the source keyword at depth 0
    depth = 0
    while j < len(toks):
        t = toks[j]
        if t.type == "L_PAREN":
            if depth == 0 and not has_list and j + 1 < len(toks) and toks[j + 1].kw("SELECT"):
                break
            depth += 1
        elif t.type == "R_PAREN":
            depth -= 1
        elif depth == 0 and (t.kw("SELECT", "VALUES", "DEFAULT") or t.type == "EXECUTE" or t.kw("EXEC", "EXECUTE")):
            break
        elif depth == 0 and t.type == "SEMICOLON":
            return
        j += 1
    if j >= len(toks):
        return
    src = toks[j]
    line = toks[i].line + line_offset
    is_exec = src.type == "EXECUTE" or src.kw("EXEC", "EXECUTE")
    if is_exec:
        flags._hit("has_insert_exec", line)
    if not has_list and isinstance(target, ObjectName) and not src.kw("DEFAULT"):
        flags._hit("has_positional_insert", line)


def detect_flags(sql: str, *, synonyms: Iterable[str | ObjectName] = (), line_offset: int = 0) -> ProgramFlags:
    """Detect program flags in one batch / program body.

    ``synonyms``: catalog synonym names (any spelling); ``line_offset``: ``batch.start_line - 1`` to report
    file-absolute lines.
    """
    flags = ProgramFlags()
    toks, err = try_lex(sql)
    if err:
        flags.warnings.append(err)
        return flags
    syn = {s.canonical if isinstance(s, ObjectName) else parse_object_name(s).canonical for s in synonyms}

    i = 0
    while i < len(toks):
        t = toks[i]
        line = t.line + line_offset
        nxt = toks[i + 1] if i + 1 < len(toks) else None

        if t.type == "STAR" and _is_projection_star(toks, i):
            flags._hit("has_select_star", line)
        elif t.type in ("TEMP", "GLOBAL_TEMP"):
            flags._hit("uses_temp_tables", line)
        elif t.type == "VARIABLE" and i and (toks[i - 1].type == "COMMA" or toks[i - 1].kw("DECLARE")):
            k = i + 1
            if k < len(toks) and toks[k].kw("AS"):
                k += 1
            if k < len(toks) and toks[k].kw("TABLE"):
                flags._hit("uses_table_vars", line)
        elif t.kw("BEGIN") and nxt is not None and nxt.kw("TRY"):
            flags._hit("has_try_catch", line)
        elif t.type == "EXECUTE" or t.kw("EXEC", "EXECUTE"):
            if nxt is None or nxt.kw("AS"):
                pass  # EXECUTE AS … (impersonation) / WITH EXECUTE AS OWNER
            elif nxt.type == "L_PAREN":
                flags._hit("has_dynamic_sql", line)
            elif nxt.type == "VARIABLE":
                after = toks[i + 2] if i + 2 < len(toks) else None
                if after is not None and after.type == "EQ":  # EXEC @rc = proc …
                    callee, _ = read_name(toks, i + 3)
                    if _is_sp_executesql(callee):
                        flags._hit("has_dynamic_sql", line)
                else:
                    flags._hit("has_dynamic_sql", line)  # EXEC @procName
            else:
                callee, _ = read_name(toks, i + 1)
                if _is_sp_executesql(callee):
                    flags._hit("has_dynamic_sql", line)
        elif t.type in ("VAR", "IDENTIFIER") and (i == 0 or toks[i - 1].type != "DOT"):
            name, j = read_name(toks, i)
            if _is_sp_executesql(name) and (i == 0 or toks[i - 1].type != "EXECUTE"):
                flags._hit("has_dynamic_sql", line)  # bare `sp_executesql …` as the batch's first statement
            defining = i > 0 and toks[i - 1].kw(*OBJECT_KIND_WORDS)  # CREATE SYNONYM <name> itself
            if syn and not defining and isinstance(name, ObjectName) and name.canonical in syn:
                flags._hit("uses_synonyms", line)
            if j > i + 1:
                i = j
                continue

        if t.kw("INSERT"):
            _scan_insert(toks, i, flags, line_offset)
        i += 1
    return flags
