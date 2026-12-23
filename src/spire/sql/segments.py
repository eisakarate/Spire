"""Program body extraction and statement segmentation (token-level).

sqlglot can't parse T-SQL control flow reliably: ``BEGIN TRY``, ``IF … BEGIN … END`` and multi-statement
``BEGIN … END`` function bodies end up as ``Command`` or leak statements. Instead:

1. ``find_body_start`` locates the ``AS`` that ends a program header (proc / func / trigger / view).
2. ``segment`` walks the body tokens, drops control flow (``BEGIN``/``END``, ``BEGIN TRY``…``END CATCH``,
   ``ELSE``, ``GOTO``, labels) and cuts it into single statements. ``IF`` / ``WHILE`` conditions become
   ``CONDITION`` segments so their column and table references are still resolved.
3. Each segment's text is an exact slice of the batch, so sqlglot's line metadata maps back with
   ``Segment.line``.
4. **Update guards** (triggers, §3.5): a statement governed by ``IF UPDATE(a) [OR UPDATE(b) …]`` (the next
   statement, or a ``BEGIN … END`` block; never the ``ELSE`` branch) carries ``update_guard = {a, b}``. Any
   other condition (``AND``, ``NOT``, ``COLUMNS_UPDATED()``, …) is no guard; statements inside it keep the
   guard of an enclosing scope.

A statement ends at ``;`` or where another statement keyword starts at paren depth 0, except continuations:
``INSERT … SELECT/EXEC``, ``UPDATE … SET``, ``WITH cte AS (…) <main statement>``, ``… UNION SELECT``,
``DECLARE c CURSOR FOR SELECT``, everything inside ``MERGE … ;``, ``UPDATE(col)`` (the trigger function),
``CASE … END``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from spire.sql.lexer import Tok, try_lex

STATEMENT_KEYWORDS = frozenset({
    "SELECT", "INSERT", "UPDATE", "DELETE", "MERGE", "WITH", "DECLARE", "SET", "EXEC", "EXECUTE", "CREATE",
    "DROP", "ALTER", "TRUNCATE", "RETURN", "THROW", "RAISERROR", "PRINT", "OPEN", "FETCH", "CLOSE",
    "DEALLOCATE", "COMMIT", "ROLLBACK", "SAVE", "WAITFOR", "BREAK", "CONTINUE", "USE", "GRANT", "REVOKE",
    "DENY", "REVERT",
})
_SET_OPS = ("UNION", "ALL", "EXCEPT", "INTERSECT")


@dataclass(frozen=True)
class Segment:
    kind: str           # SELECT | INSERT | UPDATE | DELETE | MERGE | WITH | DECLARE | SET | EXEC | … | CONDITION
    text: str           # exact slice of the source text (CONDITION: the bare condition)
    line: int           # line (1-based, relative to the segmented text) of the segment's first token
    end_line: int
    in_try: bool = False
    in_catch: bool = False
    update_guard: frozenset[str] | None = None   # columns of the governing IF UPDATE(…) (triggers)

    def text_line(self, sqlglot_line: int) -> int:
        """Map a sqlglot ``meta['line']`` inside ``text`` to the segmented text's line."""
        return self.line + sqlglot_line - 1


@dataclass
class SegmentResult:
    segments: list[Segment] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _matching(toks: list[Tok], i: int) -> int:
    """Index of the ``)`` matching ``toks[i] == '('`` (or len(toks))."""
    depth = 0
    for j in range(i, len(toks)):
        if toks[j].type == "L_PAREN":
            depth += 1
        elif toks[j].type == "R_PAREN":
            depth -= 1
            if depth == 0:
                return j
    return len(toks)


def find_body_start(toks: list[Tok], kind: str) -> int | None:
    """Index of the first body token of a ``CREATE/ALTER PROC|FUNCTION|TRIGGER|VIEW`` batch."""
    depth, seen_returns = 0, kind != "func"
    for i, t in enumerate(toks):
        if t.type == "L_PAREN":
            depth += 1
        elif t.type == "R_PAREN":
            depth -= 1
        elif depth == 0 and t.kw("RETURNS"):
            seen_returns = True
        elif depth == 0 and seen_returns and t.kw("AS") and i:
            prev = toks[i - 1]
            if prev.kw("EXECUTE", "EXEC") or prev.type == "EXECUTE" or prev.type == "VARIABLE":
                continue  # WITH EXECUTE AS OWNER / @param AS INT
            return i + 1 if i + 1 < len(toks) else None
    return None


def _is_cte_start(toks: list[Tok], i: int) -> bool:
    """``WITH name AS (`` or ``WITH name (cols) AS (``."""
    if i + 2 >= len(toks) or toks[i + 1].type not in ("VAR", "IDENTIFIER"):
        return False
    nxt = toks[i + 2]
    if nxt.kw("AS"):
        return True
    if nxt.type == "L_PAREN":
        close = _matching(toks, i + 2)
        return close + 1 < len(toks) and toks[close + 1].kw("AS")
    return False


def _update_guard(toks: list[Tok], first: int, last: int) -> frozenset[str] | None:
    """``UPDATE(a) [OR UPDATE(b) …]`` (parentheses allowed) → ``{a, b}``; anything else → None."""
    words = [t for t in toks[first : last + 1] if t.type not in ("L_PAREN", "R_PAREN")]
    if len(words) < 2 or len(words) % 3 != 2:
        return None
    cols = set()
    for n in range(0, len(words), 3):
        upd, col = words[n], words[n + 1]
        if not upd.kw("UPDATE") or col.type not in ("VAR", "IDENTIFIER"):
            return None
        if n + 2 < len(words) and not words[n + 2].kw("OR"):
            return None
        cols.add(col.text.lower())
    return frozenset(cols)


def segment(text: str, toks: list[Tok] | None = None, start: int = 0, end: int | None = None) -> SegmentResult:
    res = SegmentResult()
    if toks is None:
        toks, err = try_lex(text)
        if err:
            res.warnings.append(err)
            return res
    end = len(toks) if end is None else end
    blocks: list[str] = []          # BLOCK | TRY | CATCH
    guards: list[frozenset[str] | None] = []   # parallel to ``blocks``: the update guard of each block
    pending: frozenset[str] | None = None      # guard of the last IF, for its statement / BEGIN block
    cur: dict | None = None         # {kind, first, last, insert_src, update_set, with_main, guard}

    def scope_guard() -> frozenset[str] | None:
        return next((g for g in reversed(guards) if g is not None), None)

    def close() -> None:
        nonlocal cur, pending
        if cur is not None and cur["last"] >= cur["first"]:
            a, b = toks[cur["first"]], toks[cur["last"]]
            res.segments.append(Segment(
                kind=cur["kind"], text=text[a.start : b.end + 1], line=a.line, end_line=b.line,
                in_try="TRY" in blocks, in_catch="CATCH" in blocks,
                update_guard=cur["guard"] or scope_guard(),
            ))
            if cur["kind"] == "CONDITION":
                pending = _update_guard(toks, cur["first"], cur["last"]) or pending
        cur = None

    def open_(kind: str, first: int) -> None:
        nonlocal cur, pending
        close()
        guard = None
        if kind != "CONDITION":   # a nested IF passes the pending guard on to its own statement
            guard, pending = pending, None
        cur = {"kind": kind, "first": first, "last": first - 1, "insert_src": False,
               "update_set": False, "with_main": False, "case": 0, "guard": guard}

    def push(kind: str) -> None:
        nonlocal pending
        blocks.append(kind)
        guards.append(pending)
        pending = None

    def pop() -> None:
        if blocks:
            blocks.pop()
            guards.pop()

    def is_continuation(i: int, word: str) -> bool:
        if cur is None:
            return False
        k = cur["kind"]           # for WITH: becomes the main statement's kind once it starts
        prev = toks[i - 1] if i > start else None
        if word == "UPDATE" and i + 1 < end and toks[i + 1].type == "L_PAREN":
            return True  # UPDATE(col) in a trigger condition
        if k == "CONDITION":
            return False
        if k == "MERGE" and word in ("INSERT", "UPDATE", "DELETE", "SET", "SELECT"):
            return True
        if word == "SELECT":
            if prev is not None and prev.kw(*_SET_OPS):
                return True
            if k == "INSERT" and not cur["insert_src"]:
                cur["insert_src"] = True
                return True
            if k == "DECLARE" and prev is not None and prev.kw("FOR"):
                return True
        if word in ("EXEC", "EXECUTE") and k == "INSERT" and not cur["insert_src"]:
            cur["insert_src"] = True
            return True
        if word == "SET" and k == "UPDATE" and not cur["update_set"]:
            cur["update_set"] = True
            return True
        if k == "WITH" and not cur["with_main"] and word in ("SELECT", "INSERT", "UPDATE", "DELETE", "MERGE"):
            cur["with_main"] = True
            cur["kind"] = word  # report the main statement; continuation rules now follow it
            if word == "INSERT":
                cur["insert_src"] = False
            return True
        return False

    i = start
    while i < end:
        t = toks[i]
        word = t.text.upper() if t.type not in ("IDENTIFIER", "STRING", "NATIONAL_STRING", "VARIABLE", "TEMP",
                                                "GLOBAL_TEMP") else ""
        if t.type == "L_PAREN":
            j = min(_matching(toks, i), end - 1)
            if cur is None:
                open_("OTHER", i)
            cur["last"] = j
            i = j + 1
            continue
        if t.type == "SEMICOLON":
            close()
            i += 1
            continue
        in_case = cur is not None and cur["case"] > 0
        if word == "CASE" and cur is not None:
            cur["case"] += 1
        elif word == "END" and in_case:
            cur["case"] -= 1
        elif word == "END":
            close()
            nxt = toks[i + 1] if i + 1 < end else None
            pop()
            i += 2 if nxt is not None and nxt.kw("TRY", "CATCH") else 1
            continue
        elif word == "BEGIN":
            nxt = toks[i + 1] if i + 1 < end else None
            if nxt is not None and nxt.kw("TRY", "CATCH"):
                close()
                push(nxt.text.upper())
                i += 2
                continue
            if nxt is not None and nxt.kw("TRAN", "TRANSACTION", "DISTRIBUTED"):
                open_("TRANSACTION", i)
                cur["last"] = i
                i += 1
                continue
            close()
            push("BLOCK")
            i += 1
            continue
        elif word == "ELSE" and not in_case:
            close()
            pending = None   # the ELSE branch is not governed by the IF's guard
            i += 1
            continue
        elif word in ("IF", "WHILE") and not in_case:
            open_("CONDITION", i + 1)
            i += 1
            continue
        elif word == "GOTO":
            close()
            i += 2
            continue
        elif t.type in ("VAR",) and i + 1 < end and toks[i + 1].type == "COLON" and cur is None:
            i += 2  # label:
            continue
        elif word in STATEMENT_KEYWORDS and not in_case and not is_continuation(i, word):
            if word == "WITH" and not _is_cte_start(toks, i):
                pass  # table hint / WITH TIES / WITH CHECK OPTION … — part of the current statement
            else:
                open_("EXEC" if word == "EXECUTE" else word, i)
        if cur is None:
            open_("OTHER", i)
        cur["last"] = i
        i += 1
    close()
    if blocks:
        res.warnings.append(f"unbalanced BEGIN/END ({len(blocks)} block(s) left open)")
    return res
