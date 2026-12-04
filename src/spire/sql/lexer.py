"""Token-level helpers over sqlglot's T-SQL tokenizer.

Used where the AST is unreliable (sqlglot falls back to ``Command`` for TRY/CATCH, synonyms, triggers…):
flag detection, batch header sniffing and ``USE`` tracking. The tokenizer drops comments and unquotes
``[x]`` / ``"x"`` into ``IDENTIFIER`` tokens; this module additionally merges ``#t`` / ``##t`` / ``@v``
into single ``TEMP`` / ``GLOBAL_TEMP`` / ``VARIABLE`` tokens.
"""

from __future__ import annotations

from dataclasses import dataclass

from sqlglot.dialects.tsql import TSQL
from sqlglot.errors import TokenError
from sqlglot.tokens import TokenType

from spire.sql.identifiers import ObjectName, from_parts

NAME_TYPES = frozenset({"VAR", "IDENTIFIER"})
LITERAL_TYPES = frozenset({"IDENTIFIER", "STRING", "NATIONAL_STRING", "NUMBER", "VARIABLE", "TEMP", "GLOBAL_TEMP"})


class _SpireTokenizer(TSQL.Tokenizer):
    # sqlglot treats END as a "command" and swallows the rest up to `;` into one STRING token, which turns
    # `END TRY BEGIN CATCH �` and `END END` into strings. Spire's segmenter needs them as tokens.
    COMMANDS = TSQL.Tokenizer.COMMANDS - {TokenType.END}


_TOKENIZER = _SpireTokenizer()


@dataclass(frozen=True)
class Tok:
    type: str     # sqlglot TokenType name, or TEMP / GLOBAL_TEMP / VARIABLE
    text: str     # for IDENTIFIER: unquoted; for TEMP/GLOBAL_TEMP/VARIABLE: with its #/##/@ prefix
    line: int     # 1-based, relative to the tokenized text
    start: int = 0  # char offset of the first char (incl. a #/##/@ prefix)
    end: int = 0    # char offset of the last char (inclusive; a closing ] / quote included)

    def kw(self, *words: str) -> bool:
        """True when this is an unquoted keyword-ish token spelled as one of ``words``."""
        return self.type not in LITERAL_TYPES and self.text.upper() in words


def lex(sql: str) -> list[Tok]:
    """Tokenize; raises ``TokenError`` on e.g. an unterminated string."""
    raw = _TOKENIZER.tokenize(sql)
    out: list[Tok] = []
    i = 0
    while i < len(raw):
        t = raw[i]
        name = t.token_type.name
        if name in ("HASH", "PARAMETER"):
            j, prefix = i, ""
            # contiguous # / ## / @ / @@ prefix chars followed by a name
            while j < len(raw) and raw[j].token_type.name in ("HASH", "PARAMETER") and (
                j == i or raw[j].start == raw[j - 1].end + 1
            ):
                prefix += raw[j].text
                j += 1
            if j < len(raw) and raw[j].start == raw[j - 1].end + 1 and raw[j].token_type.name not in (
                "L_PAREN", "R_PAREN", "COMMA", "SEMICOLON", "DOT", "EQ"
            ):
                kind = "GLOBAL_TEMP" if prefix == "##" else "TEMP" if prefix == "#" else "VARIABLE"
                out.append(Tok(kind, prefix + raw[j].text, t.line, t.start, raw[j].end))
                i = j + 1
                continue
        out.append(Tok(name, t.text, t.line, t.start, t.end))
        i += 1
    return out


def try_lex(sql: str) -> tuple[list[Tok], str | None]:
    try:
        return lex(sql), None
    except TokenError as e:
        return [], f"tokenizer error: {e}"


def _is_name_part(t: Tok) -> bool:
    # after a dot nearly anything word-like is a name part ([dbo].[Table], dbo.Status, ...)
    return t.type in NAME_TYPES or (t.type not in LITERAL_TYPES and t.text.replace("_", "").isalnum())


def read_name(toks: list[Tok], i: int) -> tuple[ObjectName | str | None, int]:
    """Read a (multi-part) object name at ``toks[i]``.

    Returns ``(ObjectName, next_index)``; ``(str, next)`` for ``#t`` / ``##t`` / ``@t``; ``(None, i)`` when
    no name starts here. The first part must be a VAR/IDENTIFIER (keywords don't start names).
    """
    if i >= len(toks):
        return None, i
    t = toks[i]
    if t.type in ("TEMP", "GLOBAL_TEMP", "VARIABLE"):
        return t.text.lower(), i + 1
    if t.type not in NAME_TYPES:
        return None, i
    parts = [t.text]
    j = i + 1
    while j < len(toks) and toks[j].type == "DOT" and len(parts) < 4:
        if j + 1 < len(toks) and toks[j + 1].type == "DOT":      # db..obj
            parts.append("")
            j += 1
            continue
        if j + 1 < len(toks) and _is_name_part(toks[j + 1]):
            parts.append(toks[j + 1].text)
            j += 2
        else:
            break
    try:
        return from_parts(parts), j
    except ValueError:
        return None, i


def skip_parens(toks: list[Tok], i: int) -> int:
    """``toks[i]`` is ``(``; return the index after its matching ``)``."""
    depth = 0
    while i < len(toks):
        if toks[i].type == "L_PAREN":
            depth += 1
        elif toks[i].type == "R_PAREN":
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    return i


# --- batch header -------------------------------------------------------------------------------------------

OBJECT_KIND_WORDS = frozenset({"PROCEDURE", "PROC", "VIEW", "FUNCTION", "TRIGGER", "TABLE", "SYNONYM", "TYPE"})
_OBJECT_KINDS = {
    "PROCEDURE": "proc", "PROC": "proc", "VIEW": "view", "FUNCTION": "func", "TRIGGER": "trigger",
    "TABLE": "table", "SYNONYM": "synonym", "TYPE": "type", "SCHEMA": "schema", "DATABASE": "database",
}


@dataclass(frozen=True)
class BatchHeader:
    verb: str              # CREATE | ALTER | CREATE OR ALTER
    kind: str              # proc | view | func | trigger | table | synonym | type | schema | database
    name: ObjectName | None  # None for schema / database (not schema-scoped) or an unreadable name
    label: str             # canonical text: ObjectName.full, or the bare schema / database name
    line: int


def sniff_header(toks: list[Tok]) -> BatchHeader | None:
    """The first ``CREATE [OR ALTER] | ALTER <kind> <name>`` in the batch (skips leading SET / USE …)."""
    for i, t in enumerate(toks):
        if not t.kw("CREATE", "ALTER"):
            continue
        j, verb = i + 1, t.text.upper()
        if verb == "CREATE" and j + 1 < len(toks) and toks[j].kw("OR") and toks[j + 1].kw("ALTER"):
            verb, j = "CREATE OR ALTER", j + 2
        while j < len(toks) and toks[j].kw("UNIQUE", "CLUSTERED", "NONCLUSTERED"):
            j += 1
        if j >= len(toks):
            return None
        kind = _OBJECT_KINDS.get(toks[j].text.upper()) if toks[j].type not in LITERAL_TYPES else None
        if kind is None:
            continue  # e.g. CREATE INDEX — not an object header
        if kind in ("schema", "database"):
            nm = toks[j + 1].text.lower() if j + 1 < len(toks) else ""
            return BatchHeader(verb, kind, None, nm, t.line)
        name, _ = read_name(toks, j + 1)
        obj = name if isinstance(name, ObjectName) else None
        return BatchHeader(verb, kind, obj, obj.full if obj else "", t.line)
    return None


def database_directives(toks: list[Tok]) -> list[tuple[str, str, int]]:
    """``[("use"|"create", db, line), …]`` in order, for ``USE db`` and ``CREATE DATABASE db``."""
    out = []
    for i, t in enumerate(toks[:-1]):
        nxt = toks[i + 1]
        if t.type == "USE" or t.kw("USE"):
            out.append(("use", nxt.text.lower(), t.line))
        elif t.kw("CREATE") and nxt.kw("DATABASE") and i + 2 < len(toks):
            out.append(("create", toks[i + 2].text.lower(), t.line))
    return out
