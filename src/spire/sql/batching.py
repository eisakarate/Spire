"""Source files and ``GO`` batch splitting (PLAN.md §6).

``GO`` is a client-side separator (sqlcmd/SSMS), not T-SQL, so it is handled before any parsing:

- It separates batches only when it is alone on a line (optional leading/trailing whitespace, an optional
  repeat count ``GO 3`` and an optional trailing ``-- comment``), case-insensitive.
- It is ignored inside ``'strings'`` (``''`` escape), ``[bracketed]`` / ``"quoted"`` identifiers and
  ``/* block comments */`` (which nest in T-SQL). ``SELECT 1 GO`` and ``GOTO x`` are not separators.
- Line numbers are file-absolute and 1-based; ``SqlBatch.file_line()`` maps a batch-relative line
  (e.g. sqlglot's ``meta['line']``) back to the file.
- Batches holding only whitespace and comments are dropped.
"""

from __future__ import annotations

import codecs
import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

_GO_LINE = re.compile(r"^[ \t]*GO(?:[ \t]+(\d+))?[ \t]*(?:--.*)?$", re.IGNORECASE)


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def decode_sql_bytes(data: bytes) -> str:
    """Decode an uploaded/read ``.sql`` file. SSMS often saves UTF-16 LE with a BOM."""
    for bom, enc in ((codecs.BOM_UTF8, "utf-8"), (codecs.BOM_UTF16_LE, "utf-16-le"), (codecs.BOM_UTF16_BE, "utf-16-be")):
        if data.startswith(bom):
            return data[len(bom):].decode(enc)
    if len(data) >= 4 and data[1] == 0 and data[3] == 0 and data[0] != 0:  # BOM-less UTF-16 LE
        return data.decode("utf-16-le")
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return data.decode("cp1252", errors="replace")


@dataclass(frozen=True)
class SqlSourceFile:
    name: str               # display name / path relative to the upload, used in node `source_file`
    text: str               # decoded, BOM-free, "\n" line endings
    sha: str

    @classmethod
    def from_text(cls, name: str, text: str) -> SqlSourceFile:
        text = text.lstrip("﻿").replace("\r\n", "\n").replace("\r", "\n")
        return cls(name=name, text=text, sha=_sha256(text))

    @classmethod
    def from_bytes(cls, name: str, data: bytes) -> SqlSourceFile:
        return cls.from_text(name, decode_sql_bytes(data))

    @classmethod
    def read(cls, path: str | Path, *, name: str | None = None) -> SqlSourceFile:
        p = Path(path)
        return cls.from_bytes(name or p.name, p.read_bytes())


@dataclass(frozen=True)
class SqlBatch:
    file: str
    index: int              # 0-based among the file's non-empty batches
    start_line: int         # file line of the batch's first line (1-based)
    end_line: int
    text: str
    sha: str
    repeat: int = 1         # GO n

    def file_line(self, batch_line: int) -> int:
        """Map a 1-based line within ``text`` to the file line."""
        return self.start_line + batch_line - 1


@dataclass
class SplitResult:
    batches: list[SqlBatch] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


# scanner states
_CODE, _STRING, _BRACKET, _DQUOTE, _BLOCK = range(5)


def _scan_line(line: str, state: int, depth: int) -> tuple[int, int, bool]:
    """Advance the lexical state over one line. Returns (state, block_depth, saw_code)."""
    i, n, code = 0, len(line), False
    while i < n:
        ch = line[i]
        nxt = line[i + 1] if i + 1 < n else ""
        if state == _CODE:
            if ch == "-" and nxt == "-":
                break  # rest of line is a comment
            if ch == "/" and nxt == "*":
                state, depth, i = _BLOCK, 1, i + 2
                continue
            if ch == "'":
                state, code = _STRING, True
            elif ch == "[":
                state, code = _BRACKET, True
            elif ch == '"':
                state, code = _DQUOTE, True
            elif not ch.isspace():
                code = True
            i += 1
        elif state == _BLOCK:
            if ch == "/" and nxt == "*":
                depth, i = depth + 1, i + 2
            elif ch == "*" and nxt == "/":
                depth, i = depth - 1, i + 2
                if depth == 0:
                    state = _CODE
            else:
                i += 1
        else:  # string / bracket / double-quote: closing char doubled is an escape
            close = {_STRING: "'", _BRACKET: "]", _DQUOTE: '"'}[state]
            if ch == close:
                if nxt == close:
                    i += 2
                    continue
                state = _CODE
            i += 1
    return state, depth, code


def split_go_batches(source: SqlSourceFile | str, *, file: str | None = None) -> SplitResult:
    if isinstance(source, str):
        source = SqlSourceFile.from_text(file or "<inline>", source)
    lines = source.text.split("\n")
    res = SplitResult()
    state, depth = _CODE, 0
    start = 0                       # 0-based index of the current batch's first line
    has_code = False

    def flush(end_excl: int, repeat: int) -> None:
        nonlocal has_code
        if has_code:
            chunk = lines[start:end_excl]
            lo, hi = 0, len(chunk)
            while lo < hi and not chunk[lo].strip():
                lo += 1
            while hi > lo and not chunk[hi - 1].strip():
                hi -= 1
            text = "\n".join(chunk[lo:hi])
            res.batches.append(SqlBatch(
                file=source.name, index=len(res.batches), start_line=start + lo + 1,
                end_line=start + hi, text=text, sha=_sha256(text), repeat=repeat,
            ))
        has_code = False

    for i, line in enumerate(lines):
        if state == _CODE:
            m = _GO_LINE.match(line)
            if m:
                flush(i, int(m.group(1)) if m.group(1) else 1)
                start = i + 1
                continue
        state, depth, code = _scan_line(line, state, depth)
        has_code = has_code or code
    if state != _CODE:
        what = {_STRING: "string literal", _BRACKET: "bracketed identifier",
                _DQUOTE: "quoted identifier", _BLOCK: "block comment"}[state]
        res.warnings.append(f"{source.name}: unterminated {what} at end of file")
    flush(len(lines), 1)
    return res
