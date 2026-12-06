"""Incremental scan of the streamed AuditVerdict JSON (PLAN.md §9.5).

Ollama streams the structured answer as arbitrary JSON fragments. ``StreamExtractor.feed`` consumes them and
returns UI events as soon as they are known:

- ``("severity", "HARD_BREAK")`` when the top-level ``severity`` string closes (it is the first property, so
  the badge appears within the first few tokens);
- ``("reason_delta", text)`` as the top-level ``reason`` string grows (escapes decoded; a ``\\uXXXX`` escape
  or a surrogate pair is held back until complete).

The scanner is string- and escape-aware and tracks nesting depth, so ``"severity"`` inside another string or
a nested object never matches. ``text`` is the full document for final validation.
"""

from __future__ import annotations

_ESC = {'"': '"', "\\": "\\", "/": "/", "b": "\b", "f": "\f", "n": "\n", "r": "\r", "t": "\t"}


class StreamExtractor:
    def __init__(self) -> None:
        self.text = ""
        self.severity: str | None = None
        self.reason = ""
        self._pos = 0
        self._depth = 0
        self._in_str = False
        self._esc: str | None = None      # None = no escape; "" = just saw "\"; "u12" = collecting \uXXXX
        self._high: str | None = None     # pending high surrogate
        self._is_key = False
        self._expect_key = False
        self._last_key: str | None = None
        self._buf: list[str] = []
        self._capture: str | None = None  # "severity" | "reason" while inside that top-level value string

    def feed(self, chunk: str) -> list[tuple[str, str]]:
        self.text += chunk
        events: list[tuple[str, str]] = []
        before = len(self.reason)
        while self._pos < len(self.text):
            ch = self.text[self._pos]
            self._pos += 1
            if self._in_str:
                self._string_char(ch, events)
            elif ch == '"':
                self._in_str = True
                self._buf = []
                top = self._depth == 1
                self._is_key = top and self._expect_key
                self._capture = (self._last_key if top and not self._is_key
                                 and self._last_key in ("severity", "reason") else None)
            elif ch in "{[":
                self._depth += 1
                self._expect_key = ch == "{" and self._depth == 1
            elif ch in "}]":
                self._depth -= 1
            elif ch == "," and self._depth == 1:
                self._expect_key = True
                self._last_key = None
            elif ch == ":" and self._depth == 1:
                self._expect_key = False
        if len(self.reason) > before:
            events.append(("reason_delta", self.reason[before:]))
        return events

    def _put(self, c: str) -> None:
        self._buf.append(c)
        if self._capture == "reason":
            self.reason += c

    def _string_char(self, ch: str, events: list[tuple[str, str]]) -> None:
        if self._esc is not None:
            if self._esc == "" and ch != "u":
                self._esc = None
                self._put(_ESC.get(ch, ch))
                return
            self._esc += ch
            if len(self._esc) < 5:          # "u" + 4 hex digits
                return
            cp = int(self._esc[1:], 16)
            self._esc = None
            if 0xD800 <= cp <= 0xDBFF:
                self._high = chr(cp)
            elif 0xDC00 <= cp <= 0xDFFF and self._high:
                self._put((self._high + chr(cp)).encode("utf-16", "surrogatepass").decode("utf-16"))
                self._high = None
            else:
                self._put(chr(cp))
            return
        if ch == "\\":
            self._esc = ""
        elif ch == '"':
            self._in_str = False
            value = "".join(self._buf)
            if self._is_key:
                self._last_key = value
            elif self._capture == "severity" and self.severity is None:
                self.severity = value
                events.append(("severity", value))
            self._capture = None
        else:
            self._put(ch)


__all__ = ["StreamExtractor"]
