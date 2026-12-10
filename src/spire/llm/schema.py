"""LLM output contract and the server-side audit envelope (PLAN.md §9.5).

``AuditVerdict`` is both the Pydantic validator for qwen3's answer and — via ``audit_format()`` — the JSON
Schema passed as Ollama's ``format`` parameter, so generation is grammar-constrained to this shape.
Property order is emit order: ``severity`` first so the UI badge can be shown after a few tokens.

``parse_verdict`` adds the post-validation the grammar may not enforce:

- ``confidence`` outside [0, 1] is **clamped** (with a warning), not rejected;
- ``affected_lines`` outside the candidate's line range are dropped (with a warning);
- ``suggested_tsql_fix`` that sqlglot cannot parse is kept and flagged ``fix_unparsed``;
- ``suggested_app_fix`` (application candidates, §10.5) is checked with tree-sitter-c-sharp (no ``ERROR``
  node; tried as written, as class members, then as method statements) or ``ast.parse``; a fix that does not
  parse is kept and flagged ``app_fix_unparsed``. On a SQL candidate it is dropped with a warning.

Anything else (invalid JSON, an extra key, an unknown severity, a missing ``reason``) raises
``VerdictError``: the auditor retries once and then records ``unparsed``.

``AuditRecord`` is what the API, UI and cache store.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

Severity = Literal["HARD_BREAK", "SOFT_IMPACT", "FALSE_POSITIVE"]
HEURISTIC_TO_SEVERITY = {"hard": "HARD_BREAK", "soft": "SOFT_IMPACT"}


class AuditVerdict(BaseModel):
    model_config = ConfigDict(extra="forbid")

    severity: Severity
    confidence: float = Field(ge=0.0, le=1.0)
    affected_lines: list[int] = Field(default_factory=list, max_length=50)
    reason: str = Field(min_length=1, max_length=2000)
    suggested_tsql_fix: str | None = None
    suggested_app_fix: str | None = None


def audit_format() -> dict[str, Any]:
    """JSON Schema for Ollama's ``format``: every property required so the grammar always emits all keys."""
    schema = AuditVerdict.model_json_schema()
    schema["required"] = list(schema["properties"].keys())
    return schema


class VerdictError(ValueError):
    """The model's output is not a valid AuditVerdict (after clamping)."""


def _fix_parses(fix: str) -> bool:
    import sqlglot
    from sqlglot.errors import ErrorLevel, ParseError

    try:
        stmts = sqlglot.parse(fix, read="tsql", error_level=ErrorLevel.RAISE)
    except (ParseError, Exception):  # noqa: BLE001 - sqlglot raises several error types on garbage
        return False
    return any(s is not None for s in stmts)


def _strip_fence(fix: str) -> str:
    lines = fix.strip().split("\n")
    if lines and lines[0].startswith("```"):
        lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
    return "\n".join(lines)


def _csharp_parses(fix: str) -> bool:
    from spire.code.csharp_scanner import parser

    def ok(text: str) -> bool:
        root = parser().parse(text.encode("utf-8")).root_node
        return not root.has_error

    return ok(fix) or ok(f"class __Fix {{\n{fix}\n}}") or ok(f"class __Fix {{ void __M() {{\n{fix}\n}} }}")


def _python_parses(fix: str) -> bool:
    import ast
    import textwrap

    try:
        ast.parse(textwrap.dedent(fix))
        return True
    except SyntaxError:
        return False


def app_fix_parses(fix: str, language: str) -> bool:
    fix = _strip_fence(fix)
    if language == "csharp":
        return _csharp_parses(fix)
    if language == "python":
        return _python_parses(fix)
    return True


def parse_verdict(text: str | dict[str, Any], *, line_range: tuple[int, int] | None = None,
                  max_confidence: float = 1.0, language: str | None = None,
                  ) -> tuple[AuditVerdict, list[str], list[str]]:
    """Validate a model answer. Returns ``(verdict, warnings, flags)``; raises ``VerdictError``.
    ``language``: ``csharp`` / ``python`` for an application candidate, None (or ``sql``) otherwise."""
    warnings: list[str] = []
    flags: list[str] = []
    if isinstance(text, str):
        try:
            data = json.loads(text)
        except json.JSONDecodeError as e:
            raise VerdictError(f"invalid JSON: {e}") from e
    else:
        data = dict(text)
    if not isinstance(data, dict):
        raise VerdictError("verdict is not a JSON object")
    conf = data.get("confidence")
    if isinstance(conf, (int, float)) and not isinstance(conf, bool) and not 0.0 <= conf <= 1.0:
        data["confidence"] = min(1.0, max(0.0, float(conf)))
        warnings.append(f"confidence {conf} clamped to {data['confidence']}")
    try:
        v = AuditVerdict.model_validate(data)
    except ValidationError as e:
        raise VerdictError(f"schema violation: {e.errors(include_url=False)}") from e
    if line_range is not None:
        lo, hi = line_range
        bad = [n for n in v.affected_lines if not lo <= n <= hi]
        if bad:
            warnings.append(f"affected_lines outside {lo}-{hi} dropped: {bad}")
            v = v.model_copy(update={"affected_lines": [n for n in v.affected_lines if lo <= n <= hi]})
    if v.confidence > max_confidence:
        v = v.model_copy(update={"confidence": max_confidence})
        warnings.append(f"confidence capped at {max_confidence} (context truncated)")
    if v.suggested_tsql_fix and v.suggested_tsql_fix.strip() and not _fix_parses(v.suggested_tsql_fix):
        flags.append("fix_unparsed")
    app_fix = (v.suggested_app_fix or "").strip()
    if app_fix and language in ("csharp", "python"):
        if not app_fix_parses(app_fix, language):
            flags.append("app_fix_unparsed")
    elif app_fix:
        warnings.append("suggested_app_fix dropped: the candidate is a database object")
        v = v.model_copy(update={"suggested_app_fix": None})
    return v, warnings, flags


class AuditRecord(BaseModel):
    """Server envelope: one audit of one blast-radius node for one event."""

    event_id: str
    node_id: str
    status: Literal["done", "pending_ollama", "failed", "unparsed", "skipped"]
    source: Literal["llm", "heuristic"]
    verdict: AuditVerdict | None = None
    heuristic_severity: str
    model: str
    model_digest: str = ""
    prompt_version: str
    options_hash: str
    cache_key: str = ""
    sliced_ranges: list[tuple[int, int]] | None = None
    context_truncated: bool = False
    prompt_eval_count: int | None = None
    eval_count: int | None = None
    load_ms: int | None = None
    prompt_ms: int | None = None
    eval_ms: int | None = None
    error: dict[str, Any] | None = None
    flags: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    attempts: int = 0
    cached: bool = False
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @property
    def severity(self) -> str:
        """The verdict severity, or the heuristic one mapped to the LLM vocabulary."""
        if self.verdict is not None:
            return self.verdict.severity
        return HEURISTIC_TO_SEVERITY.get(self.heuristic_severity, "SOFT_IMPACT")


__all__ = ["AuditRecord", "AuditVerdict", "HEURISTIC_TO_SEVERITY", "Severity", "VerdictError", "app_fix_parses",
           "audit_format", "parse_verdict"]
