"""LLM output contract (PLAN.md §9.5).

``AuditVerdict`` is both the Pydantic validator for qwen3's answer and — via ``audit_format()`` — the JSON
Schema passed as Ollama's ``format`` parameter, so generation is grammar-constrained to this shape.
Property order is emit order: ``severity`` first so the UI badge can be shown after a few tokens.

``AuditRecord`` (the server-side envelope with status, model digest, timings ...) lands in M7.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

Severity = Literal["HARD_BREAK", "SOFT_IMPACT", "FALSE_POSITIVE"]


class AuditVerdict(BaseModel):
    model_config = ConfigDict(extra="forbid")

    severity: Severity
    confidence: float = Field(ge=0.0, le=1.0)
    affected_lines: list[int] = Field(default_factory=list, max_length=50)
    reason: str = Field(min_length=1, max_length=2000)
    suggested_tsql_fix: str | None = None


def audit_format() -> dict[str, Any]:
    """JSON Schema for Ollama's ``format``: every property required so the grammar always emits all keys."""
    schema = AuditVerdict.model_json_schema()
    schema["required"] = list(schema["properties"].keys())
    return schema
