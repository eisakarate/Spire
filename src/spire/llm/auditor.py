"""Ollama auditor: one blast-radius node × one event → ``AuditRecord`` (PLAN.md §4.6, §9.4–9.5, §9.8).

``Auditor.prepare`` slices the candidate, builds the prompt and the cache key; ``Auditor.run`` streams the
answer and applies the §9.5 failure policy:

=================================================  =============================================================
failure                                            handling
=================================================  =============================================================
``done_reason: "length"`` or invalid output        one retry with ``num_predict × 1.5`` (capped), then
                                                   ``unparsed`` with the heuristic kept
connect error / connect timeout / HTTP 503         backoff ``queue.backoff_s`` (``max_retries`` times), then
                                                   ``pending_ollama`` (the queue keeps the item)
read timeout or ``generate_total_s`` exceeded      ``failed{kind: timeout}``
HTTP 404 / model not found                         ``pending_ollama{kind: model_missing}``
other HTTP errors                                  ``failed{kind: http, status}``
``prompt_eval_count > num_ctx − num_predict``      one retry with a 20 % smaller candidate budget, flagged
                                                   ``context_overflow_retry``
=================================================  =============================================================

Events go to ``emit(name, data)``: ``audit_started``, ``severity`` (as soon as the streamed JSON has it),
``reason_delta``, then ``verdict`` (the record) or ``audit_error``.

Application candidates (C# / Python, §10.5) are sliced with ``slice_app`` (a class or module also gets its
members' statements), prompted with the app template, and their ``suggested_app_fix`` is syntax-checked in
their language.

Cache key = sha256 of (event id, node id, model, model digest, ``PROMPT_VERSION``, options hash, sha of the
prompt). A cache hit returns a copy with ``cached: true`` and no HTTP call.
"""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

import httpx

from spire.config import OllamaSettings
from spire.llm import payloads
from spire.llm.budget import OVERFLOW_SHRINK, Calibrator, estimate_tokens, overflowed
from spire.llm.ollama_client import (
    OllamaClient,
    OllamaHTTPError,
    OllamaModelMissing,
    OllamaUnavailable,
)
from spire.llm.prompts import PROMPT_VERSION, AuditPrompt, build_prompt
from spire.llm.schema import AuditRecord, VerdictError, parse_verdict
from spire.llm.slicer import SliceResult, number_lines, slice_app, slice_program
from spire.llm.stream_extract import StreamExtractor

Emit = Callable[[str, dict[str, Any]], Awaitable[None] | None]
TRUNCATED_CONFIDENCE = 0.6
MAX_NUM_PREDICT = 4096


async def _emit(emit: Emit | None, name: str, data: dict[str, Any]) -> None:
    if emit is None:
        return
    r = emit(name, data)
    if inspect.isawaitable(r):
        await r


def _ms(ns: Any) -> int | None:
    return int(ns) // 1_000_000 if isinstance(ns, (int, float)) else None


@dataclass
class AuditRequest:
    event_id: str
    node_id: str
    prompt: AuditPrompt
    line_range: tuple[int, int]
    heuristic_severity: str
    cache_key: str
    budget_tokens: int
    language: str | None = None             # csharp | python for application candidates

    @property
    def messages(self) -> list[dict[str, str]]:
        return self.prompt.messages

    @property
    def candidate(self) -> SliceResult:
        return self.prompt.candidate


class Auditor:
    def __init__(self, settings: OllamaSettings, client: OllamaClient | None, sg: Any, model: Any, *,
                 audit_model: str | None = None, model_digest: str = "", cache: dict[str, AuditRecord] | None = None,
                 calibrator: Calibrator | None = None, sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
                 total_timeout_s: float | None = None) -> None:
        self.settings = settings
        self.client = client
        self.sg = sg
        self.model = model
        self.audit_model = audit_model or settings.models.audit
        self.model_digest = model_digest
        self.cache: dict[str, AuditRecord] = {} if cache is None else cache
        self.calibrator = calibrator or Calibrator(settings.budget.chars_per_token)
        self.sleep = sleep
        self.total_timeout_s = total_timeout_s or settings.timeouts.generate_total_s
        self.options_hash = payloads.options_hash(settings)

    # ------------------------------------------------------------------ preparation
    def _candidate(self, br: Any, node_id: str, budget: int, force: bool = False) -> tuple[SliceResult, tuple[int, int]]:
        node = self.sg.node(node_id)
        short = node_id.split(":", 1)[1]
        ev = br.event
        targets = set(br.affected) | {ev.target}
        priority = {n for k in ("literal_type_conflict", "positional_count_mismatch", "param_type_conflict")
                    for n in br.node(node_id).evidence.get(k, ())}
        cpt = self.calibrator.chars_per_token
        app = getattr(self.model, "app", None)
        if app and node_id in app.nodes:
            a = app.nodes[node_id]
            imp = br.node(node_id)
            statements = list(a.statements)
            for child in app.children(node_id):
                statements += app.nodes[child].statements
            targets |= {n for p in imp.paths for n in p.nodes if n != node_id}
            priority |= {n for k in ("signature_change", "param_count_mismatch", "mapped_column_missing",
                                     "clr_type_mismatch", "orm_type_mismatch", "output_column_removed",
                                     "missing_required_column", "null_write_risk")
                         for n in imp.evidence.get(k, ())}
            res = slice_app(a, targets, budget_tokens=budget, context_lines=self.settings.budget.context_lines,
                            chars_per_token=cpt, priority_lines=priority,
                            target_label=ev.target.split(":", 1)[1], force=force, statements=statements)
            return res, (a.start_line, a.end_line)
        if short in self.model.catalog.programs:
            info = self.model.catalog.programs[short]
            res = slice_program(self.model, node_id, targets, budget_tokens=budget,
                                context_lines=self.settings.budget.context_lines, chars_per_token=cpt,
                                priority_lines=priority, target_label=ev.target.split(":", 1)[1], force=force)
            return res, (info.start_line, info.end_line)
        # computed columns, constraints: a one-line definition
        text = node.get("definition") or node.get("computed_expr") or node.get("expression") or short
        start = int(node.get("start_line") or 1)
        lines = {start + i: t for i, t in enumerate(str(text).split("\n"))}
        body = number_lines(lines)
        return (SliceResult(body, [(start, max(lines))], False, False, estimate_tokens(body, cpt),
                            self.settings.budget.context_lines), (start, max(lines)))

    def cache_key(self, event_id: str, node_id: str, prompt: AuditPrompt) -> str:
        material = json.dumps([event_id, node_id, self.audit_model, self.model_digest, PROMPT_VERSION,
                               self.options_hash, hashlib.sha256(json.dumps(prompt.messages).encode()).hexdigest()])
        return hashlib.sha256(material.encode()).hexdigest()

    def prepare(self, br: Any, node_id: str, *, budget_tokens: int | None = None) -> AuditRequest:
        budget = budget_tokens or self.settings.budget.candidate_tokens
        cand, rng = self._candidate(br, node_id, budget)
        prompt = build_prompt(self.sg, self.model, br, node_id, cand, chars_per_token=self.calibrator.chars_per_token)
        return AuditRequest(br.event.id, node_id, prompt, rng, br.node(node_id).severity,
                            self.cache_key(br.event.id, node_id, prompt), budget,
                            self.sg.node(node_id).get("language"))

    def _record(self, req: AuditRequest, status: str, **kw: Any) -> AuditRecord:
        return AuditRecord(event_id=req.event_id, node_id=req.node_id, status=status,  # type: ignore[arg-type]
                           source=kw.pop("source", "heuristic"), heuristic_severity=req.heuristic_severity,
                           model=self.audit_model, model_digest=self.model_digest, prompt_version=PROMPT_VERSION,
                           options_hash=self.options_hash, cache_key=req.cache_key,
                           sliced_ranges=req.candidate.kept if req.candidate.sliced else None,
                           context_truncated=req.candidate.truncated, **kw)

    # ------------------------------------------------------------------ one streamed attempt
    async def _stream(self, req: AuditRequest, num_predict: int, emit: Emit | None, *, emit_events: bool) -> tuple[StreamExtractor, dict[str, Any]]:
        assert self.client is not None
        ex = StreamExtractor()
        final: dict[str, Any] = {}
        async with asyncio.timeout(self.total_timeout_s):
            async for chunk in self.client.chat_stream(self.audit_model, req.messages, num_predict=num_predict):
                piece = (chunk.get("message") or {}).get("content") or ""
                if piece:
                    for name, value in ex.feed(piece):
                        if emit_events:
                            key = "severity" if name == "severity" else "text"
                            await _emit(emit, name, {"event_id": req.event_id, "node_id": req.node_id, key: value})
                if chunk.get("done"):
                    final = chunk
        return ex, final

    async def _connect_retrying(self, req: AuditRequest, num_predict: int, emit: Emit | None, emit_events: bool):
        backoff = list(self.settings.queue.backoff_s) or [1.0]
        retries = self.settings.queue.max_retries
        for attempt in range(retries + 1):
            try:
                return await self._stream(req, num_predict, emit, emit_events=emit_events)
            except OllamaUnavailable:
                if attempt >= retries:
                    raise
                await self.sleep(backoff[min(attempt, len(backoff) - 1)])
            except OllamaHTTPError as e:
                if e.status == 503 and attempt < retries:
                    await self.sleep(backoff[min(attempt, len(backoff) - 1)])
                    continue
                if e.status == 503:
                    raise OllamaUnavailable(str(e)) from e
                raise
        raise AssertionError("unreachable")  # pragma: no cover

    # ------------------------------------------------------------------ public
    async def run(self, req: AuditRequest, emit: Emit | None = None, *, br: Any = None) -> AuditRecord:
        hit = self.cache.get(req.cache_key)
        if hit is not None:
            rec = hit.model_copy(update={"cached": True})
            await _emit(emit, "verdict", rec.model_dump(mode="json"))
            return rec
        base = {"event_id": req.event_id, "node_id": req.node_id}
        await _emit(emit, "audit_started", {**base, "heuristic_severity": req.heuristic_severity,
                                             "sliced_ranges": req.candidate.kept if req.candidate.sliced else None})
        if self.client is None:
            rec = self._record(req, "pending_ollama", error={"kind": "offline"})
            await _emit(emit, "audit_error", {**base, "kind": "offline", "status": rec.status})
            return rec
        num_predict = self.settings.chat.num_predict
        flags: list[str] = []
        warnings: list[str] = []
        attempts = 0
        overflow_retried = False
        format_retried = False
        while True:
            attempts += 1
            try:
                ex, final = await self._connect_retrying(req, num_predict, emit, emit_events=attempts == 1)
            except OllamaUnavailable as e:
                rec = self._record(req, "pending_ollama", error={"kind": "unavailable", "message": str(e)[:300]},
                                   attempts=attempts)
                await _emit(emit, "audit_error", {**base, "kind": "unavailable", "status": rec.status})
                return rec
            except OllamaModelMissing as e:
                rec = self._record(req, "pending_ollama", error={"kind": "model_missing", "message": str(e)[:300],
                                                                  "hint": "python -m scripts.setup_env --pull-models"},
                                   attempts=attempts)
                await _emit(emit, "audit_error", {**base, "kind": "model_missing", "status": rec.status})
                return rec
            except (httpx.ReadTimeout, TimeoutError) as e:
                rec = self._record(req, "failed", error={"kind": "timeout", "message": type(e).__name__},
                                   attempts=attempts)
                await _emit(emit, "audit_error", {**base, "kind": "timeout", "status": rec.status})
                return rec
            except OllamaHTTPError as e:
                rec = self._record(req, "failed", error={"kind": "http", "status": e.status, "message": e.body[:300]},
                                   attempts=attempts)
                await _emit(emit, "audit_error", {**base, "kind": "http", "status": rec.status})
                return rec
            pec = final.get("prompt_eval_count")
            prompt_chars = sum(len(m["content"]) for m in req.messages)
            self.calibrator.observe(prompt_chars, pec)
            if overflowed(pec, self.settings, num_predict) and not overflow_retried and br is not None:
                overflow_retried = True
                flags.append("context_overflow_retry")
                cand, _ = self._candidate(br, req.node_id, int(req.budget_tokens * OVERFLOW_SHRINK), force=True)
                prompt = build_prompt(self.sg, self.model, br, req.node_id, cand,
                                      chars_per_token=self.calibrator.chars_per_token)
                req = AuditRequest(req.event_id, req.node_id, prompt, req.line_range, req.heuristic_severity,
                                   req.cache_key, int(req.budget_tokens * OVERFLOW_SHRINK), req.language)
                continue
            truncated = final.get("done_reason") == "length"
            try:
                if truncated:
                    raise VerdictError("generation hit num_predict")
                cap = TRUNCATED_CONFIDENCE if req.candidate.truncated else 1.0
                verdict, w, fl = parse_verdict(ex.text, line_range=req.line_range, max_confidence=cap,
                                               language=req.language)
            except VerdictError as e:
                if not format_retried:
                    format_retried = True
                    warnings.append(f"retry: {e}"[:300])
                    num_predict = min(MAX_NUM_PREDICT, int(num_predict * 1.5))
                    continue
                rec = self._record(req, "unparsed", error={"kind": "unparsed", "message": str(e)[:300],
                                                            "raw": ex.text[:500]},
                                   flags=flags, warnings=warnings, attempts=attempts, prompt_eval_count=pec,
                                   eval_count=final.get("eval_count"))
                await _emit(emit, "audit_error", {**base, "kind": "unparsed", "status": rec.status})
                return rec
            rec = self._record(req, "done", source="llm", verdict=verdict, flags=flags + fl, warnings=warnings + w,
                               attempts=attempts, prompt_eval_count=pec, eval_count=final.get("eval_count"),
                               load_ms=_ms(final.get("load_duration")), prompt_ms=_ms(final.get("prompt_eval_duration")),
                               eval_ms=_ms(final.get("eval_duration")))
            self.cache[req.cache_key] = rec
            await _emit(emit, "verdict", rec.model_dump(mode="json"))
            return rec

    async def audit(self, br: Any, node_id: str, emit: Emit | None = None) -> AuditRecord:
        return await self.run(self.prepare(br, node_id), emit, br=br)


__all__ = ["AuditRequest", "Auditor", "Emit", "TRUNCATED_CONFIDENCE"]
