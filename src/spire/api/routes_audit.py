"""Audit routes (PLAN.md §4.7, §9.5).

- ``GET /api/events/{id}/audit/{node_id}`` (SSE): ``audit_started`` → ``severity`` → ``reason_delta``… →
  ``verdict`` (the ``AuditRecord``), or ``audit_error``; ``?refresh=true`` bypasses the cache.
- ``POST /api/events/{id}/audit-all`` → ``{job_id}``; the job streams ``queued{order}``, the per-item events,
  ``progress{done,total}`` and ``pending_ollama{remaining}``.
- ``GET /api/events/{id}/audits``: the latest record per audited node.
- ``GET /api/audit/queue`` / ``POST /api/audit/queue/resume``.
"""

from __future__ import annotations

import asyncio
from typing import Any

from fastapi import APIRouter, Body, Depends

from .deps import get_state, sse_response
from .jobs import sse
from .state import AppState, NotFound

router = APIRouter(prefix="/api", tags=["audit"])
_DONE = object()


@router.get("/events/{event_id}/audit/{node_id}")
async def audit(event_id: str, node_id: str, refresh: bool = False, state: AppState = Depends(get_state)):
    br = state.radius(event_id)          # 404 / 409 before the stream starts
    if node_id not in br:
        raise NotFound(f"{node_id} is not in the blast radius of {event_id}")
    q: asyncio.Queue = asyncio.Queue()

    async def emit(name: str, data: dict[str, Any]) -> None:
        await q.put((name, data))

    async def work() -> None:
        try:
            await state.audit_one(event_id, node_id, emit, refresh=refresh)
        except Exception as e:  # noqa: BLE001 - reported in-band
            await q.put(("audit_error", {"event_id": event_id, "node_id": node_id, "kind": "internal",
                                         "message": f"{type(e).__name__}: {e}"}))
        finally:
            await q.put(_DONE)

    async def gen():
        task = asyncio.create_task(work())
        i = 0
        try:
            while (item := await q.get()) is not _DONE:
                yield sse(item[0], item[1], i)
                i += 1
        finally:
            if not task.done():
                task.cancel()

    return sse_response(gen())


@router.post("/events/{event_id}/audit-all", status_code=202)
async def audit_all(event_id: str, node_ids: list[str] | None = Body(None, embed=True),
                    state: AppState = Depends(get_state)) -> dict[str, Any]:
    br = state.radius(event_id)
    state.require_auditor()
    if node_ids:
        missing = [n for n in node_ids if n not in br]
        if missing:
            raise NotFound(f"not in the blast radius of {event_id}: {', '.join(missing)}")
    job = state.jobs.create("audit-all")
    state.jobs.start(job, lambda j: state.audit_all(j, event_id, node_ids or None))
    return {"job_id": job.id, "event_id": event_id, "total": len(node_ids or br.nodes)}


@router.get("/events/{event_id}/audits")
async def audits(event_id: str, state: AppState = Depends(get_state)) -> dict[str, Any]:
    return {"event_id": event_id, "records": state.audit_records(event_id)}


@router.get("/audit/queue")
async def queue(state: AppState = Depends(get_state)) -> dict[str, Any]:
    return state.queue_snapshot()


@router.post("/audit/queue/resume", status_code=202)
async def resume(state: AppState = Depends(get_state)) -> dict[str, Any]:
    pending = state.pending_count()
    job = state.resume()
    return {"job_id": job.id, "pending": pending, "ollama": state.ollama_status}
