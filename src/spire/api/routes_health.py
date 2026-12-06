"""Health and job routes: ``/api/health``, ``/api/health/ollama``, ``/api/jobs/{id}[/events]``."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException

from .deps import get_state, sse_response
from .state import AppState

router = APIRouter(prefix="/api", tags=["health"])


@router.get("/health")
async def health(state: AppState = Depends(get_state)) -> dict[str, Any]:
    return state.health()


@router.get("/health/ollama")
async def health_ollama(state: AppState = Depends(get_state)) -> dict[str, Any]:
    return state.ollama_health()


@router.post("/health/ollama/recheck")
async def recheck(state: AppState = Depends(get_state)) -> dict[str, Any]:
    """Re-run the preflight now (what the poller does every ``health_poll_s``)."""
    await state.refresh_ollama()
    out = state.ollama_health()
    out["resume_job"] = state.resume_job.id if state.resume_job else None
    return out


@router.get("/jobs/{job_id}")
async def job(job_id: str, state: AppState = Depends(get_state)) -> dict[str, Any]:
    j = state.jobs.get(job_id)
    if j is None:
        raise HTTPException(404, f"unknown job {job_id!r}")
    return j.summary()


@router.get("/jobs/{job_id}/events")
async def job_events(job_id: str, state: AppState = Depends(get_state)):
    j = state.jobs.get(job_id)
    if j is None:
        raise HTTPException(404, f"unknown job {job_id!r}")
    return sse_response(j.stream())
