"""Background jobs with replayable Server-Sent Events (PLAN.md §4.7).

A ``Job`` records every event it emits. ``GET /api/jobs/{id}/events`` replays them from the start and then
follows the live tail until the job finishes, so a client that connects late (or reconnects) still sees
the whole ordered sequence. The last event is always ``complete`` or ``error``.
"""

from __future__ import annotations

import asyncio
import json
import logging
import traceback
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

log = logging.getLogger("spire.api.jobs")

TERMINAL = ("complete", "error")


def sse(name: str, data: Any, event_id: int | None = None) -> str:
    """One SSE frame (``event:`` + single-line JSON ``data:``)."""
    head = f"id: {event_id}\n" if event_id is not None else ""
    return f"{head}event: {name}\ndata: {json.dumps(data, default=str)}\n\n"


@dataclass
class Job:
    id: str
    kind: str
    events: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    finished: bool = False
    task: asyncio.Task | None = field(default=None, repr=False)
    _cond: asyncio.Condition = field(default_factory=asyncio.Condition, repr=False)

    async def emit(self, name: str, data: dict[str, Any] | None = None) -> None:
        async with self._cond:
            if self.finished:
                return
            self.events.append((name, data or {}))
            if name in TERMINAL:
                self.finished = True
            self._cond.notify_all()

    async def stream(self) -> AsyncIterator[str]:
        i = 0
        while True:
            async with self._cond:
                await self._cond.wait_for(lambda: i < len(self.events) or self.finished)
                batch = self.events[i:]
            for name, data in batch:
                yield sse(name, data, i)
                i += 1
            if self.finished and i >= len(self.events):
                return

    @property
    def status(self) -> str:
        if not self.finished:
            return "running"
        return "error" if self.events and self.events[-1][0] == "error" else "complete"

    def summary(self) -> dict[str, Any]:
        return {"job_id": self.id, "kind": self.kind, "status": self.status, "events": len(self.events)}


class JobManager:
    def __init__(self, keep: int = 200) -> None:
        self.jobs: dict[str, Job] = {}
        self.keep = keep

    def create(self, kind: str) -> Job:
        job = Job(uuid.uuid4().hex[:12], kind)
        self.jobs[job.id] = job
        if len(self.jobs) > self.keep:      # forget the oldest finished jobs
            for jid in [j.id for j in self.jobs.values() if j.finished][: len(self.jobs) - self.keep]:
                del self.jobs[jid]
        return job

    def get(self, job_id: str) -> Job | None:
        return self.jobs.get(job_id)

    def start(self, job: Job, work: Callable[[Job], Awaitable[dict[str, Any] | None]]) -> Job:
        """Run ``work(job)`` in the background; its return value becomes the ``complete`` payload."""

        async def runner() -> None:
            try:
                result = await work(job)
                await job.emit("complete", result or {})
            except asyncio.CancelledError:
                await job.emit("error", {"message": "cancelled"})
                raise
            except Exception as e:  # noqa: BLE001 - reported to the client as an SSE error
                log.error("job %s (%s) failed: %s", job.id, job.kind, traceback.format_exc())
                await job.emit("error", {"message": f"{type(e).__name__}: {e}"})

        job.task = asyncio.create_task(runner(), name=f"job-{job.kind}-{job.id}")
        return job

    async def shutdown(self) -> None:
        tasks = [j.task for j in self.jobs.values() if j.task and not j.task.done()]
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


__all__ = ["Job", "JobManager", "sse"]
