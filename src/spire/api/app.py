"""FastAPI application (PLAN.md §4.7, §9.6).

    uvicorn spire.api.app:app --reload            # real services (Ollama + Qdrant)
    SPIRE_FAKE_SERVICES=1 uvicorn spire.api.app:app   # in-memory Qdrant, hash embedder, canned LLM

Lifespan:

1. load settings (a validation error fails startup);
2. build the services (an ``OllamaClient``; Qdrant, or an in-memory fallback);
3. run the Ollama preflight as a **background task**, so startup never blocks or fails on Ollama;
4. start the health poller (``queue.health_poll_s``). On a transition to usable it resumes parked audits
   (``auto_resume``) and backfills ``pending_embeddings`` points.

``create_app(...)`` takes the same injection points as ``AppState`` (tests pass a ``FakeOllama`` they can
switch offline, and ``poll=False`` so the poller does not race the assertions).
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .state import AppState, Conflict, NotFound

log = logging.getLogger("spire.api")
STATIC_DIR = Path(__file__).resolve().parents[1] / "static"


async def _poller(state: AppState, interval: float, sleep=asyncio.sleep) -> None:
    while True:
        await sleep(interval)
        try:
            await state.refresh_ollama()
        except Exception as e:  # noqa: BLE001 - keep polling
            log.warning("health poll failed: %s", e)


def create_app(*, poll: bool = True, preflight: bool = True, **state_kw: Any) -> FastAPI:
    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        state = AppState(**state_kw)
        app.state.spire = state
        tasks: list[asyncio.Task] = []
        if preflight:
            tasks.append(asyncio.create_task(state.refresh_ollama(), name="preflight"))
        if poll:
            tasks.append(asyncio.create_task(_poller(state, state.settings.ollama.queue.health_poll_s),
                                             name="health-poller"))
        app.state.background = tasks
        try:
            yield
        finally:
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            await state.aclose()

    app = FastAPI(title="Spire", version="0.1.0", lifespan=lifespan,
                  description="T-SQL change-impact cascade analyzer")

    @app.exception_handler(Conflict)
    async def _conflict(_: Request, exc: Conflict) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, status_code=409)

    @app.exception_handler(NotFound)
    async def _not_found(_: Request, exc: NotFound) -> JSONResponse:
        return JSONResponse({"detail": exc.args[0] if exc.args else "not found"}, status_code=404)

    from . import routes_audit, routes_health, routes_impact, routes_ingest, routes_search

    for mod in (routes_health, routes_ingest, routes_search, routes_impact, routes_audit):
        app.include_router(mod.router)

    @app.get("/", include_in_schema=False, response_model=None)
    async def index() -> FileResponse | HTMLResponse:
        page = STATIC_DIR / "index.html"
        if page.is_file():
            return FileResponse(page)
        return HTMLResponse("<!doctype html><title>Spire</title><p>Spire API is running, but the UI files are missing. "
                            "See <a href='/docs'>/docs</a>.</p>")

    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    return app


def __getattr__(name: str) -> Any:
    """``spire.api.app:app`` for uvicorn, built on first access (so importing this module has no side effects)."""
    if name == "app":
        globals()["app"] = a = create_app()
        return a
    raise AttributeError(name)


__all__ = ["create_app"]
