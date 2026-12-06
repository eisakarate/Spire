"""Search: ``GET /api/search?q=&mode=&types=&func_types=&flags=&limit=`` (PLAN.md §4.7, §9.7).

``mode`` is ``hybrid`` (default), ``exact``, ``lexical`` or ``semantic``. Exact mode also matches synonyms
and returns their target. Without embeddings (Ollama offline) hybrid falls back to lexical with a
``notice``; an explicit ``mode=semantic`` answers 503 with the notice.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import JSONResponse

from spire.vector.qdrant_store import SearchFilters

from .deps import get_state
from .state import AppState

router = APIRouter(prefix="/api", tags=["search"])
MODES = ("hybrid", "exact", "lexical", "semantic")


def _csv(v: str | None) -> list[str]:
    return [p.strip() for p in (v or "").split(",") if p.strip()]


@router.get("/search")
async def search(q: str = Query("", max_length=500), mode: str = "hybrid", types: str | None = None,
                 func_types: str | None = None, flags: str | None = None,
                 limit: int = Query(10, ge=1, le=100), state: AppState = Depends(get_state)) -> Any:
    state.require_batch1()
    if mode not in MODES:
        raise HTTPException(422, f"mode must be one of {', '.join(MODES)}")
    try:
        filters = SearchFilters(types=_csv(types), func_types=_csv(func_types), flags=_csv(flags))
        filters.conditions()          # validates flag names
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    if state.store.vector_size() is None:
        return {"query": q, "mode": mode, "notice": "the search index is empty (indexing was skipped)", "hits": []}
    if not q.strip():
        ids = state.store.find(filters)[:limit]
        hits = [{"node_id": n, "match": "filter",
                 "payload": {k: v for k, v in (state.store.get(n) or {}).items() if k not in ("text", "chunk")}}
                for n in ids]
        return {"query": q, "mode": "filter", "notice": None, "hits": hits}
    res = await state.store.search(q, mode=mode, embedder=state.embedder(), filters=filters, limit=limit)  # type: ignore[arg-type]
    body = {"query": q, "mode": res.mode, "notice": res.notice, "hits": [h.to_dict() for h in res.hits]}
    if mode == "semantic" and res.notice:
        return JSONResponse(body, status_code=503)
    return body
