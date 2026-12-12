"""Graph and impact routes: summary, nodes, call graph, events, blast radius (PLAN.md §4.7), graph view and
vector map (§11.1–11.2)."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query

from spire.graph.cascade import DECAY, MAX_HOPS

from .graph_view import LAYERS, PATH_KINDS, SEVERITIES

from .deps import get_state
from .state import AppState

router = APIRouter(prefix="/api", tags=["impact"])


@router.get("/summary")
async def summary(state: AppState = Depends(get_state)) -> dict[str, Any]:
    return state.summary()


@router.get("/nodes/{node_id}")
async def node(node_id: str, state: AppState = Depends(get_state)) -> dict[str, Any]:
    return state.node_card(node_id)


@router.get("/nodes/{node_id}/source")
async def node_source(node_id: str, event_id: str | None = None,
                      state: AppState = Depends(get_state)) -> dict[str, Any]:
    return state.source(node_id, event_id)


@router.get("/nodes/{node_id}/call-graph")
async def call_graph(node_id: str, depth: int = Query(3, ge=1, le=8),
                     state: AppState = Depends(get_state)) -> dict[str, Any]:
    return state.call_graph(node_id, depth)


@router.get("/events")
async def events(state: AppState = Depends(get_state)) -> dict[str, Any]:
    b2 = state.require_batch2()
    return {"events": state.event_summaries(), "warnings": b2.warnings}


@router.get("/events/{event_id}")
async def event(event_id: str, state: AppState = Depends(get_state)) -> dict[str, Any]:
    return state.event(event_id).to_dict()


@router.get("/events/{event_id}/blast-radius")
async def radius(event_id: str, max_hops: int = Query(MAX_HOPS, ge=1, le=10),
                 decay: float = Query(DECAY, gt=0.0, le=1.0), data_paths: bool = False,
                 state: AppState = Depends(get_state)) -> dict[str, Any]:
    return state.blast_radius_doc(event_id, max_hops=max_hops, decay=decay, data_paths=data_paths)


def _csv(name: str, raw: str | None, allowed: tuple[str, ...]) -> list[str]:
    if raw is None or not raw.strip():
        return list(allowed)
    vals = [x.strip() for x in raw.split(",") if x.strip()]
    bad = [v for v in vals if v not in allowed]
    if bad:
        raise HTTPException(422, f"unknown {name}: {', '.join(bad)} (allowed: {', '.join(allowed)})")
    return [v for v in allowed if v in vals]


@router.get("/events/{event_id}/graph-view")
async def graph_view(event_id: str, max_hops: int = Query(MAX_HOPS, ge=1, le=10),
                     decay: float = Query(DECAY, gt=0.0, le=1.0), data_paths: bool = False,
                     layers: str | None = None, path_kinds: str | None = None, severities: str | None = None,
                     via: bool = False, state: AppState = Depends(get_state)) -> dict[str, Any]:
    return state.graph_view(event_id, layers=_csv("layers", layers, LAYERS),
                            path_kinds=_csv("path_kinds", path_kinds, PATH_KINDS),
                            severities=_csv("severities", severities, SEVERITIES), via=via,
                            max_hops=max_hops, decay=decay, data_paths=data_paths)


@router.get("/events/{event_id}/vector-map")
async def vector_map(event_id: str, related: int | None = Query(None, ge=0, le=20),
                     limit: int | None = Query(None, ge=3, le=1000),
                     state: AppState = Depends(get_state)) -> dict[str, Any]:
    cfg = state.settings.vector_map
    return state.vector_map(event_id, related=cfg.related if related is None else related,
                            limit=cfg.limit if limit is None else limit)
