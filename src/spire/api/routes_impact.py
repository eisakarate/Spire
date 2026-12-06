"""Graph and impact routes: summary, nodes, call graph, events, blast radius (PLAN.md §4.7)."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Query

from spire.graph.cascade import DECAY, MAX_HOPS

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
