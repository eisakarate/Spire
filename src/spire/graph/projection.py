"""One-mode projection (refactored from the prototype's ``one_mode.py``): programs that share entities.

The program × entity matrix ``W`` comes from ``reads`` / ``writes`` edges (weight = edge weight; table
level folds columns into their table). Two programs are linked when they share an entity; the link weight
is ``Σ_shared w_a · w_b`` — the prototype's rule — i.e. ``W · Wᵀ`` without the diagonal.
"""

from __future__ import annotations

from typing import Iterable

import networkx as nx
import numpy as np

from spire.graph.model import SpireGraph
from spire.graph.ranking import adjacency


def program_entity_weights(sg: SpireGraph, *, level: str = "column", kinds: Iterable[str] = ("reads", "writes"),
                           programs: Iterable[str] | None = None,
                           entities: Iterable[str] | None = None) -> dict[str, dict[str, float]]:
    """``{program: {entity: weight}}`` over read/write edges. ``level``: column | table."""
    if level not in ("column", "table"):
        raise ValueError(level)
    keep_p = set(programs) if programs is not None else None
    keep_e = set(entities) if entities is not None else None
    rows: dict[str, dict[str, float]] = {}
    for u, v, d in sg.edges_of(*kinds):
        prog, ent = (v, u) if d["kind"] == "reads" else (u, v)
        if sg.node(prog)["partition"] != "program" or sg.node(ent)["partition"] != "entity":
            continue
        node = sg.node(ent)
        if level == "table":
            if node["kind"] in ("column", "temp") and node.get("table"):
                ent = node["table"]
            elif node["kind"] == "ocol":
                ent = node["owner"]
        elif node["kind"] == "table" or (node["kind"] == "temp" and node.get("temp_level") == "table"):
            continue   # object-level reads add nothing at column level
        if (keep_p is not None and prog not in keep_p) or (keep_e is not None and ent not in keep_e):
            continue
        w = float(d.get("weight", 1.0))
        row = rows.setdefault(prog, {})
        row[ent] = max(row.get(ent, 0.0), w)
    return dict(sorted(rows.items()))


def project_programs(sg: SpireGraph, *, level: str = "column", programs: Iterable[str] | None = None,
                     entities: Iterable[str] | None = None, min_weight: float = 0.0) -> nx.Graph:
    """Undirected program–program graph; edge attrs ``weight`` and ``shared`` (sorted entity ids)."""
    rows = program_entity_weights(sg, level=level, programs=programs, entities=entities)
    out = nx.Graph()
    for p in rows:
        out.add_node(p, **{k: sg.node(p).get(k) for k in ("kind", "name", "hits_hub", "hits_authority")})
    if not rows:
        return out
    W, ids, cols = adjacency(rows)
    P = (W @ W.T).tocoo()
    B = (W > 0).astype(np.int8)
    for i, j, w in zip(P.row, P.col, P.data):
        if i >= j or w <= min_weight:
            continue
        shared = B[i].multiply(B[j]).nonzero()[1]
        out.add_edge(ids[i], ids[j], weight=float(w), shared=sorted(cols[k] for k in shared))
    return out


__all__ = ["program_entity_weights", "project_programs"]
