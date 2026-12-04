"""Graph snapshots: JSON (de)serialization and the HITS golden file.

``graph_to_dict`` / ``graph_from_dict`` round-trip a ``SpireGraph`` exactly: set-valued attributes are
written as sorted lists with their key listed under ``"sets"`` so they come back as sets. Used by the API
workspace (M8) and by ``tests/fixtures/expected/hits_scores.json`` (``pytest --update-golden``).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import networkx as nx

from spire.graph.model import SpireGraph

FORMAT = "spire-graph/1"


def _jsonable(attrs: dict) -> tuple[dict, list[str]]:
    out, sets = {}, []
    for k, v in attrs.items():
        if isinstance(v, (set, frozenset)):
            out[k] = sorted(v, key=lambda x: (x is None, str(x)))
            sets.append(k)
        else:
            out[k] = v
    return out, sorted(sets)


def graph_to_dict(sg: SpireGraph) -> dict[str, Any]:
    nodes, edges = [], []
    for n, d in sorted(sg.g.nodes(data=True)):
        attrs, sets = _jsonable(d)
        nodes.append({"attrs": attrs, "sets": sets} if sets else {"attrs": attrs})
    for u, v, k, d in sorted(sg.g.edges(keys=True, data=True), key=lambda e: (e[0], e[1], e[2])):
        attrs, sets = _jsonable(d)
        rec = {"source": u, "target": v, "key": k, "attrs": attrs}
        if sets:
            rec["sets"] = sets
        edges.append(rec)
    graph_attrs, _ = _jsonable(dict(sg.g.graph))
    return {"format": FORMAT, "graph": graph_attrs, "nodes": nodes, "edges": edges}


def graph_from_dict(data: dict[str, Any]) -> SpireGraph:
    if data.get("format") != FORMAT:
        raise ValueError(f"not a {FORMAT} snapshot")
    g = nx.MultiDiGraph(**data.get("graph", {}))
    for rec in data["nodes"]:
        attrs = dict(rec["attrs"])
        for k in rec.get("sets", ()):
            attrs[k] = set(attrs[k])
        g.add_node(attrs["id"], **attrs)
    for rec in data["edges"]:
        attrs = dict(rec["attrs"])
        for k in rec.get("sets", ()):
            attrs[k] = set(attrs[k])
        g.add_edge(rec["source"], rec["target"], key=rec["key"], **attrs)
    return SpireGraph(g)


def save_graph(sg: SpireGraph, path: str | Path) -> None:
    Path(path).write_text(json.dumps(graph_to_dict(sg), indent=1, default=str), encoding="utf-8")


def load_graph(path: str | Path) -> SpireGraph:
    return graph_from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def hits_snapshot(sg: SpireGraph, *, digits: int = 6) -> dict[str, dict[str, float]]:
    """``{node_id: {"authority": a, "hub": h}}`` for nodes with a non-zero score (rounded)."""
    out = {}
    for n, d in sorted(sg.g.nodes(data=True)):
        a, h = round(d.get("hits_authority", 0.0), digits), round(d.get("hits_hub", 0.0), digits)
        if a or h:
            out[n] = {"authority": a, "hub": h}
    return out


__all__ = ["graph_from_dict", "graph_to_dict", "hits_snapshot", "load_graph", "save_graph"]
