"""Graph model (PLAN.md §4.2): a ``networkx.MultiDiGraph`` keyed by edge kind, direction provider → consumer.

``SpireGraph`` wraps the MultiDiGraph so that every node and edge is added through one place:

- node attributes always carry ``id``, ``kind``, ``partition`` (entity | program | alias), ``name``, ``schema``;
- an edge is identified by ``(provider, consumer, kind)``; adding it again **merges** attributes: sets
  (``lines``, ``clauses``, ``by`` …) are unioned, lists extended, booleans OR-ed, ``weight`` keeps the
  maximum. So one ``reads`` edge per (column, program) collects every line and clause.

Set-valued attributes stay Python sets in memory; ``snapshot.py`` turns them into sorted lists for JSON.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Iterator

import networkx as nx

ENTITY_KINDS = frozenset({"table", "column", "ocol", "temp"})
APP_KINDS = frozenset({"cs_class", "cs_method", "py_module", "py_class", "py_function"})   # §10: application code
PROGRAM_KINDS = frozenset({"view", "proc", "func", "trigger", "constraint"}) | APP_KINDS
ALIAS_KINDS = frozenset({"synonym"})

EDGE_KINDS = frozenset({
    "reads", "writes", "derives", "invokes", "exec_by", "produces", "computes", "schema_bound",
    "resolves_to", "references", "has_constraint", "has_column", "fires", "trigger_exec", "fk", "fk_rev",
    "app_maps_entity", "app_reads", "app_writes", "app_calls_proc", "app_contains",
})
# app dependency edges always point SQL → app (§4.2); app_contains (class / module → member) is structural
APP_EDGES = frozenset({"app_maps_entity", "app_reads", "app_writes", "app_calls_proc"})
STRUCTURAL_EDGES = frozenset({"produces", "resolves_to", "has_constraint", "has_column", "fk", "fk_rev",
                              "app_contains"})

# §5.1 edge weights (the per-path product in impact scores)
W_DEFAULT = 1.0
W_WILDCARD = 0.6
W_WEAK = 0.3          # dynamic SQL, ambiguous unqualified column, literal mentions


def partition_of(kind: str) -> str:
    if kind in ENTITY_KINDS:
        return "entity"
    if kind in PROGRAM_KINDS:
        return "program"
    if kind in ALIAS_KINDS:
        return "alias"
    raise ValueError(f"unknown node kind {kind!r}")


def _merge(old: Any, new: Any, key: str) -> Any:
    if old is None:
        return new
    if key == "weight":
        return max(old, new)
    if isinstance(old, set):
        return old | set(new)
    if isinstance(old, list):
        return old + [x for x in new if x not in old]
    if isinstance(old, dict):
        return {**old, **new}
    if isinstance(old, bool):
        return old or bool(new)
    return new


class SpireGraph:
    def __init__(self, g: nx.MultiDiGraph | None = None) -> None:
        self.g = g if g is not None else nx.MultiDiGraph()

    # --- building ---------------------------------------------------------------------------------------
    def add_node(self, node_id: str, kind: str, **attrs: Any) -> None:
        if node_id in self.g:
            for k, v in attrs.items():
                self.g.nodes[node_id][k] = _merge(self.g.nodes[node_id].get(k), v, k)
            return
        self.g.add_node(node_id, id=node_id, kind=kind, partition=partition_of(kind), **attrs)

    def add_edge(self, provider: str, consumer: str, kind: str, **attrs: Any) -> None:
        if kind not in EDGE_KINDS:
            raise ValueError(f"unknown edge kind {kind!r}")
        for end in (provider, consumer):
            if end not in self.g:
                raise KeyError(f"edge {kind} {provider} -> {consumer}: no node {end!r}")   # no phantom nodes
        if self.g.has_edge(provider, consumer, key=kind):
            data = self.g.edges[provider, consumer, kind]
            for k, v in attrs.items():
                data[k] = _merge(data.get(k), v, k)
            return
        attrs.setdefault("weight", W_DEFAULT)
        self.g.add_edge(provider, consumer, key=kind, kind=kind, **attrs)

    # --- queries ----------------------------------------------------------------------------------------
    def __contains__(self, node_id: str) -> bool:
        return node_id in self.g

    def node(self, node_id: str) -> dict:
        return self.g.nodes[node_id]

    def edge(self, provider: str, consumer: str, kind: str) -> dict | None:
        return self.g.edges[provider, consumer, kind] if self.g.has_edge(provider, consumer, key=kind) else None

    def nodes_of(self, *kinds: str) -> list[str]:
        return sorted(n for n, d in self.g.nodes(data=True) if d["kind"] in kinds)

    def edges_of(self, *kinds: str) -> Iterator[tuple[str, str, dict]]:
        for u, v, k, d in self.g.edges(keys=True, data=True):
            if k in kinds:
                yield u, v, d

    def consumers(self, node_id: str, *kinds: str) -> list[str]:
        return sorted({v for _, v, k in self.g.out_edges(node_id, keys=True) if not kinds or k in kinds})

    def providers(self, node_id: str, *kinds: str) -> list[str]:
        return sorted({u for u, _, k in self.g.in_edges(node_id, keys=True) if not kinds or k in kinds})

    def node_counts(self) -> Counter:
        return Counter(d["kind"] for _, d in self.g.nodes(data=True))

    def edge_counts(self) -> Counter:
        return Counter(k for _, _, k in self.g.edges(keys=True))

    def subgraph_kinds(self, *kinds: str) -> nx.DiGraph:
        """A simple DiGraph of the given edge kinds (weights: max over parallel kinds)."""
        out = nx.DiGraph()
        out.add_nodes_from(self.g.nodes(data=True))
        for u, v, d in self.edges_of(*kinds):
            w = d.get("weight", W_DEFAULT)
            if out.has_edge(u, v):
                out[u][v]["weight"] = max(out[u][v]["weight"], w)
            else:
                out.add_edge(u, v, weight=w)
        return out


__all__ = ["ALIAS_KINDS", "APP_EDGES", "APP_KINDS", "EDGE_KINDS", "ENTITY_KINDS", "PROGRAM_KINDS", "STRUCTURAL_EDGES", "SpireGraph",
           "W_DEFAULT", "W_WEAK", "W_WILDCARD", "partition_of"]
