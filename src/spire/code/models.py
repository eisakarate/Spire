"""Application-code results (PLAN.md §4.2, §10).

- ``AppNode``: one C# class / method or Python module / class / function. Ids keep source case
  (``cs_method:SpireSales.Data.OrderRepository.CountShipped``, ``py_function:order_service.open_orders``).
- ``AppRef``: one dependency of an app node on a SQL node. Edges always point **SQL → app** (provider →
  consumer). ``confidence_source`` sets the weight: ``orm`` 1.0, ``embedded_sql`` 0.85, ``heuristic`` 0.5.
- ``CodeStatement``: a line span of the node with the SQL refs it touches (used by the slicer, §10.5).
- ``AppModel``: everything one scan produced, with ``app_contains`` structure and warnings.

Scanners never create SQL nodes: a SQL name that does not resolve goes to the node's ``unresolved_refs``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from spire.sql.lineage import Comparison

APP_NODE_KINDS = ("cs_class", "cs_method", "py_module", "py_class", "py_function")
APP_EDGE_KINDS = ("app_maps_entity", "app_reads", "app_writes", "app_calls_proc")
CONFIDENCE_WEIGHTS = {"orm": 1.0, "embedded_sql": 0.85, "heuristic": 0.5}
SQL_REF_PREFIXES = ("table:", "column:", "view:", "func:", "proc:", "ocol:")


@dataclass
class CodeStatement:
    start_line: int
    end_line: int
    kind: str                                   # mapping | orm_query | orm_write | sql | proc_call | row_access
    refs: set[str] = field(default_factory=set)
    api: str = ""


@dataclass
class AppRef:
    kind: str                                   # app_maps_entity | app_reads | app_writes | app_calls_proc
    source: str                                 # SQL node id (provider)
    target: str                                 # app node id (consumer)
    confidence_source: str                      # orm | embedded_sql | heuristic
    api: str = ""
    lines: set[int] = field(default_factory=set)
    attrs: dict[str, Any] = field(default_factory=dict)

    @property
    def weight(self) -> float:
        return CONFIDENCE_WEIGHTS[self.confidence_source]

    @property
    def key(self) -> tuple[str, str, str]:
        return (self.kind, self.source, self.target)

    def merge(self, other: AppRef) -> None:
        """Fold a duplicate edge in: the strongest evidence wins, lines and attributes accumulate."""
        if other.weight > self.weight:
            self.confidence_source, self.api = other.confidence_source, other.api
        self.lines |= other.lines
        for k, v in other.attrs.items():
            cur = self.attrs.get(k)
            if isinstance(v, bool):
                self.attrs[k] = bool(cur) or v
            elif isinstance(v, (set, frozenset)):
                self.attrs[k] = set(cur or ()) | set(v)
            elif cur is None:
                self.attrs[k] = v


@dataclass
class AppNode:
    id: str
    kind: str                                   # one of APP_NODE_KINDS
    language: str                               # csharp | python
    name: str                                   # short display name
    file_path: str
    start_line: int
    end_line: int
    signature: str = ""
    parent: str | None = None
    framework_tags: set[str] = field(default_factory=set)
    class_role: str | None = None               # entity | context | repository | other (classes only)
    definition: str = ""
    unresolved_refs: list[str] = field(default_factory=list)
    flags: set[str] = field(default_factory=set)            # needs_review, dynamic_unresolved, select_star_entity…
    statements: list[CodeStatement] = field(default_factory=list)
    comparisons: list[Comparison] = field(default_factory=list)
    queries: list[Any] = field(default_factory=list)        # embedded_sql.EmbeddedQuery

    @property
    def partition(self) -> str:
        return "program"

    def unresolved(self, ref: str) -> None:
        if ref not in self.unresolved_refs:
            self.unresolved_refs.append(ref)


@dataclass
class AppModel:
    nodes: dict[str, AppNode] = field(default_factory=dict)
    refs: dict[tuple[str, str, str], AppRef] = field(default_factory=dict)
    contains: set[tuple[str, str]] = field(default_factory=set)     # (parent id, child id)
    files: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def add_node(self, node: AppNode) -> AppNode:
        self.nodes[node.id] = node
        if node.parent:
            self.contains.add((node.parent, node.id))
        return node

    def add_ref(self, ref: AppRef) -> AppRef:
        cur = self.refs.get(ref.key)
        if cur is None:
            self.refs[ref.key] = ref
            return ref
        cur.merge(ref)
        return cur

    def edges(self, kind: str | None = None, *, source: str | None = None, target: str | None = None) -> list[AppRef]:
        return [r for r in self.refs.values()
                if (kind is None or r.kind == kind) and (source is None or r.source == source)
                and (target is None or r.target == target)]

    def edge(self, kind: str, source: str, target: str) -> AppRef | None:
        return self.refs.get((kind, source, target))

    def node(self, ref: str) -> AppNode:
        """By id, or by unique id suffix (``OrderRepository.CountShipped``)."""
        if ref in self.nodes:
            return self.nodes[ref]
        hits = [n for i, n in self.nodes.items() if i.split(":", 1)[1].endswith(ref)]
        if len(hits) != 1:
            raise KeyError(ref)
        return hits[0]

    def children(self, parent: str) -> list[str]:
        return sorted(c for p, c in self.contains if p == parent)

    def __bool__(self) -> bool:
        return bool(self.nodes)


__all__ = ["APP_EDGE_KINDS", "APP_NODE_KINDS", "CONFIDENCE_WEIGHTS", "SQL_REF_PREFIXES", "AppModel", "AppNode",
           "AppRef", "CodeStatement"]
