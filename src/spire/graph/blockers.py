"""Blocker pass (PLAN.md §5.2): does the Batch 2 statement itself fail at deploy time?

Runs before the cascade BFS, on the Batch 1 graph.

=======================================  ===================================================================
event                                    blocked by
=======================================  ===================================================================
DROP_COLUMN, TYPE_CHANGE,                ``schema_bound`` dependents (SCHEMABINDING views / functions); DEFAULT /
NULLABILITY_TIGHTENED                    CHECK constraints on the column; computed columns using it; PK / UNIQUE
                                         / FK / INDEX containing it (key, INCLUDE, or the parent side of an FK)
RENAME_COLUMN, RENAME_TABLE              ``schema_bound`` dependents only; constraints, indexes and computed
                                         columns follow the rename and are reported as **info**
DROP_TABLE                               ``schema_bound`` dependents, incoming FKs (child tables)
DROP_CONSTRAINT (PK / UNIQUE)            FKs referencing the key columns
DROP_OBJECT                              ``schema_bound`` dependents of the view / function
=======================================  ===================================================================

Synonyms never block (they bind late). Each blocker is ``{node_id, reason, remediation_hint}``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from spire.graph.model import SpireGraph
from spire.sql.batch2_extractor import MutationEvent

_COLUMN_BLOCKING = frozenset({"DROP_COLUMN", "TYPE_CHANGE", "NULLABILITY_TIGHTENED"})
_REASON = {"DEFAULT": "DEFAULT_CONSTRAINT", "CHECK": "CHECK_CONSTRAINT", "PRIMARY_KEY": "PRIMARY_KEY",
           "UNIQUE": "UNIQUE_CONSTRAINT", "FOREIGN_KEY": "FOREIGN_KEY", "INDEX": "INDEX"}
_HINT = {
    "SCHEMABINDING": "drop or ALTER the schema-bound object without the column (or WITH SCHEMABINDING) first, "
                     "then recreate it",
    "DEFAULT_CONSTRAINT": "drop the default constraint first and recreate it afterwards if still wanted",
    "CHECK_CONSTRAINT": "drop the check constraint first and recreate it against the new column",
    "COMPUTED_COLUMN": "drop the computed column first and re-add it after the change",
    "PRIMARY_KEY": "drop the primary key (and the foreign keys referencing it) first, then recreate it",
    "UNIQUE_CONSTRAINT": "drop the unique constraint first, then recreate it",
    "FOREIGN_KEY": "drop the foreign key first, then recreate it on compatible columns",
    "INDEX": "drop the index first, then recreate it (INCLUDE columns count too)",
}


@dataclass(frozen=True)
class Blocker:
    node_id: str
    reason: str
    remediation_hint: str
    role: str | None = None             # key | include | ref | expression for constraints

    def to_dict(self) -> dict:
        return {k: v for k, v in asdict(self).items() if v is not None}


@dataclass(frozen=True)
class Info:
    node_id: str
    reason: str
    note: str

    def to_dict(self) -> dict:
        return asdict(self)


def _schema_bound(sg: SpireGraph, node: str) -> list[Blocker]:
    if node not in sg:
        return []
    return [Blocker(c, "SCHEMABINDING", _HINT["SCHEMABINDING"]) for c in sg.consumers(node, "schema_bound")]


def _constraint_reason(sg: SpireGraph, k: str) -> str:
    return _REASON.get(sg.node(k).get("constraint_kind"), "CONSTRAINT")


def _column_dependents(sg: SpireGraph, col: str) -> tuple[list[tuple[str, str, str | None]], list[str]]:
    """((constraint, reason, role) for constraints on the column, computed columns using it)."""
    cons = []
    for _, k, d in sg.g.out_edges(col, data=True):
        if d["kind"] == "has_constraint":
            cons.append((k, _constraint_reason(sg, k), d.get("role")))
    computed = sg.consumers(col, "computes")
    return cons, computed


def find_blockers(sg: SpireGraph, ev: MutationEvent) -> tuple[list[Blocker], list[Info]]:
    blockers: list[Blocker] = []
    info: list[Info] = []
    if not ev.resolved or ev.target not in sg:
        return blockers, info
    t = ev.type
    if t in _COLUMN_BLOCKING or t in ("RENAME_COLUMN",):
        blockers += _schema_bound(sg, ev.target)
        cons, computed = _column_dependents(sg, ev.target)
        if t in _COLUMN_BLOCKING:
            for k, reason, role in cons:
                blockers.append(Blocker(k, reason, _HINT.get(reason, "drop it first, then recreate it"), role))
            blockers += [Blocker(c, "COMPUTED_COLUMN", _HINT["COMPUTED_COLUMN"]) for c in computed]
        else:
            info += [Info(k, reason, "follows the rename automatically") for k, reason, _ in cons]
            info += [Info(c, "COMPUTED_COLUMN", "the expression is updated by sp_rename") for c in computed]
    elif t == "RENAME_TABLE":
        blockers += _schema_bound(sg, ev.target)
        info += [Info(k, _constraint_reason(sg, k), "follows the rename automatically")
                 for k in sg.consumers(ev.target, "has_constraint")]
    elif t == "DROP_TABLE":
        blockers += _schema_bound(sg, ev.target)
        for child in sg.consumers(ev.target, "fk"):
            for k in sorted(sg.edge(ev.target, child, "fk").get("constraints", ())):
                blockers.append(Blocker(k, "FOREIGN_KEY", f"drop the foreign key on {child} first"))
    elif t == "DROP_CONSTRAINT":
        node = sg.node(ev.target)
        if node.get("constraint_kind") in ("PRIMARY_KEY", "UNIQUE"):
            table = node["table"]
            for child in sg.consumers(table, "fk"):
                for k in sorted(sg.edge(table, child, "fk").get("constraints", ())):
                    ref_cols = set(sg.node(k).get("ref_columns") or ())
                    if ref_cols & set(node.get("columns") or ()):
                        blockers.append(Blocker(k, "FOREIGN_KEY", "drop the referencing foreign key first"))
    elif t == "DROP_OBJECT":
        blockers += _schema_bound(sg, ev.target)
    seen: set[tuple[str, str]] = set()
    out = []
    for b in blockers:
        if (b.node_id, b.reason) not in seen:
            seen.add((b.node_id, b.reason))
            out.append(b)
    return sorted(out, key=lambda b: (b.reason, b.node_id)), sorted(info, key=lambda i: i.node_id)


__all__ = ["Blocker", "Info", "find_blockers"]
