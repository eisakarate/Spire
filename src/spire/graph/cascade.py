"""Cascade (PLAN.md §5.1): the blast radius of one Batch 2 mutation event over the Batch 1 graph.

**Walk.** Breadth-first from the event target over provider → consumer edges. Nodes that count a *hop* are
programs, computed columns and constraints; ocols, persisted columns reached through ``derives``, synonyms
and structural steps add none. A node keeps its minimum hop and every path that reached it (``path_kind``:
schema | data | call).

=====================================================  ========================================================
step                                                   path_kind
=====================================================  ========================================================
target → ``reads`` / ``writes`` / ``computes`` → node  schema (hop 1)
program → its ocols → ``reads`` → program              schema (result-set ocol → ``INSERT … EXEC`` caller: call)
hard proc → ``exec_by`` → caller                       call (a caller whose every call site is in TRY/CATCH:
                                                       soft, ``caught_by_try``)
hard view / func → ``references`` / ``invokes``        schema
program → ``derives`` (``by`` it) → persisted column   data (value-changing events only: TYPE_CHANGE,
→ ``reads`` → program                                  NULLABILITY_TIGHTENED; ×0.8 in the impact score)
hard program → ``writes`` → column → readers           data, only with ``data_paths=True`` (stale data)
trigger chain steps (§5.3, below)                      data (on by default)
=====================================================  ========================================================

**Trigger chains** (PLAN.md §5.3). A write fires the triggers on its table whose ``events`` contain the write's
op (MERGE or an unknown op fires all of them; an UPDATE must touch a guarded trigger's ``update_columns``; a
trigger never re-fires itself, and an INSTEAD OF / BEFORE trigger writing its own table fires only that
table's AFTER triggers). Every step is one hop, ``path_kind`` data:

- ``trigger_data``: a program derives affected values into a column of T → the triggers that write fires.
- ``trigger_not_fired``: a program that is hard, or that no longer runs (a trigger reached by this rule or by
  ``intercepted``, a proc only a stopped trigger invokes), writes T → its triggers no longer fire.
- ``invoked_by_trigger``: a stopped trigger, or one passing an affected value as an argument, → ``trigger_exec``
  → the proc. At most soft; the proc never propagates to its callers from this path.
- ``intercepted``: a stopped INSTEAD OF / BEFORE trigger → the AFTER triggers on its table with shared events.

Steps form a step graph; a step back to a node it already reaches is a cycle (``cycle_detected`` /
``cycles``, flag ``recursive_trigger_chain``). Nodes are expanded once, so chains always terminate. Hard
triggers get ``rolls_back_writer`` (AFTER; ``trigger.rolls_back`` lists the writers) or ``dml_intercepted``
(INSTEAD OF / BEFORE). Triggers are never blockers.

**Propagation mode.** A *hard* node propagates object-level: every consumer is affected (all its ocols, all
its callers). A *soft* node propagates column-precisely: only along ocols, persisted columns and contract
surfaces (result-set columns, output parameters, scalar return values) that derive from an affected value.
Impact never flows from a caller to its callees.

**Severity heuristic.** hard: an explicit reference on a hard event (DROP / RENAME), a consumer of a hard
object, an uncaught call to a hard callee, ``literal_type_conflict``, a positional INSERT / INSERT … EXEC
column-count mismatch. soft: everything else (type change through aliases / locals, ``param_type_conflict``,
``implicit_conversion``, ``precision_overflow_risk``, data paths, ``caught_by_try``). Dynamic-SQL edges are
soft + ``needs_review``; every ``has_dynamic_sql`` object in a radius is ``needs_review``.

``impact(n) = max over paths Π(edge weight) · decay^(hop-1) · (0.8 if data) · (0.5 + 0.5·hits_hub(n))``.

**Application code** (§10.4) is a separate pass over the settled SQL radius, so SQL hops, severities and
paths never depend on it. App nodes are leaves one hop past what reaches them (``path_kind`` ``app``,
``upstream_kind`` = the kind of the SQL path): the event's own column / table, a persisted column a data
path changed, every app consumer of a hard program (object level), or only the readers of a soft program's
affected ocols. Severity follows the §10.4 table; a node reached only by heuristic (0.5) edges is at most
soft + ``needs_review``.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Iterable

import networkx as nx

from spire.code import typemap
from spire.graph.blockers import Blocker, Info, find_blockers
from spire.graph.model import APP_EDGES, APP_KINDS, W_WEAK, SpireGraph
from spire.sql import sqltypes
from spire.sql.batch1_loader import Batch1Model
from spire.sql.batch2_extractor import VALUE_EVENTS, MutationEvent
from spire.sql.lineage import ProgramLineage

DECAY = 0.6
MAX_HOPS = 4
DATA_FACTOR = 0.8
MAX_PATHS = 12
HARD_FLAGS = frozenset({"literal_type_conflict", "positional_count_mismatch", "insert_exec_count_mismatch",
                        "signature_change", "output_column_removed"})
_PROGRAMS = ("proc", "view", "func", "trigger")
_KIND_ORDER = {"schema": 0, "call": 1, "data": 2, "app": 3}
APP_HARD_FLAGS = frozenset({"mapped_column_missing", "missing_required_column", "clr_type_mismatch",
                            "literal_type_conflict", "signature_change", "param_count_mismatch",
                            "output_column_removed"})
APP_WEAK = 0.5                      # heuristic app edges (§4.2): at most soft + needs_review
_SHAPE_EVENTS = frozenset({"DROP_COLUMN", "RENAME_COLUMN", "DROP_TABLE", "RENAME_TABLE"})
# §5.3 trigger chains
TRIGGER_CAUSES = frozenset({"trigger_data", "trigger_not_fired", "invoked_by_trigger", "intercepted"})
_OP_EVENT = {"insert": "INSERT", "insert_exec": "INSERT", "output_into": "INSERT", "update": "UPDATE",
             "delete": "DELETE"}
_NO_FIRE = frozenset({"truncate", "select_into"})     # TRUNCATE fires no trigger; SELECT INTO creates the table
_ALL_EVENTS = frozenset({"INSERT", "UPDATE", "DELETE"})
_INTERCEPTING = frozenset({"INSTEAD_OF", "BEFORE"})
NESTING_LIMIT = 32


@dataclass(frozen=True)
class CascadePath:
    nodes: tuple[str, ...]
    kind: str                           # schema | data | call | app
    hop: int
    weight: float                       # Π edge weights along the path
    upstream: str | None = None         # app paths: the kind of the SQL path before the app edge

    def to_dict(self) -> dict:
        d = {"nodes": list(self.nodes), "kind": self.kind, "hop": self.hop, "weight": round(self.weight, 6)}
        if self.upstream:
            d["upstream_kind"] = self.upstream
        return d


@dataclass
class ImpactNode:
    node_id: str
    kind: str
    hop: int
    paths: list[CascadePath] = field(default_factory=list)
    causes: set[str] = field(default_factory=set)
    flags: set[str] = field(default_factory=set)
    evidence: dict[str, set[int]] = field(default_factory=dict)
    needs_review: bool = False
    severity: str = "soft"
    expanded_as: str | None = None      # severity the node was expanded with
    impact: float = 0.0
    resolved_refs: list[dict] = field(default_factory=list)
    reach_weight: float = 0.0           # app nodes: the strongest app edge that reached the node
    trigger: dict | None = None         # trigger nodes: timing, events, parent_table, update_columns, rolls_back

    @property
    def path_kind(self) -> str:
        best = min(self.paths, key=lambda p: (p.hop, _KIND_ORDER[p.kind]))
        return best.kind

    @property
    def upstream_kind(self) -> str | None:
        app = [p for p in self.paths if p.kind == "app"]
        if not app:
            return None
        return min(app, key=lambda p: (p.hop, _KIND_ORDER[p.upstream or "schema"], -p.weight)).upstream

    def to_dict(self, sg: SpireGraph) -> dict:
        n = sg.node(self.node_id)
        return {
            "node_id": self.node_id, "kind": self.kind, "name": n.get("name"), "hop": self.hop,
            "severity": self.severity, "flags": sorted(self.flags), "needs_review": self.needs_review,
            "causes": sorted(self.causes), "path_kind": self.path_kind,
            "path_kinds": sorted({p.kind for p in self.paths}, key=_KIND_ORDER.get),
            "impact": round(self.impact, 6), "hits_authority": n.get("hits_authority"), "hits_hub": n.get("hits_hub"),
            "paths": [p.to_dict() for p in self.paths],
            "evidence": {k: sorted(v) for k, v in sorted(self.evidence.items())},
            "resolved_refs": self.resolved_refs,
            "source_file": n.get("source_file"), "start_line": n.get("start_line"), "end_line": n.get("end_line"),
            "language": n.get("language", "sql"), "upstream_kind": self.upstream_kind,
            **({"trigger": self.trigger} if self.trigger is not None else {}),
        }


@dataclass
class BlastRadius:
    event: MutationEvent
    blockers: list[Blocker]
    info: list[Info]
    nodes: dict[str, ImpactNode]
    affected: dict[str, str | None]     # affected value refs → new type (None: unknown / unchanged)
    target_authority: float | None
    params: dict
    warnings: list[str] = field(default_factory=list)
    cycles: list[list[str]] = field(default_factory=list)   # trigger chain cycles, each closed (first == last)

    @property
    def cycle_detected(self) -> bool:
        return bool(self.cycles)

    def hop_sets(self) -> dict[int, set[str]]:
        out: dict[int, set[str]] = {}
        for n in self.nodes.values():
            out.setdefault(n.hop, set()).add(n.node_id)
        return out

    def node(self, node_id: str) -> ImpactNode:
        return self.nodes[node_id]

    def __contains__(self, node_id: str) -> bool:
        return node_id in self.nodes

    def edges(self) -> list[tuple[str, str]]:
        out = set()
        for n in self.nodes.values():
            for p in n.paths:
                out.update(zip(p.nodes, p.nodes[1:]))
        return sorted(out)

    def to_dict(self, sg: SpireGraph) -> dict:
        buckets: dict[str, list[dict]] = {"1": [], "2": [], "3+": []}
        for n in sorted(self.nodes.values(), key=lambda n: (n.hop, -n.impact, n.node_id)):
            buckets["1" if n.hop == 1 else "2" if n.hop == 2 else "3+"].append(n.to_dict(sg))
        return {
            "event": self.event.to_dict(), "target_authority": self.target_authority,
            "blockers": [b.to_dict() for b in self.blockers], "info": [i.to_dict() for i in self.info],
            "hops": buckets, "edges": [list(e) for e in self.edges()], "params": self.params,
            "warnings": list(self.warnings), "cycle_detected": self.cycle_detected,
            "cycles": [list(c) for c in self.cycles],
        }


class _Cascade:
    def __init__(self, sg: SpireGraph, model: Batch1Model, ev: MutationEvent, *, max_hops: int, decay: float,
                 data_paths: bool) -> None:
        self.sg, self.m, self.ev = sg, model, ev
        self.max_hops, self.decay, self.data_paths = max_hops, decay, data_paths
        self.nodes: dict[str, ImpactNode] = {}
        self.queue: deque[str] = deque()
        self.aff: dict[str, str | None] = {}
        self.shape_changed: set[str] = set()     # procs whose result-set shape changes
        self.warnings: list[str] = []
        # the target's new type (type checks); NULLABILITY_TIGHTENED keeps the type: no type contacts change
        self.new_type = (ev.after or {}).get("data_type") if ev.type == "TYPE_CHANGE" else None
        self.extra: dict[str, dict[str, set[int]]] = {}   # seed flags (OBJECT_REDEFINED, constraints, ADD_COLUMN)
        self.data_cols: dict[str, CascadePath] = {}       # persisted columns a data path changed (app pass)
        self.not_run: set[str] = set()                    # programs a trigger chain stops (§5.3)
        self.chained: set[tuple[str, str]] = set()        # (node, "run" | "stopped") trigger steps taken
        self.steps = nx.DiGraph()                         # trigger chain steps, for the cycle guard
        self.fired: set[tuple[str, str, str]] = set()     # (source, trigger, firing op) visited
        self.cycles: list[list[str]] = []

    # --- bookkeeping ------------------------------------------------------------------------------------
    def pl(self, node: str) -> ProgramLineage | None:
        return self.m.programs.get(node)

    def reach(self, node: str, hop: int, path: tuple[str, ...], kind: str, weight: float, cause: str) -> None:
        if hop > self.max_hops or node not in self.sg or node == self.ev.target:
            return
        imp = self.nodes.get(node)
        if imp is None:
            imp = self.nodes[node] = ImpactNode(node, self.sg.node(node)["kind"], hop)
            self.queue.append(node)
        elif hop < imp.hop:
            imp.hop = hop
        p = CascadePath(path, kind, hop, weight)
        if p not in imp.paths and len(imp.paths) < MAX_PATHS:
            imp.paths.append(p)
        imp.causes.add(cause)
        if imp.expanded_as == "soft" and self.severity(imp) == "hard":
            self.queue.append(node)   # upgraded after expansion: propagate object-level as well

    def best_path(self, imp: ImpactNode) -> CascadePath:
        return min(imp.paths, key=lambda p: (p.hop, _KIND_ORDER[p.kind], -p.weight))

    def flag(self, imp: ImpactNode, name: str, lines: Iterable[int | None] = ()) -> None:
        imp.flags.add(name)
        ev = imp.evidence.setdefault(name, set())
        ev.update(x for x in lines if x)

    # --- severity ---------------------------------------------------------------------------------------
    def severity(self, imp: ImpactNode) -> str:
        self.assess(imp)
        hard_causes = {"object_level", "call"}
        if self.ev.hard:
            hard_causes.add("direct")
        if imp.causes & hard_causes or imp.flags & HARD_FLAGS:
            if imp.kind == "proc" and "invoked_by_trigger" in imp.causes and imp.causes <= TRIGGER_CAUSES:
                return "soft"   # §5.3: a proc reached only through trigger_exec is at most soft
            return "hard"
        return "soft"

    def typed(self, refs: Iterable[str]) -> list[tuple[str, str]]:
        return [(r, self.aff[r]) for r in refs if self.aff.get(r)]

    def following(self, pl: ProgramLineage, local_key: str | None) -> bool:
        """A column operand whose type follows its source (not a declared #temp / @table column)."""
        if local_key is None:
            return True
        rel = next((r for r in pl.locals.values() if r.key == local_key), None)
        return rel is None or rel.inferred

    def assess(self, imp: ImpactNode) -> None:
        """Intrinsic flags of a reached node, from its own statements and the affected values so far."""
        for name, lines in self.extra.get(imp.node_id, {}).items():
            self.flag(imp, name, lines)
        node = self.sg.node(imp.node_id)
        if node.get("has_dynamic_sql") or node.get("needs_review"):
            imp.needs_review = True
        pl = self.pl(imp.node_id)
        if pl is None:
            return
        ev = self.ev
        self._type_contacts(imp, pl.comparisons, pl)
        # values written into catalog columns / declared locals
        for ref, w in pl.writes().items():
            if self.aff.get(ref) or not ref.startswith(("column:", "temp:")):
                continue
            for _, t in self.typed(w.derives):
                self._conversion(imp, self.sg.node(ref).get("data_type") if ref in self.sg else None, t, w.lines)
        for rel in pl.locals.values():
            if rel.inferred:
                continue
            for col in rel.columns.values():
                for _, t in self.typed(col.derives):
                    self._conversion(imp, col.data_type, t, [rel.line])
        # call arguments: EXEC and scalar UDF calls
        for site in pl.calls:
            for a in site.args:
                for _, t in self.typed(a.derives):
                    if a.param_type and sqltypes.conflicts(t, a.param_type):
                        self.flag(imp, "param_type_conflict", [site.line])
        for u in pl.invokes:
            for a in u.args:
                for _, t in self.typed(a.derives):
                    if a.param_type and sqltypes.conflicts(t, a.param_type):
                        self.flag(imp, "param_type_conflict", [u.line])
        # result-set contracts
        if imp.kind == "proc":
            rs = [o for o in self.sg.consumers(imp.node_id, "produces")
                  if self.sg.node(o).get("ocol_kind") == "result_set"]
            if any(o in self.aff for o in rs):
                if ev.type in _SHAPE_EVENTS and node.get("rs_wildcard"):
                    self.flag(imp, "result_set_shape_change")
                    self.shape_changed.add(imp.node_id)
                elif ev.type in VALUE_EVENTS and any(self.aff.get(o) for o in rs):
                    self.flag(imp, "result_set_type_change")
            for site in pl.calls:
                if site.insert_exec_target and site.callee_id in self.shape_changed:
                    self.flag(imp, "insert_exec_count_mismatch", [site.line])
        # positional INSERT fed by a wildcard over a dropped / added column
        if ev.type in ("DROP_COLUMN", "ADD_COLUMN", "DROP_TABLE"):
            wild = self._wildcard_reads(imp.node_id, affected=False)
            for ref, w in pl.writes().items():
                if w.positional and ((w.derives & wild) or (ev.type == "ADD_COLUMN" and self._in_table(ref))):
                    self.flag(imp, "positional_count_mismatch", w.lines)
        if ev.hard and imp.kind == "view" and self._wildcard_reads(imp.node_id) & set(self.aff):
            self.flag(imp, "select_star_refresh")

    def _type_contacts(self, imp: ImpactNode, comparisons, pl: ProgramLineage | None) -> None:
        """Comparisons / assignments of an affected column with literals, variables and other columns."""
        for c in comparisons:
            for a, b in c.sides():
                if a.kind != "column" or not a.direct:
                    continue
                for ref, t in self.typed(a.refs):
                    if pl is not None and not self.following(pl, a.local_key):
                        continue
                    assigning = c.op in ("set", "values", "assign", "arg")
                    target_side = assigning and a is c.right   # a value flowing into b
                    if b.kind == "literal" and not target_side:
                        if not sqltypes.literal_converts(b.text, b.is_string, t):
                            self.flag(imp, "literal_type_conflict", [c.line])
                        elif not b.is_string and sqltypes.broad(t) == "string":
                            self.flag(imp, "implicit_conversion", [c.line])
                    elif b.kind in ("variable", "parameter") and b.data_type:
                        if sqltypes.conflicts(t, b.data_type):
                            self.flag(imp, "param_type_conflict", [c.line])
                        elif target_side and sqltypes.narrower(b.data_type, t):
                            self.flag(imp, "precision_overflow_risk", [c.line])
                    elif target_side and b.kind == "column" and not self.typed(b.refs) and b.data_type:
                        self._conversion(imp, b.data_type, t, [c.line])

    def _conversion(self, imp: ImpactNode, target: str | None, value: str | None, lines) -> None:
        if not target or not value:
            return
        if sqltypes.broad(target) != sqltypes.broad(value):
            self.flag(imp, "implicit_conversion", lines)
        elif sqltypes.narrower(target, value):
            self.flag(imp, "precision_overflow_risk", lines)

    def _wildcard_reads(self, node: str, *, affected: bool = True) -> set[str]:
        """Refs the node reads through ``*`` that belong to the event's table (or, with ``affected``, are
        affected values)."""
        out = set()
        for u, _, d in self.sg.g.in_edges(node, data=True):
            if d["kind"] == "reads" and d.get("via_wildcard") and ((affected and u in self.aff) or self._in_table(u)):
                out.add(u)
        return out

    def _in_table(self, ref: str) -> bool:
        t = self.ev.table
        return bool(t) and ref in self.sg and self.sg.node(ref).get("table") == t

    # --- walk -------------------------------------------------------------------------------------------
    def seed_column(self, col: str, hop_path: tuple[str, ...] = ()) -> None:
        path = hop_path or (col,)
        for _, p, d in self.sg.g.out_edges(col, data=True):
            k = d["kind"]
            if k == "reads":
                weak = d.get("weight", 1.0) <= W_WEAK
                self.reach(p, 1, path + (p,), "schema", d.get("weight", 1.0), "direct_weak" if weak else "direct")
            elif k == "computes":
                self.reach(p, 1, path + (p,), "schema", 1.0, "direct")
        for p, _, d in self.sg.g.in_edges(col, data=True):
            if d["kind"] == "writes":
                self.reach(p, 1, path + (p,), "schema", 1.0, "direct")
        table = self.sg.node(col).get("table")
        if table:   # dynamic SQL choosing a column of this table at run time
            for _, p, d in self.sg.g.out_edges(table, data=True):
                if d["kind"] == "reads" and d.get("dynamic_unresolved"):
                    self.reach(p, 1, path + (p,), "schema", W_WEAK, "direct_weak")

    def seed(self) -> None:
        ev, sg = self.ev, self.sg
        t = ev.type
        if t in ("DROP_COLUMN", "TYPE_CHANGE", "NULLABILITY_TIGHTENED", "RENAME_COLUMN"):
            self.aff[ev.target] = self.new_type
            self.seed_column(ev.target)
        elif t in ("DROP_TABLE", "RENAME_TABLE"):
            for c in sg.consumers(ev.target, "has_column"):
                self.aff[c] = None
                self.seed_column(c, (ev.target, c))
            for _, p, d in sg.g.out_edges(ev.target, data=True):
                if d["kind"] in ("reads", "references"):
                    self.reach(p, 1, (ev.target, p), "schema", d.get("weight", 1.0), "direct")
        elif t == "DROP_OBJECT":
            imp = ImpactNode(ev.target, sg.node(ev.target)["kind"], 0, [CascadePath((ev.target,), "schema", 0, 1.0)])
            self.expand_program(imp, "hard")
        elif t == "DROP_CONSTRAINT":
            self.seed_constraint()
        elif t == "ADD_COLUMN":
            self.seed_add_column()
        elif t == "OBJECT_REDEFINED":
            self.seed_redefined()

    def seed_constraint(self) -> None:
        ev, sg = self.ev, self.sg
        k = sg.node(ev.target)
        kind = k.get("constraint_kind")
        table = k.get("table")
        cols = {f"column:{table.split(':', 1)[1]}.{c}" for c in k.get("columns") or ()}
        if kind == "FOREIGN_KEY" and k.get("ref_table"):
            parent = {f"column:{k['ref_table'].split(':', 1)[1]}.{c}" for c in k.get("ref_columns") or ()}
            for pid, pl in self.m.programs.items():
                lines = [c.line for c in pl.comparisons
                         if (c.left.refs & cols and c.right.refs & parent) or (c.left.refs & parent and c.right.refs & cols)]
                if lines:
                    self.extra.setdefault(pid, {}).setdefault("fk_join_unenforced", set()).update(x for x in lines if x)
                    self.reach(pid, 1, (ev.target, pid), "schema", 1.0, "constraint")
        elif kind in ("DEFAULT", "CHECK"):
            name = "default_removed" if kind == "DEFAULT" else "check_removed"
            for c in cols:
                for p, _, d in sg.g.in_edges(c, data=True):
                    if d["kind"] == "writes" and set(d.get("op") or ()) & {"insert", "merge_insert", "insert_exec"}:
                        self.extra.setdefault(p, {}).setdefault(name, set()).update(d.get("lines") or ())
                        self.reach(p, 1, (ev.target, p), "schema", 1.0, "constraint")

    def seed_add_column(self) -> None:
        sg, table = self.sg, self.ev.target
        cols = sg.consumers(table, "has_column")
        for c in cols:
            for p, _, d in sg.g.in_edges(c, data=True):
                if d["kind"] == "writes" and d.get("positional"):
                    self.reach(p, 1, (table, p), "schema", 1.0, "direct")
            for _, p, d in sg.g.out_edges(c, data=True):
                if d["kind"] == "reads" and d.get("via_wildcard"):
                    self.reach(p, 1, (table, p), "schema", d.get("weight", 1.0), "direct")
                    if sg.node(p).get("rs_wildcard"):
                        self.shape_changed.add(p)
                        self.extra.setdefault(p, {}).setdefault("result_set_shape_change", set())

    def seed_redefined(self) -> None:
        ev, sg = self.ev, self.sg
        diff = ev.diff or {}
        x = ev.target
        sig = diff.get("signature", {})
        if x.startswith("proc:"):
            for _, caller, d in sg.g.out_edges(x, data=True):
                if d["kind"] != "exec_by":
                    continue
                flags: dict[str, set[int]] = {}
                for site in d.get("sites") or []:
                    passed = {p for p in (site.get("arg_bindings") or {}) if p.startswith("@")}
                    if passed & set(sig.get("removed") or ()) or sig.get("added_required"):
                        flags.setdefault("signature_change", set()).add(site.get("line"))
                    if passed & set(sig.get("changed") or ()):
                        flags.setdefault("param_type_conflict", set()).add(site.get("line"))
                    rs = diff.get("result_sets", {})
                    if site.get("insert_exec_target") and rs.get("changed"):
                        before = rs.get("before") or [[]]
                        after = rs.get("after") or [[]]
                        name = ("insert_exec_count_mismatch" if len(before[0] if before else []) !=
                                len(after[0] if after else []) else "result_set_type_change")
                        flags.setdefault(name, set()).add(site.get("line"))
                if flags:
                    self.extra[caller] = {k: {v for v in vs if v} for k, vs in flags.items()}
                    self.reach(caller, 1, (x, caller), "call", 1.0, "contract")
        removed = set(diff.get("output_columns", {}).get("removed") or ())
        for o in sg.consumers(x, "produces"):
            if sg.node(o).get("column") in removed:
                for _, r, d in sg.g.out_edges(o, data=True):
                    if d["kind"] == "reads":
                        self.extra.setdefault(r, {}).setdefault("output_column_removed", set()).update(d.get("lines") or ())
                        self.reach(r, 1, (x, o, r), "schema", d.get("weight", 1.0), "contract")

    def expand(self, node: str) -> None:
        imp = self.nodes[node]
        sev = self.severity(imp)
        if imp.kind in _PROGRAMS:
            self.trigger_steps(imp, sev)
        if imp.expanded_as == sev or imp.expanded_as == "hard":
            return
        imp.expanded_as = sev
        if imp.kind in _PROGRAMS:
            self.expand_program(imp, sev)
        elif imp.kind == "column":   # a computed column
            self.aff.setdefault(node, None)
            path = self.best_path(imp)
            cause = "object_level" if sev == "hard" else "contract"
            for _, r, d in self.sg.g.out_edges(node, data=True):
                if d["kind"] == "reads":
                    self.reach(r, imp.hop + 1, path.nodes + (r,), path.kind, path.weight * d.get("weight", 1.0), cause)

    def expand_program(self, imp: ImpactNode, sev: str) -> None:
        sg, x = self.sg, imp.node_id
        path = self.best_path(imp) if imp.paths else CascadePath((x,), "schema", 0, 1.0)
        hop, hard = imp.hop, sev == "hard"
        cause = "object_level" if hard else "contract"
        info = sg.node(x)
        # output columns: view / TVF columns, result sets, output parameters
        for o in sg.consumers(x, "produces"):
            onode = sg.node(o)
            provs = [(u, d) for u, _, d in sg.g.in_edges(o, data=True) if d["kind"] == "derives"]
            hit = [(u, d) for u, d in provs if u in self.aff]
            if hit:
                declared = onode.get("ocol_kind") == "output_param" or info.get("func_type") == "multi_tvf"
                t = None
                if not declared and len(provs) == 1 and hit[0][1].get("transform") == "direct":
                    t = self.aff.get(hit[0][0])
                if o not in self.aff or (t and not self.aff[o]):
                    self.aff[o] = t
            elif not hard and not (x in self.shape_changed and onode.get("ocol_kind") == "result_set"):
                continue
            opath = path.nodes + (o,)
            okind = onode.get("ocol_kind")
            if okind in ("output_param", "result_set"):
                # consumed by callers only when the call succeeds: a hard callee fails the call (caught or not)
                for _, c, d in sg.g.out_edges(x, data=True):
                    if d["kind"] != "exec_by":
                        continue
                    if okind == "result_set" and not d.get("insert_exec_target"):
                        continue
                    if okind == "output_param" and not sg.edge(o, c, "reads"):
                        continue
                    ccause = cause if not hard else ("call_caught" if d.get("in_try_catch") else "call")
                    w = (sg.edge(o, c, "reads") or {}).get("weight", 1.0)
                    self.reach(c, hop + 1, opath + (c,), "call", path.weight * w, ccause)
                continue
            for _, r, d in sg.g.out_edges(o, data=True):
                if d["kind"] == "reads":
                    self.reach(r, hop + 1, opath + (r,), path.kind if path.kind != "call" else "schema",
                               path.weight * d.get("weight", 1.0), cause)
        if (imp.kind == "proc" and info.get("rs_wildcard") and self.ev.type in _SHAPE_EVENTS and any(
                o in self.aff for o in sg.consumers(x, "produces") if sg.node(o).get("ocol_kind") == "result_set")):
            self.shape_changed.add(x)
        # callers of a hard proc (never from a proc only a trigger's EXEC reached: §5.3)
        if hard and imp.kind == "proc" and not imp.causes <= TRIGGER_CAUSES:
            for _, c, d in sg.g.out_edges(x, data=True):
                if d["kind"] == "exec_by":
                    caught = bool(d.get("in_try_catch"))
                    self.reach(c, hop + 1, path.nodes + (c,), "call", path.weight, "call_caught" if caught else "call")
        # consumers of a hard view / function; a scalar UDF whose return value is affected
        if hard:
            for _, y, d in sg.g.out_edges(x, data=True):
                if d["kind"] in ("references", "invokes"):
                    self.reach(y, hop + 1, path.nodes + (y,), "schema", path.weight, "object_level")
        else:
            pl = self.pl(x)
            if pl is not None and pl.return_refs & set(self.aff):
                for _, y, d in sg.g.out_edges(x, data=True):
                    if d["kind"] == "invokes":
                        self.reach(y, hop + 1, path.nodes + (y,), "schema", path.weight, "contract")
        # data: values this program derives into persisted columns
        if self.ev.type in VALUE_EVENTS:
            for u, pc, d in sg.edges_of("derives"):
                if u in self.aff and x in (d.get("by") or ()) and sg.node(pc)["kind"] in ("column", "temp"):
                    self.aff.setdefault(pc, None)
                    known = self.data_cols.get(pc)
                    if known is None or (hop, -path.weight) < (known.hop, -known.weight):
                        self.data_cols[pc] = CascadePath(path.nodes + (pc,), "data", hop, path.weight)
                    for _, r, rd in sg.g.out_edges(pc, data=True):
                        if rd["kind"] == "reads" and r != x:
                            self.reach(r, hop + 1, path.nodes + (pc, r), "data",
                                       path.weight * rd.get("weight", 1.0), "data")
                    wd = sg.edge(x, pc, "writes")
                    table = sg.node(pc).get("table")
                    if wd is not None and table:
                        events = self._events(wd.get("op") or ())
                        col = sg.node(pc).get("column")
                        for trg, op in self.fires(table, events, {col} if col else None, x):
                            self.chain(x, trg, op, hop + 1, path.nodes + (pc, trg), path.weight, "trigger_data")
        # stale data: a hard writer no longer refreshes what it writes
        if hard and self.data_paths:
            for _, pc, d in sg.g.out_edges(x, data=True):
                if d["kind"] != "writes" or sg.node(pc)["kind"] not in ("column", "temp") or pc in self.aff:
                    continue
                for _, r, rd in sg.g.out_edges(pc, data=True):
                    if rd["kind"] == "reads" and r != x:
                        self.reach(r, hop + 1, path.nodes + (pc, r), "data", path.weight * rd.get("weight", 1.0),
                                   "stale_data")
                # (its triggers no longer firing is a §5.3 chain step: trigger_steps)

    # --- trigger chains (§5.3) ----------------------------------------------------------------------------
    @staticmethod
    def _events(ops: Iterable[str]) -> frozenset[str]:
        """The trigger events a write's ops fire: MERGE and unknown ops fire every event."""
        out: set[str] = set()
        for op in ops:
            if op in _NO_FIRE:
                continue
            ev = _OP_EVENT.get(op)
            if ev is None:
                return _ALL_EVENTS
            out.add(ev)
        return frozenset(out)

    def table_writes(self, x: str) -> dict[str, tuple[frozenset[str], set[str] | None]]:
        """Persisted tables ``x`` writes → (events fired, written column names; None: table level)."""
        out: dict[str, tuple[set[str], set[str] | None]] = {}
        for _, w, d in self.sg.g.out_edges(x, data=True):
            if d["kind"] != "writes":
                continue
            n = self.sg.node(w)
            if n["kind"] == "table":
                table, col = w, None
            elif n["kind"] == "column" and n.get("table"):
                table, col = n["table"], n.get("column")
            else:
                continue
            events = self._events(d.get("op") or ())
            if not events:
                continue
            evs, cols = out.setdefault(table, (set(), set()))
            evs |= events
            if col is None or cols is None:
                out[table] = (evs, None)
            else:
                cols.add(col)
        return {t: (frozenset(e), c) for t, (e, c) in out.items()}

    def fires(self, table: str, events: frozenset[str], cols: set[str] | None,
              writer: str) -> list[tuple[str, str]]:
        """The triggers on ``table`` a write by ``writer`` fires, with the firing op (§5.3 firing rule)."""
        sg = self.sg
        w = sg.node(writer)
        own = w.get("kind") == "trigger" and w.get("parent_table") == table
        out = []
        for trg in sorted(sg.consumers(table, "fires")):
            if trg == writer:
                continue   # RECURSIVE_TRIGGERS is OFF: no direct recursion
            t = sg.node(trg)
            if own and w.get("timing") in _INTERCEPTING and t.get("timing") in _INTERCEPTING:
                continue   # an INSTEAD OF trigger's own write reaches the table's AFTER triggers only
            hit = set(events) & set(t.get("events") or ())
            guard = t.get("update_columns")
            if "UPDATE" in hit and guard and cols is not None and not cols & set(guard):
                hit.discard("UPDATE")
            for op in sorted(hit):
                out.append((trg, op))
        return out

    def stopped(self, imp: ImpactNode, sev: str) -> bool:
        """The program no longer runs (or fails): the triggers its writes would fire do not fire."""
        return sev == "hard" or imp.node_id in self.not_run

    def chain(self, src: str, target: str, op: str, hop: int, path: tuple[str, ...], weight: float, cause: str,
              *, stops: bool = False) -> None:
        """One §5.3 chain step; records the step for the cycle guard."""
        if (src, target, op) in self.fired:
            return
        self.fired.add((src, target, op))
        if target in self.steps and src in self.steps and nx.has_path(self.steps, target, src):
            cyc = nx.shortest_path(self.steps, target, src) + [target]
            k = cyc.index(min(cyc[:-1]))
            norm = cyc[k:-1] + cyc[:k] + [cyc[k]]
            if norm not in self.cycles:
                self.cycles.append(norm)
        self.steps.add_edge(src, target)
        if hop > self.max_hops or target not in self.sg or target == self.ev.target:
            return
        self.reach(target, hop, path, "data", weight, cause)
        if stops and target not in self.not_run:
            self.not_run.add(target)
            imp = self.nodes.get(target)
            if imp is not None and imp.expanded_as is not None:
                self.queue.append(target)   # expanded before it stopped: take its stopped steps now

    def trigger_steps(self, imp: ImpactNode, sev: str) -> None:
        sg, x = self.sg, imp.node_id
        stopped = self.stopped(imp, sev)
        mode = "stopped" if stopped else "run"
        if (x, mode) in self.chained or not imp.paths:
            return
        self.chained.add((x, mode))
        path = self.best_path(imp)
        hop = imp.hop
        node = sg.node(x)
        is_trg = imp.kind == "trigger"
        # a chain starts at a trigger: a hard non-trigger writer's triggers are a stale-data path (data_paths)
        in_chain = is_trg or x in self.not_run
        intercepting = is_trg and node.get("timing") in _INTERCEPTING
        if stopped and (in_chain or self.data_paths):
            for table, (events, cols) in sorted(self.table_writes(x).items()):
                if intercepting and table == node.get("parent_table"):
                    continue   # its own table: the AFTER triggers are reached by ``intercepted`` below
                for trg, op in self.fires(table, events, cols, x):
                    self.chain(x, trg, op, hop + 1, path.nodes + (table, trg), path.weight, "trigger_not_fired",
                               stops=True)
            if intercepting and node.get("parent_table"):
                table = node["parent_table"]
                mine = set(node.get("events") or ())
                for trg in sorted(sg.consumers(table, "fires")):
                    t = sg.node(trg)
                    if trg == x or t.get("timing") != "AFTER":
                        continue
                    for op in sorted(mine & set(t.get("events") or ())):
                        self.chain(x, trg, op, hop + 1, path.nodes + (table, trg), path.weight, "intercepted",
                                   stops=True)
        if is_trg:
            pl = self.pl(x)
            passes = {s.callee_id for s in (pl.calls if pl else ())
                      if any(a.derives & set(self.aff) for a in s.args)}
            for _, p, d in sg.g.out_edges(x, data=True):
                if d["kind"] == "trigger_exec" and (stopped or p in passes):
                    self.chain(x, p, "EXEC", hop + 1, path.nodes + (p,), path.weight, "invoked_by_trigger",
                               stops=stopped)

    def settle_trigger(self, imp: ImpactNode) -> None:
        """The node's ``trigger`` block and its timing flags (§5.3 timing semantics; no hops)."""
        sg, x = self.sg, imp.node_id
        n = sg.node(x)
        timing, events, table = n.get("timing"), list(n.get("events") or ()), n.get("parent_table")
        block = {"timing": timing, "events": events, "parent_table": table,
                 "update_columns": n.get("update_columns"), "rolls_back": []}
        if imp.severity == "hard" and timing == "AFTER":
            writers = set()
            for w in self.m.programs:
                if w == x or w not in sg:
                    continue
                tw = self.table_writes(w).get(table) if table else None
                if tw and any(t == x for t, _ in self.fires(table, tw[0], tw[1], w)):
                    writers.add(w)
            block["rolls_back"] = sorted(writers)
            self.flag(imp, "rolls_back_writer")
        elif imp.severity == "hard" and timing in _INTERCEPTING:
            self.flag(imp, "dml_intercepted")
        imp.trigger = block

    def run(self) -> None:
        self.seed()
        for _ in range(6):   # re-check severities once every affected value is known
            while self.queue:
                self.expand(self.queue.popleft())
            for imp in self.nodes.values():
                if imp.expanded_as == "soft" and self.severity(imp) == "hard":
                    self.queue.append(imp.node_id)
            if not self.queue:
                break

    def finish(self) -> None:
        for imp in self.nodes.values():   # settle shape changes before severities depend on them
            self.assess(imp)
        in_cycle = {n for c in self.cycles for n in c}
        for n in sorted(in_cycle):
            imp = self.nodes.get(n)
            if imp is not None and imp.kind == "trigger":
                self.flag(imp, "recursive_trigger_chain")
        for c in self.cycles:
            self.warnings.append(f"trigger cycle {' → '.join(c)}: SQL Server stops nested triggers at "
                                 f"{NESTING_LIMIT} levels (the statement then fails)")
        for imp in self.nodes.values():
            imp.severity = self.severity(imp)
            if "call_caught" in imp.causes and imp.severity == "soft":
                self.flag(imp, "caught_by_try")
            if imp.causes & ({"data", "stale_data"} | TRIGGER_CAUSES):
                self.flag(imp, "data_path")
            for cause in sorted(imp.causes & TRIGGER_CAUSES):
                self.flag(imp, "intercepted_by_instead_of" if cause == "intercepted" else cause)
            if imp.kind == "trigger":
                self.settle_trigger(imp)
            if "direct_weak" in imp.causes or any(p.weight <= W_WEAK for p in imp.paths if p.hop == imp.hop):
                imp.needs_review = True
            hub = self.sg.node(imp.node_id).get("hits_hub") or 0.0
            best = max(p.weight * self.decay ** max(p.hop - 1, 0) * (DATA_FACTOR if p.kind == "data" else 1.0)
                       for p in imp.paths)
            imp.impact = best * (0.5 + 0.5 * hub)
            imp.paths.sort(key=lambda p: (p.hop, _KIND_ORDER[p.kind], -p.weight, p.nodes))
            pl = self.pl(imp.node_id)
            if pl is not None:
                seen = set()
                for r in pl.refs:
                    hit = r.binds_to & set(self.aff)
                    key = (r.line, r.text, tuple(sorted(hit)))
                    if hit and key not in seen:
                        seen.add(key)
                        imp.resolved_refs.append({"line": r.line, "text": r.text, "alias": r.alias,
                                                  "clause": r.clause, "binds_to": sorted(hit)})
                imp.resolved_refs.sort(key=lambda r: (r["line"] or 0, r["text"]))


class _AppPass:
    """§10.4: application consumers of a settled SQL radius. Only adds app nodes to ``c.nodes``."""

    def __init__(self, c: _Cascade) -> None:
        self.c, self.sg, self.ev = c, c.sg, c.ev
        self.app = c.m.app
        self.found: dict[str, ImpactNode] = {}

    # --- helpers ----------------------------------------------------------------------------------------
    def app_edges(self, src: str) -> list[tuple[str, dict]]:
        return sorted(((v, d) for _, v, d in self.sg.g.out_edges(src, data=True) if d["kind"] in APP_EDGES),
                      key=lambda e: (e[0], e[1]["kind"]))

    def reach(self, node: str, hop: int, path: tuple[str, ...], upstream: str, weight: float, edge: dict,
              cause: str) -> ImpactNode | None:
        if hop > self.c.max_hops:
            return None
        imp = self.found.get(node)
        if imp is None:
            imp = self.found[node] = ImpactNode(node, self.sg.node(node)["kind"], hop)
        elif hop < imp.hop:
            imp.hop = hop
        p = CascadePath(path, "app", hop, weight * edge.get("weight", 1.0), upstream)
        if p not in imp.paths and len(imp.paths) < MAX_PATHS:
            imp.paths.append(p)
        imp.causes.add(cause)
        imp.reach_weight = max(imp.reach_weight, edge.get("weight", 1.0))
        return imp

    def mapping(self, col: str, entity: str | None, reader: str) -> dict | None:
        """The ``app_maps_entity`` edge of ``col`` into the entity class a reader materializes."""
        if not entity:
            return None
        lang = self.sg.node(reader).get("language")
        for v, d in self.app_edges(col):
            n = self.sg.node(v)
            if d["kind"] == "app_maps_entity" and n.get("language") == lang and (
                    v.rsplit(".", 1)[-1] == entity or v.split(":", 1)[1] == entity):
                return d
        return None

    # --- contacts ---------------------------------------------------------------------------------------
    def column(self, col: str, path: CascadePath, cause: str) -> None:
        """App consumers of an affected column: the event's own column (``direct``) or a data path."""
        ev, c = self.ev, self.c
        seed = cause == "direct"
        new_type = c.aff.get(col) if seed else None
        for v, d in self.app_edges(col):
            kind = d["kind"]
            mapped = d if kind == "app_maps_entity" else None
            entity_read = bool(d.get("whole_entity"))
            why = cause
            if kind == "app_reads" and d.get("select_star_entity"):
                mapped = self.mapping(col, d.get("via_entity"), v)
                entity_read = mapped is not None
                if mapped is None:
                    why = "select_star"
            elif entity_read:
                mapped = self.mapping(col, d.get("via_entity"), v)
            imp = self.reach(v, path.hop + 1, path.nodes + (v,), path.kind, path.weight, d, why)
            if imp is None:
                continue
            lines = d.get("lines") or ()
            if why == "select_star":
                c.flag(imp, "select_star_entity", lines)
                imp.needs_review = True
            if not seed:
                continue
            if ev.type in _SHAPE_EVENTS and (kind == "app_maps_entity" or entity_read):
                c.flag(imp, "mapped_column_missing", lines)
            if ev.type == "TYPE_CHANGE" and mapped is not None:
                if typemap.clr_incompatible(mapped.get("clr_type"), new_type):
                    c.flag(imp, "clr_type_mismatch", lines)
                if typemap.orm_incompatible(mapped.get("orm_type"), new_type):
                    c.flag(imp, "orm_type_mismatch", lines)
                if (kind == "app_maps_entity" and typemap.clr_non_nullable(mapped.get("clr_type"))
                        and {"implicit_nullability_change", "nullability_relaxed"} & set(ev.flags)):
                    c.flag(imp, "nullable_mismatch", lines)
            if ev.type == "NULLABILITY_TIGHTENED" and kind == "app_writes":
                m = self.mapping(col, d.get("via_entity"), v)
                if m is not None and m.get("nullable"):
                    c.flag(imp, "null_write_risk", lines)

    def program(self, x: str, path: CascadePath, sev: str) -> None:
        """App consumers of a SQL program in the radius: all of them when it is hard (object level), only
        readers of its affected ocols / output parameters when it is soft."""
        hard = sev == "hard"
        sg, c = self.sg, self.c
        for v, d in self.app_edges(x):
            if hard:
                self.reach(v, path.hop + 1, path.nodes + (v,), path.kind, path.weight, d,
                           "call" if d["kind"] == "app_calls_proc" else "object_level")
            elif d["kind"] == "app_calls_proc":
                outs = {o for o in sg.consumers(x, "produces") if o in c.aff
                        and sg.node(o).get("ocol_kind") == "output_param"
                        and (sg.node(o).get("column") or "").lower() in set(d.get("output_params") or ())}
                if outs:
                    imp = self.reach(v, path.hop + 1, path.nodes + (v,), path.kind, path.weight, d, "contract")
                    if imp is not None and any(c.aff.get(o) for o in outs):
                        c.flag(imp, "result_set_type_change", d.get("lines") or ())
        for o in sg.consumers(x, "produces"):
            if not hard and o not in c.aff:
                continue
            for v, d in self.app_edges(o):
                imp = self.reach(v, path.hop + 1, path.nodes + (o, v), path.kind, path.weight, d,
                                 "object_level" if hard else "contract")
                if imp is not None and not hard and c.aff.get(o):
                    c.flag(imp, "result_set_type_change", d.get("lines") or ())

    def redefined(self) -> None:
        ev, sg, c, x = self.ev, self.sg, self.c, self.ev.target
        diff = ev.diff or {}
        sig = diff.get("signature", {})
        removed, changed = set(sig.get("removed") or ()), set(sig.get("changed") or ())
        added_required = set(sig.get("added_required") or ())
        params = (ev.after or {}).get("params") or {}
        required = [k for k, p in params.items() if p.get("default") is None and p.get("direction", "in") == "in"]
        for v, d in self.app_edges(x):
            if d["kind"] != "app_calls_proc":
                continue
            flags: list[str] = []
            bound = set(d.get("param_bindings") or ())
            pos = d.get("positional_args")
            if bound & removed or (pos is None and added_required - bound):
                flags.append("signature_change")
            if pos is not None and (pos > len(params) or pos < len(required)):
                flags.append("param_count_mismatch")
            if bound & changed:
                flags.append("param_type_conflict")
            if flags:
                imp = self.reach(v, 1, (x, v), "call", 1.0, d, "contract")
                for f in flags:
                    c.flag(imp, f, d.get("lines") or ())
        gone = set(diff.get("output_columns", {}).get("removed") or ())
        for o in sg.consumers(x, "produces"):
            if sg.node(o).get("column") in gone:
                for v, d in self.app_edges(o):
                    imp = self.reach(v, 1, (x, o, v), "schema", 1.0, d, "contract")
                    c.flag(imp, "output_column_removed", d.get("lines") or ())

    def add_column(self) -> None:
        after = self.ev.after or {}
        if after.get("nullable", True) or after.get("has_default"):
            return
        table = self.ev.target
        for src in [table] + self.sg.consumers(table, "has_column"):
            for v, d in self.app_edges(src):
                if d["kind"] == "app_writes" and set(d.get("op") or ()) & {"insert", "merge_insert"}:
                    imp = self.reach(v, 1, (table, v), "schema", 1.0, d, "contract")
                    self.c.flag(imp, "missing_required_column", d.get("lines") or ())

    # --- run --------------------------------------------------------------------------------------------
    def run(self) -> None:
        ev, sg, c = self.ev, self.sg, self.c
        t = ev.type
        seed = CascadePath((ev.target,), "schema", 0, 1.0)
        if t in ("DROP_COLUMN", "TYPE_CHANGE", "NULLABILITY_TIGHTENED", "RENAME_COLUMN"):
            self.column(ev.target, seed, "direct")
        elif t in ("DROP_TABLE", "RENAME_TABLE"):
            for v, d in self.app_edges(ev.target):
                self.reach(v, 1, (ev.target, v), "schema", 1.0, d, "direct")
            for col in sg.consumers(ev.target, "has_column"):
                self.column(col, CascadePath((ev.target, col), "schema", 0, 1.0), "direct")
        elif t == "ADD_COLUMN":
            self.add_column()
        elif t == "OBJECT_REDEFINED":
            self.redefined()
        elif t == "DROP_OBJECT":
            self.program(ev.target, seed, "hard")
        for col, path in sorted(c.data_cols.items()):
            self.column(col, path, "data")
        for imp in sorted(list(c.nodes.values()), key=lambda n: n.node_id):
            if imp.kind in APP_KINDS:
                continue
            best = c.best_path(imp)
            if imp.kind in _PROGRAMS:
                self.program(imp.node_id, best, imp.severity)
            elif imp.kind == "column":       # a computed column in the radius
                self.column(imp.node_id, best, "object_level" if imp.severity == "hard" else "contract")

    def finish(self) -> None:
        c = self.c
        for imp in self.found.values():
            node = self.sg.node(imp.node_id)
            if node.get("needs_review"):
                imp.needs_review = True
            a = self.app.nodes.get(imp.node_id) if self.app else None
            if a is not None and a.comparisons:
                c._type_contacts(imp, a.comparisons, None)
                if self.ev.type == "NULLABILITY_TIGHTENED":
                    for cmp in a.comparisons:
                        if (cmp.op in ("set", "values") and self.ev.target in cmp.left.refs
                                and (cmp.right.kind in ("variable", "parameter")
                                     or (cmp.right.kind == "literal" and cmp.right.text.upper() == "NULL"))):
                            c.flag(imp, "null_write_risk", [cmp.line])
            hard = bool(imp.causes & {"object_level", "call"} or imp.flags & APP_HARD_FLAGS
                        or ("direct" in imp.causes and self.ev.hard))
            if imp.reach_weight <= APP_WEAK:
                hard, imp.needs_review = False, True
            imp.severity = "hard" if hard else "soft"
            if "data" in imp.causes:
                c.flag(imp, "data_path")
            hub = node.get("hits_hub") or 0.0
            best = max(p.weight * c.decay ** max(p.hop - 1, 0) * (DATA_FACTOR if p.upstream == "data" else 1.0)
                       for p in imp.paths)
            imp.impact = best * (0.5 + 0.5 * hub)
            imp.paths.sort(key=lambda p: (p.hop, _KIND_ORDER[p.upstream or "schema"], -p.weight, p.nodes))
            c.nodes[imp.node_id] = imp


def blast_radius(sg: SpireGraph, model: Batch1Model, ev: MutationEvent, *, max_hops: int = MAX_HOPS,
                 decay: float = DECAY, data_paths: bool = False) -> BlastRadius:
    """Blockers, info and the ranked, hop-bucketed radius of one event (§4.7 ``blast-radius``)."""
    blockers, info = find_blockers(sg, ev)
    c = _Cascade(sg, model, ev, max_hops=max_hops, decay=decay, data_paths=data_paths)
    if ev.resolved and ev.target in sg:
        c.run()
        c.finish()
        if getattr(model, "app", None):
            a = _AppPass(c)
            a.run()
            a.finish()
    else:
        c.warnings.append(f"event target {ev.target} is not in the Batch 1 graph")
    auth = sg.node(ev.target).get("hits_authority") if ev.target in sg else None
    return BlastRadius(ev, blockers, info, c.nodes, dict(c.aff), auth,
                       {"max_hops": max_hops, "decay": decay, "data_paths": data_paths}, c.warnings,
                       [list(x) for x in c.cycles])


__all__ = ["APP_HARD_FLAGS", "BlastRadius", "CascadePath", "DATA_FACTOR", "DECAY", "ImpactNode", "MAX_HOPS",
           "NESTING_LIMIT", "TRIGGER_CAUSES", "blast_radius"]
