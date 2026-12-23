"""Batch 1 model → ``SpireGraph`` (PLAN.md §4.2).

Nodes come only from the pass-1 catalog, program output columns (``ocol:``) and ``##global`` temps; an
edge whose end is not a node is never created (the ref goes to the program's ``unresolved_refs``).

Edge construction, provider → consumer:

=================  =========================================================================================
``reads``          column / ocol / temp → program, one per (ref, program); ``clauses``, ``lines``, ``via_*``
                   flags; table / ``##temp`` object-level reads (``object_level``)
``references``     view / TVF → program that uses it as a source (object level; keeps the read/write core
                   bipartite: entity ↔ program)
``writes``         program → column / table / temp; ``op``, ``lines``, ``positional``
``derives``        column / ocol → ocol (projection) **or persisted column** (``by`` writer programs)
``invokes``        scalar func → program / computed column / constraint; ``clauses``, ``arg_bindings``
``exec_by``        callee proc → caller proc; ``sites`` (one dict per call), ``in_try_catch`` = every site
``produces``       view / TVF / proc → its ocols (structural)
``computes``       column → computed column
``schema_bound``   column / table / func / view → schemabound view or func
``fires``          table → trigger; ``timing``, ``events``, ``update_columns`` (§3.5)
``trigger_exec``   trigger → proc it EXECs: the only caller → callee edge, for trigger chains (§5.3); same
                   ``lines`` / ``sites`` / ``in_try_catch`` as the ``exec_by`` it accompanies
``fk``             parent → child table, ``fk_rev`` child → parent
``has_column``     table → column (also ``##temp`` → its columns); ``has_constraint`` table / column →
                   constraint (``role``: key | include | ref | expression)
``resolves_to``    synonym → its local target
``app_*``          SQL node → C# / Python node (§10): ``app_maps_entity``, ``app_reads``, ``app_writes``,
                   ``app_calls_proc``; ``weight`` from ``confidence_source``; ``app_contains`` class / module →
                   member (structural). Only when the model carries application code (``model.app``).
=================  =========================================================================================
"""

from __future__ import annotations

import re
from dataclasses import asdict

from spire.graph.model import W_DEFAULT, W_WEAK, W_WILDCARD, SpireGraph
from spire.sql.batch1_loader import Batch1Model
from spire.sql.catalog import Catalog
from spire.sql.identifiers import column_id
from spire.sql.lineage import ProgramLineage, StatementLineage, Usage

_WEAK_VIA = {"dynamic", "ambiguous", "literal", "dynamic_unresolved"}


def _id_name(node_id: str) -> tuple[str, str | None]:
    """``column:dbo.orders.status`` → ('dbo.orders.status', 'dbo')."""
    body = node_id.split(":", 1)[1]
    schema = body.split(".", 1)[0] if "." in body and not body.startswith("#") else None
    return body, schema


def _read_attrs(u: Usage) -> dict:
    via = set(u.via)
    weight = W_WEAK if via & _WEAK_VIA else (W_WILDCARD if "wildcard" in via else W_DEFAULT)
    return {
        "clauses": set(u.clauses), "lines": set(u.lines), "weight": weight,
        "via_wildcard": "wildcard" in via, "via_dynamic": "dynamic" in via, "via_local": "local" in via,
        "via_synonym": "synonym" in via, "via_inherited": "inherited" in via,
        "dynamic_unresolved": "dynamic_unresolved" in via, "ambiguous": "ambiguous" in via,
    }


class _Builder:
    def __init__(self, model: Batch1Model) -> None:
        self.m = model
        self.cat: Catalog = model.catalog
        self.sg = SpireGraph()
        self.warnings: list[str] = []

    # --- nodes ------------------------------------------------------------------------------------------
    def entity_nodes(self) -> None:
        for t in self.cat.tables.values():
            self.sg.add_node(t.id, "table", name=t.name.canonical, schema=t.name.schema, database=self.cat.database,
                             external=False, source_file=t.source_file, start_line=t.start_line,
                             end_line=t.end_line, definition=t.definition, unresolved_refs=[])
            for c in t.columns.values():
                cid = column_id(t.name, c.name)
                self.sg.add_node(cid, "column", name=f"{t.name.canonical}.{c.name}", schema=t.name.schema,
                                 table=t.id, column=c.name, ordinal=c.ordinal, data_type=c.data_type,
                                 nullable=c.nullable, is_pk=c.is_pk, is_identity=c.is_identity,
                                 is_computed=c.is_computed, computed_expr=c.computed_expr, persisted=c.persisted,
                                 external=False, source_file=t.source_file, start_line=c.line)
                self.sg.add_edge(t.id, cid, "has_column")
        for g in self.m.analyzer.globals.temps.values():
            self.sg.add_node(g.id, "temp", name=g.name, schema=None, temp_level="table", created_by=g.created_by,
                             external=False)
            for c in g.columns.values():
                cid = g.column_id(c.name)
                self.sg.add_node(cid, "temp", name=f"{g.name}.{c.name}", schema=None, temp_level="column",
                                 table=g.id, column=c.name, ordinal=c.ordinal, data_type=c.data_type,
                                 persisted=True, external=False)
                self.sg.add_edge(g.id, cid, "has_column")

    def constraint_nodes(self) -> None:
        for k in self.cat.constraints.values():
            t = self.cat.table(k.table)
            if t is None:
                continue
            self.sg.add_node(k.id, "constraint", name=k.name, schema=t.name.schema, constraint_kind=k.kind,
                             table=t.id, columns=list(k.columns), include=list(k.include),
                             ref_table=f"table:{k.ref_table}" if k.ref_table else None,
                             ref_columns=list(k.ref_columns), expression=k.expression, auto=k.auto,
                             index_type=k.index_type, source_file=k.source_file, start_line=k.line,
                             unresolved_refs=[])
            self.sg.add_edge(t.id, k.id, "has_constraint", role="table")
            for role, cols in (("key", k.columns), ("include", k.include)):
                for c in cols:
                    if c in t.columns:
                        self.sg.add_edge(column_id(t.name, c), k.id, "has_constraint", role=role)
            if k.kind == "FOREIGN_KEY" and k.ref_table:
                parent = self.cat.table(k.ref_table)
                if parent is not None:
                    for c in k.ref_columns:
                        if c in parent.columns:
                            self.sg.add_edge(column_id(parent.name, c), k.id, "has_constraint", role="ref")
                    self.sg.add_edge(parent.id, t.id, "fk", constraints={k.id},
                                     columns=list(k.columns), ref_columns=list(k.ref_columns))
                    self.sg.add_edge(t.id, parent.id, "fk_rev", constraints={k.id})
            if k.kind == "CHECK" and k.expression:   # table-level CHECKs name their columns in the expression
                words = set(re.findall(r"[a-z_][\w$#@]*", k.expression.lower().replace("[", "").replace("]", "")))
                for c in t.columns:
                    if c in words and c not in k.columns:
                        self.sg.add_edge(column_id(t.name, c), k.id, "has_constraint", role="expression")

    def program_nodes(self) -> None:
        for pid, pl in self.m.programs.items():
            info = self.cat.program(pid.split(":", 1)[1])
            fl = self.m.flags.get(pid)
            flags = fl.as_dict() if fl else {}
            attrs = dict(
                name=info.name.canonical, schema=info.name.schema, database=self.cat.database, external=False,
                source_file=info.source_file, start_line=info.start_line, end_line=info.end_line,
                definition=info.definition, params=[asdict(p) for p in info.params],
                schemabound=info.schemabound, unresolved_refs=list(pl.unresolved),
                flag_evidence={k: list(v) for k, v in (fl.evidence.items() if fl else [])},
                needs_review=bool(flags.get("has_dynamic_sql")), **flags,
            )
            if info.kind == "func":
                attrs.update(func_type=info.func_type, return_type=info.return_type)
            if info.kind == "proc":
                attrs.update(result_sets=len(pl.result_set_columns()), rs_wildcard=pl.rs_wildcard)
            if info.kind == "trigger":
                attrs.update(parent_table=f"table:{info.parent_table.canonical}" if info.parent_table else None,
                             timing=info.timing, events=list(info.events), update_columns=pl.update_columns)
            self.sg.add_node(pid, info.kind, **attrs)
        for s in self.cat.synonyms.values():
            self.sg.add_node(s.id, "synonym", name=s.name.canonical, schema=s.name.schema,
                             target=s.target.full if s.external else s.target.canonical,
                             resolved=s.resolved_id is not None, external_target=s.external,
                             source_file=s.source_file, start_line=s.line)

    def ocol_nodes(self) -> None:
        ocols = self.m.ocols()
        for o in ocols.values():   # all nodes first: an ocol may derive from another program's ocol
            body, schema = _id_name(o.id)
            self.sg.add_node(o.id, "ocol", name=body, schema=schema, owner=o.owner, ocol_kind=o.ocol_kind,
                             column=o.name, ordinal=o.ordinal, rs_index=o.rs_index, data_type=o.data_type,
                             transform=o.transform, wildcard=o.wildcard, external=False)
            self.sg.add_edge(o.owner, o.id, "produces")
        for o in ocols.values():
            for r in sorted(o.refs):
                self._edge_or_unresolved(r, o.id, "derives", o.owner, transform=o.transform, by={o.owner})

    # --- edges ------------------------------------------------------------------------------------------
    def _edge_or_unresolved(self, provider: str, consumer: str, kind: str, program: str, **attrs) -> bool:
        if provider in self.sg and consumer in self.sg:
            self.sg.add_edge(provider, consumer, kind, **attrs)
            return True
        missing = provider if provider not in self.sg else consumer
        refs = self.sg.node(program).setdefault("unresolved_refs", [])
        if missing not in refs:
            refs.append(missing)
        self.warnings.append(f"{program}: {kind} edge to unknown node {missing}")
        return False

    def lineage_edges(self) -> None:
        for pid, pl in self.m.programs.items():
            for s in pl.statements:
                self._statement_edges(pid, s)
            self._call_edges(pid, pl)
            for u in pl.invokes:
                self._edge_or_unresolved(u.func_id, pid, "invokes", pid, clauses={u.clause},
                                         lines={u.line} if u.line else set(),
                                         arg_bindings=[asdict(a) | {"derives": sorted(a.derives)} for a in u.args])
            if self.sg.node(pid).get("schemabound"):
                self._schema_bound(pid, pl)

    def _statement_edges(self, pid: str, s: StatementLineage) -> None:
        for ref, u in s.reads.items():
            self._edge_or_unresolved(ref, pid, "reads", pid, **_read_attrs(u))
        for ref, u in s.object_reads.items():
            if ref.startswith("dynamic:"):
                self.sg.node(pid)["dynamic_unresolved"] = True
                continue
            kind = "references" if ref.startswith(("view:", "func:")) else "reads"
            attrs = _read_attrs(u) | {"object_level": True}
            self._edge_or_unresolved(ref, pid, kind, pid, **attrs)
        through_local = any("local" in r.via for r in s.refs)
        for ref, w in s.writes.items():
            self._edge_or_unresolved(pid, ref, "writes", pid, op=set(w.ops), lines=set(w.lines),
                                     positional=w.positional)
            if ref.startswith(("column:", "temp:")) and w.derives:
                transform = "direct" if len(w.derives) == 1 else "expression"
                for d in sorted(w.derives):
                    self._edge_or_unresolved(d, ref, "derives", pid, transform=transform, by={pid},
                                             lines=set(w.lines), via_locals=through_local,
                                             positional=w.positional)

    def _call_edges(self, pid: str, pl: ProgramLineage) -> None:
        sites: dict[str, list] = {}
        for c in pl.calls:
            if c.dynamic or not c.callee_id or not c.callee_id.startswith("proc:"):
                continue
            sites.setdefault(c.callee_id, []).append(c)
        for callee, cs in sites.items():
            recs = [{
                "line": c.line, "in_try": c.in_try, "in_catch": c.in_catch, "return_var": c.return_var,
                "insert_exec_target": c.insert_exec_target, "output_bindings": dict(c.output_bindings),
                "via_synonym": c.via_synonym,
                "arg_bindings": {(a.param or f"${i}"): asdict(a) | {"derives": sorted(a.derives)}
                                 for i, a in enumerate(c.args, 1)},
            } for c in cs]
            lines, in_try_catch = {c.line for c in cs if c.line}, all(c.in_try_catch for c in cs)
            added = self._edge_or_unresolved(
                callee, pid, "exec_by", pid, lines=lines, sites=recs, in_try_catch=in_try_catch,
                insert_exec_target=next((c.insert_exec_target for c in cs if c.insert_exec_target), None),
                output_bindings={k: v for c in cs for k, v in c.output_bindings.items()},
                return_var=next((c.return_var for c in cs if c.return_var), None))
            if added and self.sg.node(pid)["kind"] == "trigger":
                self.sg.add_edge(pid, callee, "trigger_exec", lines=set(lines), sites=recs, in_try_catch=in_try_catch)

    def _schema_bound(self, pid: str, pl: ProgramLineage) -> None:
        by_table: dict[str, set[str]] = {}
        for ref in pl.reads():
            if ref.startswith("column:") and ref in self.sg:
                self.sg.add_edge(ref, pid, "schema_bound")
                by_table.setdefault(self.sg.node(ref)["table"], set()).add(self.sg.node(ref)["column"])
        for ref in pl.object_reads():
            if ref in self.sg and not ref.startswith("dynamic:"):
                by_table.setdefault(ref, set())
        for u in pl.invokes:
            by_table.setdefault(u.func_id, set())
        for obj, cols in by_table.items():
            if obj in self.sg:
                self.sg.add_edge(obj, pid, "schema_bound", columns=set(cols))

    def catalog_edges(self) -> None:
        for link in self.m.expression_links:
            if link.consumer.startswith("column:"):
                for r in sorted(link.computes):
                    self.sg.add_edge(r, link.consumer, "computes", lines={self.sg.node(link.consumer)["start_line"]})
            for u in link.invokes:
                owner = self.sg.node(link.consumer).get("table") if link.consumer.startswith("column:") else link.consumer
                self._edge_or_unresolved(u.func_id, link.consumer, "invokes", owner or link.consumer,
                                         clauses={u.clause}, lines={u.line} if u.line else set(),
                                         arg_bindings=[asdict(a) | {"derives": sorted(a.derives)} for a in u.args])
        for p in self.cat.programs.values():
            if p.kind == "trigger" and p.parent_table is not None:
                t = self.cat.table(p.parent_table)
                if t is not None:
                    pl = self.m.programs.get(p.id)
                    self.sg.add_edge(t.id, p.id, "fires", timing=p.timing, events=list(p.events),
                                     update_columns=pl.update_columns if pl else None)
        for s in self.cat.synonyms.values():
            if s.resolved_id and s.resolved_id in self.sg:
                self.sg.add_edge(s.id, s.resolved_id, "resolves_to")

    def app_graph(self) -> None:
        """Application nodes and their SQL → app edges (§4.2, §10). Scanners resolve against the same
        catalog, so an edge to an unknown SQL node only warns (never a phantom node)."""
        app = self.m.app
        if not app:
            return
        for n in sorted(app.nodes.values(), key=lambda n: n.id):
            self.sg.add_node(n.id, n.kind, name=n.name, schema=None, language=n.language, file_path=n.file_path,
                             source_file=n.file_path, start_line=n.start_line, end_line=n.end_line,
                             signature=n.signature, definition=n.definition, parent=n.parent,
                             framework_tags=set(n.framework_tags),
                             class_role=n.class_role, app_flags=set(n.flags),
                             unresolved_refs=list(n.unresolved_refs),
                             needs_review=bool(n.flags & {"needs_review", "dynamic_unresolved"}))
        for parent, child in sorted(app.contains):
            if parent in self.sg and child in self.sg:
                self.sg.add_edge(parent, child, "app_contains")
        for r in sorted(app.refs.values(), key=lambda r: r.key):
            attrs = {k: (set(v) if isinstance(v, (set, frozenset)) else v) for k, v in r.attrs.items()}
            self._edge_or_unresolved(r.source, r.target, r.kind, r.target, weight=r.weight,
                                     confidence_source=r.confidence_source, api=r.api, lines=set(r.lines), **attrs)

    def build(self) -> SpireGraph:
        self.entity_nodes()
        self.constraint_nodes()
        self.program_nodes()
        self.ocol_nodes()
        self.lineage_edges()
        self.catalog_edges()
        self.app_graph()
        self.sg.g.graph["database"] = self.cat.database
        self.sg.g.graph["warnings"] = list(self.warnings)
        return self.sg


def build_graph(model: Batch1Model) -> SpireGraph:
    return _Builder(model).build()


__all__ = ["build_graph"]
