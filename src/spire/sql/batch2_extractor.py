"""Batch 2: a migration script → mutation events (PLAN.md §4.4).

Every statement of the migration becomes at most one ``MutationEvent`` per affected object:

==========================  =================================================================================
``DROP_COLUMN``             ``ALTER TABLE t DROP COLUMN a[, b]`` (one event per column)
``TYPE_CHANGE``             ``ALTER TABLE t ALTER COLUMN c <type> [NULL | NOT NULL]`` with a new type, or the same
                            type with nullability reset to NULL (``implicit_nullability_change``)
``NULLABILITY_TIGHTENED``   ``ALTER COLUMN`` keeping the type, NULL → NOT NULL (``data_validation_required``)
``RENAME_COLUMN``           ``sp_rename 't.c', 'new', 'COLUMN'`` (positional or named arguments)
``RENAME_TABLE``            ``sp_rename 't', 'new'`` (objtype omitted / ``OBJECT``)
``DROP_CONSTRAINT``         ``ALTER TABLE t DROP CONSTRAINT k``
``DROP_TABLE``              ``DROP TABLE t``
``ADD_COLUMN``              ``ALTER TABLE t ADD c <type>`` (affects positional INSERT and wildcard result sets)
``OBJECT_REDEFINED``        ``ALTER`` / ``CREATE OR ALTER`` of an existing view / proc / func / trigger, with a
                            lineage diff: reads, writes, flags, signature and result-set contract
``DROP_OBJECT``             ``DROP VIEW | PROCEDURE | FUNCTION | TRIGGER`` (not in the original §4.4 list)
==========================  =================================================================================

Events are analysed against the **Batch 1 baseline**: ``target`` is always a Batch 1 node id. A rolling
state follows the migration so that later statements still resolve: after ``sp_rename 'dbo.Orders.Status',
'OrderStatus'`` a later ``ALTER COLUMN OrderStatus`` targets ``column:dbo.orders.status``. Names are resolved
through synonyms (``via_synonym``). A target that is not in Batch 1 gives ``resolved = False``.

``TYPE_CHANGE`` flags: ``widening`` / ``narrowing`` / ``family_change``, ``data_conversion_risk`` (family change
or narrowing), ``implicit_nullability_change`` (``ALTER COLUMN`` without ``NULL`` / ``NOT NULL`` on a NOT NULL
column: SQL Server makes it nullable).
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable

import sqlglot
from sqlglot import exp
from sqlglot.errors import ErrorLevel

from spire.sql import sqltypes
from spire.sql.batch1_loader import Batch1Model
from spire.sql.batching import SqlBatch, SqlSourceFile, split_go_batches
from spire.sql.catalog import Catalog, ProgramInfo, _Builder, type_of
from spire.sql.flags import detect_flags
from spire.sql.identifiers import ObjectName, column_id, from_table, node_id, split_parts, unquote
from spire.sql.lexer import sniff_header, try_lex
from spire.sql.lineage import Analyzer, ProgramLineage

EVENT_TYPES = (
    "DROP_COLUMN", "TYPE_CHANGE", "NULLABILITY_TIGHTENED", "RENAME_COLUMN", "RENAME_TABLE", "DROP_CONSTRAINT",
    "DROP_TABLE", "ADD_COLUMN", "OBJECT_REDEFINED", "DROP_OBJECT",
)
HARD_EVENTS = frozenset({"DROP_COLUMN", "RENAME_COLUMN", "RENAME_TABLE", "DROP_TABLE", "DROP_OBJECT"})
VALUE_EVENTS = frozenset({"TYPE_CHANGE", "NULLABILITY_TIGHTENED"})   # the values themselves change
_PROGRAM_WORDS = {"PROCEDURE": "proc", "PROC": "proc", "VIEW": "view", "FUNCTION": "func", "TRIGGER": "trigger"}


@dataclass
class MutationEvent:
    id: str
    type: str
    target: str                         # Batch 1 node id (or the would-be id when unresolved)
    statement: str
    source_file: str
    start_line: int
    end_line: int
    before: dict | None = None
    after: dict | None = None
    resolved: bool = True
    flags: list[str] = field(default_factory=list)
    via_synonym: str | None = None
    diff: dict | None = None            # OBJECT_REDEFINED
    index: int = 0                      # order in the migration

    @property
    def table(self) -> str | None:
        """The table a column / constraint event belongs to (``table:dbo.orders``)."""
        if self.target.startswith("table:"):
            return self.target
        if self.target.startswith("column:"):
            return "table:" + self.target.split(":", 1)[1].rsplit(".", 1)[0]
        if self.before and self.before.get("table"):
            return self.before["table"]
        return None

    @property
    def hard(self) -> bool:
        return self.type in HARD_EVENTS

    def to_dict(self) -> dict:
        d = asdict(self)
        d["flags"] = sorted(self.flags)
        return d


@dataclass
class Batch2Result:
    events: list[MutationEvent] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def event(self, event_id: str) -> MutationEvent:
        for e in self.events:
            if e.id == event_id:
                return e
        raise KeyError(event_id)


def _obj(canonical: str) -> ObjectName:
    schema, name = canonical.split(".", 1)
    return ObjectName(name, schema)


def _column_state(cat: Catalog, table: str, col: str) -> dict | None:
    t = cat.table(table)
    c = t.column(col) if t else None
    if c is None:
        return None
    return {"table": t.id, "column": c.name, "data_type": c.data_type, "nullable": c.nullable,
            "is_computed": c.is_computed, "ordinal": c.ordinal}


def _program_contract(cat: Catalog, info: ProgramInfo, pl: ProgramLineage | None) -> dict:
    flags = detect_flags(info.batch.text, synonyms=list(cat.synonyms)).as_dict()
    reads = sorted(r for r in (pl.reads() if pl else {}) if r.startswith(("column:", "ocol:", "temp:")))
    writes = sorted(pl.writes()) if pl else []
    rs = [[c.name for c in cols] for _, cols in pl.result_set_columns()] if pl else []
    ocols = [c.name for c in pl.output_columns] if pl and pl.output_columns is not None else []
    return {
        "params": {p.name: {"type": p.data_type, "direction": p.direction, "default": p.default}
                   for p in info.params},
        "reads": reads, "writes": writes, "flags": sorted(k for k, v in flags.items() if v),
        "result_sets": rs, "output_columns": ocols,
        "calls": sorted({c.callee_id for c in pl.calls if c.callee_id}) if pl else [],
    }


def contract_diff(before: dict, after: dict) -> dict:
    """The §4.4 ``OBJECT_REDEFINED`` diff: what changed in reads / writes / flags / signature / result sets."""
    def sets(key: str) -> dict:
        b, a = set(before[key]), set(after[key])
        return {"added": sorted(a - b), "removed": sorted(b - a)}

    bp, ap = before["params"], after["params"]
    changed = sorted(p for p in set(bp) & set(ap) if bp[p] != ap[p])
    return {
        "reads": sets("reads"), "writes": sets("writes"), "flags": sets("flags"), "calls": sets("calls"),
        "signature": {"added": sorted(set(ap) - set(bp)), "removed": sorted(set(bp) - set(ap)), "changed": changed,
                      "added_required": sorted(p for p in set(ap) - set(bp) if ap[p]["default"] is None)},
        "result_sets": {"before": before["result_sets"], "after": after["result_sets"],
                        "changed": before["result_sets"] != after["result_sets"]},
        "output_columns": {"added": sorted(set(after["output_columns"]) - set(before["output_columns"])),
                           "removed": sorted(set(before["output_columns"]) - set(after["output_columns"]))},
    }


class _Extractor:
    def __init__(self, model: Batch1Model) -> None:
        self.m = model
        self.cat = model.catalog
        self.out = Batch2Result()
        self.table_alias: dict[str, str] = {}                  # renamed canonical → Batch 1 table canonical
        self.col_alias: dict[tuple[str, str], str] = {}        # (Batch 1 table canonical, new name) → old name
        self.dropped: set[str] = set()                          # node ids dropped earlier in the migration
        self.renamed_away: set[tuple[str, str]] = set()         # (table, old column name) renamed earlier

    # --- name resolution (rolling) ----------------------------------------------------------------------
    def table(self, name: ObjectName) -> tuple[str | None, str | None]:
        """(Batch 1 table canonical | None, synonym id | None)."""
        key = name.canonical
        if key in self.table_alias:
            return self.table_alias[key], None
        if self.cat.is_external(name):
            return None, None
        res = self.cat.resolve(name)
        if res.kind == "table":
            return res.name.canonical, res.via_synonym
        return None, res.via_synonym

    def column(self, table: str, name: str) -> str:
        n = unquote(name)
        return self.col_alias.get((table, n), n)

    # --- events -----------------------------------------------------------------------------------------
    def emit(self, batch: SqlBatch, line: int, statement: str, type_: str, target: str, *,
             written: tuple[str, str] | None = None, **kw) -> MutationEvent:
        idx = len(self.out.events)
        eid = f"{Path(batch.file).stem}:{line}" + (f".{kw.pop('part')}" if "part" in kw else "")
        n, base = 2, eid
        while any(e.id == eid for e in self.out.events):
            eid, n = f"{base}#{n}", n + 1
        ev = MutationEvent(id=eid, type=type_, target=target, statement=" ".join(statement.split()), source_file=batch.file,
                           start_line=line, end_line=batch.end_line, index=idx, **kw)
        if ev.resolved and target in self.dropped:
            ev.flags.append("target_dropped_earlier")
        if written and written in self.renamed_away and written not in self.col_alias:
            ev.flags.append("target_renamed_earlier")   # the statement names a column that no longer exists
        self.out.events.append(ev)
        return ev

    def warn(self, batch: SqlBatch, line: int, msg: str) -> None:
        self.out.warnings.append(f"{batch.file}:{line}: {msg}")

    def alter_table(self, st: exp.Alter, batch: SqlBatch, line: int, text: str) -> None:
        name = from_table(st.this)
        tkey, syn = self.table(name)
        tid = f"table:{tkey or name.canonical}"
        for k, action in enumerate(st.args.get("actions") or []):
            part = {"part": k + 1} if len(st.args["actions"]) > 1 else {}
            if isinstance(action, exp.AlterColumn):
                self.alter_column(action, batch, line, text, tkey, name, syn, part)
            elif isinstance(action, exp.Drop) and str(action.args.get("kind")).upper() == "COLUMN":
                for j, c in enumerate(action.args.get("tables") or []):
                    p = {"part": f"{k + 1}.{j + 1}"} if len(action.args["tables"]) > 1 else part
                    col = self.column(tkey, c.name) if tkey else unquote(c.name)
                    before = _column_state(self.cat, tkey, col) if tkey else None
                    target = column_id(_obj(tkey or name.canonical), col)
                    self.emit(batch, line, text, "DROP_COLUMN", target, before=before, resolved=before is not None,
                              via_synonym=syn, written=(tkey, unquote(c.name)) if tkey else None, **p)
                    self.dropped.add(target)
            elif isinstance(action, exp.Drop) and str(action.args.get("kind")).upper() == "CONSTRAINT":
                for c in action.args.get("tables") or []:
                    self.drop_constraint(unquote(c.name), tkey, name, batch, line, text, syn, part)
            elif isinstance(action, exp.ColumnDef):
                col = action.name.lower()
                dtype = type_of(action.args.get("kind"))
                nullable, after = True, {}
                for cc in action.args.get("constraints") or []:
                    if isinstance(cc.args.get("kind"), exp.NotNullColumnConstraint):
                        nullable = bool(cc.args["kind"].args.get("allow_null"))
                    elif isinstance(cc.args.get("kind"), (exp.DefaultColumnConstraint,
                                                          exp.GeneratedAsIdentityColumnConstraint)):
                        after["has_default"] = True     # app inserts may omit it (§10.4)
                exists = tkey is not None and self.cat.table(tkey).column(col) is not None
                self.emit(batch, line, text, "ADD_COLUMN", tid, resolved=tkey is not None, via_synonym=syn,
                          after={"column": col, "data_type": dtype, "nullable": nullable, **after},
                          flags=["column_exists"] if exists else [], **part)
            elif isinstance(action, exp.AddConstraint):
                self.warn(batch, line, "ADD CONSTRAINT has no downstream impact (not an event)")
            else:
                self.warn(batch, line, f"unsupported ALTER TABLE action {type(action).__name__}")

    def alter_column(self, action: exp.AlterColumn, batch: SqlBatch, line: int, text: str, tkey: str | None,
                     name: ObjectName, syn: str | None, part: dict) -> None:
        col = self.column(tkey, action.name) if tkey else unquote(action.name)
        kw = {"written": (tkey, unquote(action.name))} if tkey else {}
        part = {**part, **kw}
        before = _column_state(self.cat, tkey, col) if tkey else None
        target = column_id(_obj(tkey or name.canonical), col)
        new_type = type_of(action.args.get("dtype"))
        allow = action.args.get("allow_null")
        flags: list[str] = []
        if allow is None:
            nullable = True                       # SQL Server: ALTER COLUMN without NULL / NOT NULL → NULL
            if before is not None and not before["nullable"]:
                flags.append("implicit_nullability_change")
        else:
            nullable = bool(allow)
        after = {"table": before["table"] if before else f"table:{name.canonical}", "column": col,
                 "data_type": new_type, "nullable": nullable}
        if before is None:
            self.emit(batch, line, text, "TYPE_CHANGE", target, after=after, resolved=False, via_synonym=syn, **part)
            return
        cmp = sqltypes.compare(before["data_type"], new_type)
        if cmp == "same":
            if before["nullable"] and not nullable:
                self.emit(batch, line, text, "NULLABILITY_TIGHTENED", target, before=before, after=after,
                          flags=["data_validation_required"], via_synonym=syn, **part)
                return
            if before["nullable"] == nullable:
                flags.append("no_change")
            else:
                flags.append("nullability_relaxed")
        else:
            flags.append(cmp if cmp != "unknown" else "type_unknown")
            if cmp in ("family_change", "narrowing"):
                flags.append("data_conversion_risk")
        if before["nullable"] and not nullable:
            flags.append("data_validation_required")
        self.emit(batch, line, text, "TYPE_CHANGE", target, before=before, after=after, flags=flags,
                  via_synonym=syn, **part)

    def drop_constraint(self, cname: str, tkey: str | None, name: ObjectName, batch: SqlBatch, line: int, text: str,
                        syn: str | None, part: dict) -> None:
        schema = (tkey or name.canonical).split(".", 1)[0]
        cands = [node_id("constraint", ObjectName(cname, schema))]
        if tkey:
            cands.append(f"constraint:{tkey}.{cname}")   # indexes are table-scoped
        hit = next((c for c in cands if c in self.cat.constraints), None)
        k = self.cat.constraints.get(hit) if hit else None
        before = ({"table": f"table:{k.table}", "kind": k.kind, "columns": list(k.columns), "include": list(k.include),
                   "ref_table": f"table:{k.ref_table}" if k.ref_table else None, "ref_columns": list(k.ref_columns),
                   "expression": k.expression} if k else None)
        self.emit(batch, line, text, "DROP_CONSTRAINT", hit or cands[0], before=before, resolved=k is not None,
                  via_synonym=syn, **part)
        if hit:
            self.dropped.add(hit)

    def sp_rename(self, st: exp.Execute, batch: SqlBatch, line: int, text: str) -> None:
        args: dict[str, str] = {}
        order = ["objname", "newname", "objtype"]
        for i, a in enumerate(st.expressions):
            if isinstance(a, exp.EQ) and isinstance(a.this, exp.Parameter):
                key, val = a.this.name.lower(), a.expression
            else:
                key, val = (order[i] if i < len(order) else f"arg{i}"), a
            if isinstance(val, (exp.Literal, exp.National)):
                args[key] = val.this
        objname, newname = args.get("objname"), args.get("newname")
        objtype = (args.get("objtype") or "").strip().upper()
        if not objname or not newname:
            self.warn(batch, line, "sp_rename without literal @objname / @newname")
            return
        try:
            parts = split_parts(objname)
        except ValueError:
            self.warn(batch, line, f"unreadable sp_rename object name {objname!r}")
            return
        new = unquote(newname.split(".")[-1])
        if objtype == "COLUMN":
            tparts, col = parts[:-1], parts[-1]
            tname = ObjectName(tparts[-1], tparts[-2] if len(tparts) > 1 and tparts[-2] else "dbo",
                               tparts[-3] if len(tparts) > 2 else None)
            tkey, syn = self.table(tname)
            col = self.column(tkey, col) if tkey else col
            before = _column_state(self.cat, tkey, col) if tkey else None
            target = column_id(_obj(tkey or tname.canonical), col)
            self.emit(batch, line, text, "RENAME_COLUMN", target, before=before, resolved=before is not None,
                      after={"column": new}, via_synonym=syn)
            if tkey:
                self.col_alias[(tkey, new)] = col
                self.renamed_away.add((tkey, col))
            return
        if objtype in ("", "OBJECT"):
            oname = ObjectName(parts[-1], parts[-2] if len(parts) > 1 and parts[-2] else "dbo")
            tkey, syn = self.table(oname)
            if tkey is not None:
                self.emit(batch, line, text, "RENAME_TABLE", f"table:{tkey}", resolved=True, via_synonym=syn,
                          before={"name": tkey}, after={"name": f"{oname.schema}.{new}"})
                self.table_alias[f"{oname.schema}.{new}"] = tkey
                return
            res = self.cat.resolve(oname)
            if res.kind in ("view", "proc", "func", "trigger"):
                self.warn(batch, line, f"sp_rename of {res.id}: renaming programs is not analysed")
                return
            self.emit(batch, line, text, "RENAME_TABLE", f"table:{oname.canonical}", resolved=False,
                      after={"name": f"{oname.schema}.{new}"})
            return
        self.warn(batch, line, f"sp_rename objtype {objtype} has no downstream impact (not an event)")

    def drop(self, st: exp.Drop, batch: SqlBatch, line: int, text: str) -> None:
        kind = str(st.args.get("kind")).upper()
        for t in st.args.get("tables") or []:
            if not isinstance(t, exp.Table):
                continue
            name = from_table(t)
            if kind == "TABLE":
                if t.this.args.get("temporary") or t.this.args.get("global_"):
                    continue
                tkey, syn = self.table(name)
                target = f"table:{tkey or name.canonical}"
                self.emit(batch, line, text, "DROP_TABLE", target, resolved=tkey is not None, via_synonym=syn)
                self.dropped.add(target)
            elif kind in _PROGRAM_WORDS:
                info = self.cat.program(name)
                target = info.id if info else node_id(_PROGRAM_WORDS[kind], name)
                self.emit(batch, line, text, "DROP_OBJECT", target, resolved=info is not None)
                self.dropped.add(target)
            else:
                self.warn(batch, line, f"DROP {kind} has no downstream impact (not an event)")

    def redefine(self, batch: SqlBatch, header) -> None:
        name = ObjectName(header.name.name, header.name.schema)
        old = self.cat.program(name)
        line = batch.start_line + header.line - 1
        if old is None or old.kind != header.kind:
            if header.verb == "ALTER":
                self.emit(batch, line, batch.text, "OBJECT_REDEFINED", node_id(header.kind, name), resolved=False)
            else:
                self.warn(batch, line, f"new {header.kind} {name.canonical} (no Batch 1 dependents)")
            return
        # analyse the new body against a copy of the Batch 1 catalog in which only this program changes
        b = _Builder()
        b.cat = copy.copy(self.cat)
        b.cat.programs = dict(self.cat.programs)
        b.cat.warnings = []
        toks, _ = try_lex(batch.text)
        b.program(toks, batch, header)
        new_info = b.cat.program(name)
        an = Analyzer(b.cat)
        an.globals = self.m.analyzer.globals
        an._inherit = self.m.analyzer._inherit   # noqa: SLF001 — same callers, same inherited #temps
        new_pl = an.program(new_info)
        before = _program_contract(self.cat, old, self.m.programs.get(old.id))
        after = _program_contract(b.cat, new_info, new_pl)
        diff = contract_diff(before, after)
        flags = [k for k in ("signature", "result_sets") if
                 (diff[k].get("changed") if k == "result_sets" else any(diff[k].values()))]
        flags = [f"{k}_changed" for k in flags]
        if diff["output_columns"]["removed"] or diff["output_columns"]["added"]:
            flags.append("output_columns_changed")
        self.emit(batch, line, batch.text, "OBJECT_REDEFINED", old.id, before=before, after=after, diff=diff,
                  flags=flags)

    # --- driver -----------------------------------------------------------------------------------------
    def batch(self, b: SqlBatch) -> None:
        toks, err = try_lex(b.text)
        if err:
            self.warn(b, b.start_line, err)
            return
        header = sniff_header(toks)
        if header and header.kind in ("proc", "view", "func", "trigger") and header.name:
            self.redefine(b, header)
            return
        stmts = [s for s in sqlglot.parse(b.text, read="tsql", error_level=ErrorLevel.IGNORE) if s is not None]
        for st in stmts:
            first = next((n.meta.get("line") for n in st.walk() if n.meta.get("line")), 1)
            line = b.file_line(first)
            text = b.text if len(stmts) == 1 or isinstance(st, exp.Command) else st.sql(dialect="tsql")
            if isinstance(st, exp.Alter) and str(st.args.get("kind")).upper() == "TABLE":
                self.alter_table(st, b, line, text)
            elif isinstance(st, exp.Drop):
                self.drop(st, b, line, text)
            elif isinstance(st, exp.Execute) and isinstance(st.this, exp.Table) and st.this.name.lower() == "sp_rename":
                self.sp_rename(st, b, line, text)
            elif isinstance(st, (exp.Create,)) and str(st.args.get("kind")).upper() == "TABLE":
                self.warn(b, line, "CREATE TABLE in the migration: no Batch 1 dependents")
            elif isinstance(st, exp.Command) and st.this.upper() == "ALTER":
                self.warn(b, line, f"unparsed ALTER: {' '.join(str(st.expression).split())[:60]}")
            elif isinstance(st, (exp.Insert, exp.Update, exp.Delete, exp.Merge, exp.Select)):
                self.warn(b, line, f"data change statement ({type(st).__name__.upper()}) is not a schema event")
            else:
                self.warn(b, line, f"statement {type(st).__name__} is not a schema event")


def extract_events(model: Batch1Model, items: Iterable[SqlSourceFile | str | Path]) -> Batch2Result:
    ex = _Extractor(model)
    for item in items:
        src = item if isinstance(item, SqlSourceFile) else SqlSourceFile.read(Path(item))
        res = split_go_batches(src)
        ex.out.warnings += res.warnings
        for b in res.batches:
            ex.batch(b)
    return ex.out


__all__ = ["Batch2Result", "EVENT_TYPES", "HARD_EVENTS", "MutationEvent", "VALUE_EVENTS", "contract_diff",
           "extract_events"]
