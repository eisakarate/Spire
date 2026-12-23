"""Pass 1: the Batch 1 catalog (PLAN.md §3.1). The only place entity / program identities are created.

- Tables, columns (type, nullability, identity, computed expression, persisted).
- Constraints: PK / UNIQUE / FK / CHECK / DEFAULT, plus indexes. Unnamed ones get deterministic ``$auto`` ids:
  ``constraint:<schema>.<table>.$auto_<kind>[_<cols>]``. Named constraints are schema-scoped
  (``constraint:dbo.pk_orders``); indexes are table-scoped (``constraint:dbo.orders.ix_…``).
- ``ALTER TABLE … ADD`` (columns, constraints, ``DEFAULT … FOR``) and ``CREATE INDEX`` fold into the
  table's **effective DDL**; they are applied after every ``CREATE``, so file order doesn't matter.
- Synonyms, and every program header (view / proc / func / trigger): params, ``RETURNS`` shape,
  ``SCHEMABINDING``, trigger parent table. Bodies are analysed in pass 2 (``lineage.py``).
- The current database: when ``USE`` / ``CREATE DATABASE`` name exactly one database across all files it
  applies everywhere; otherwise directives are applied in file order (with a warning).
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Iterable

import sqlglot
from sqlglot import exp
from sqlglot.errors import ErrorLevel

from spire.sql.batching import SqlBatch, SqlSourceFile, split_go_batches
from spire.sql.identifiers import DatabaseContext, ObjectName, from_table, node_id, parse_object_name, unquote
from spire.sql.lexer import Tok, database_directives, read_name, skip_parens, sniff_header, try_lex
from spire.sql.segments import find_body_start

PROGRAM_KINDS = ("view", "proc", "func", "trigger")


_TYPE_SPELLING = {"integer": "int", "numeric": "decimal"}   # sqlglot's generic names -> T-SQL spelling


def norm_type(text: str) -> str:
    s = re.sub(r"\s*,\s*", ",", text.strip()).lower()
    head, sep, rest = s.partition("(")
    return _TYPE_SPELLING.get(head.strip(), head.strip()) + sep + rest


def type_of(dt: exp.Expression | None) -> str | None:
    return None if dt is None else norm_type(dt.sql(dialect="tsql"))


def _sql(e: exp.Expression | None) -> str | None:
    return None if e is None else e.sql(dialect="tsql", comments=False)


def _line_of(e: exp.Expression) -> int | None:
    for node in e.walk():
        line = node.meta.get("line") if hasattr(node, "meta") else None
        if line:
            return line
    return None


@dataclass
class ColumnInfo:
    name: str                   # canonical (lower)
    display: str
    ordinal: int
    data_type: str | None       # None for computed columns
    nullable: bool = True
    is_identity: bool = False
    is_computed: bool = False
    computed_expr: str | None = None
    persisted: bool = False
    is_pk: bool = False
    line: int | None = None     # file line

    @property
    def insertable(self) -> bool:
        return not (self.is_identity or self.is_computed)


@dataclass
class ConstraintInfo:
    id: str
    name: str                   # display name, or the $auto id suffix
    kind: str                   # PRIMARY_KEY | UNIQUE | FOREIGN_KEY | CHECK | DEFAULT | INDEX
    table: str                  # canonical table name
    columns: list[str] = field(default_factory=list)
    include: list[str] = field(default_factory=list)
    ref_table: str | None = None
    ref_columns: list[str] = field(default_factory=list)
    expression: str | None = None
    auto: bool = False
    index_type: str | None = None   # e.g. "NONCLUSTERED INDEX", "UNIQUE CLUSTERED INDEX"
    filter: str | None = None
    source_file: str | None = None
    line: int | None = None


@dataclass
class TableInfo:
    name: ObjectName
    display: str
    columns: dict[str, ColumnInfo] = field(default_factory=dict)
    constraints: list[str] = field(default_factory=list)
    source_file: str | None = None
    start_line: int | None = None
    end_line: int | None = None
    definition: str = ""
    alterations: list[str] = field(default_factory=list)   # ALTER TABLE / CREATE INDEX statements folded in

    @property
    def id(self) -> str:
        return node_id("table", self.name)

    def column(self, name: str) -> ColumnInfo | None:
        return self.columns.get(unquote(name))

    def insertable_columns(self) -> list[ColumnInfo]:
        return [c for c in self.columns.values() if c.insertable]


@dataclass
class ParamInfo:
    name: str                   # '@status' (lower)
    data_type: str
    direction: str = "in"       # in | out
    default: str | None = None
    readonly: bool = False


@dataclass
class ProgramInfo:
    kind: str                   # view | proc | func | trigger
    name: ObjectName
    verb: str
    source_file: str
    start_line: int
    end_line: int
    definition: str
    batch: SqlBatch
    params: list[ParamInfo] = field(default_factory=list)
    schemabound: bool = False
    func_type: str | None = None            # scalar | inline_tvf | multi_tvf
    return_type: str | None = None          # scalar return type
    return_var: str | None = None           # '@result' (multi_tvf)
    return_columns: list[tuple[str, str | None]] = field(default_factory=list)  # multi_tvf (name, type)
    view_columns: list[str] = field(default_factory=list)  # CREATE VIEW v (a, b)
    parent_table: ObjectName | None = None  # trigger
    timing: str | None = None               # trigger: AFTER | INSTEAD_OF | BEFORE (§3.5)
    events: list[str] = field(default_factory=list)   # trigger: ⊆ [INSERT, UPDATE, DELETE], canonical order
    body_token: int | None = None           # index of the first body token in lex(batch.text)

    @property
    def id(self) -> str:
        return node_id(self.kind, self.name)


@dataclass
class SynonymInfo:
    name: ObjectName
    target: ObjectName                      # as written (database kept)
    external: bool
    source_file: str
    line: int
    resolved_id: str | None = None          # node id of the local target, when it exists

    @property
    def id(self) -> str:
        return node_id("synonym", self.name)


@dataclass(frozen=True)
class Resolution:
    """What an object reference points at, after following synonyms."""

    kind: str                   # table | view | func | proc | trigger | external | unknown
    name: ObjectName
    via_synonym: str | None = None   # synonym node id
    info: object | None = None

    @property
    def id(self) -> str | None:
        return node_id(self.kind, self.name) if self.kind in ("table", "view", "func", "proc", "trigger") else None


@dataclass
class Catalog:
    database: str | None = None
    tables: dict[str, TableInfo] = field(default_factory=dict)          # canonical -> table
    constraints: dict[str, ConstraintInfo] = field(default_factory=dict)  # id -> constraint
    synonyms: dict[str, SynonymInfo] = field(default_factory=dict)      # canonical -> synonym
    programs: dict[str, ProgramInfo] = field(default_factory=dict)      # canonical -> program
    warnings: list[str] = field(default_factory=list)

    # --- lookups ----------------------------------------------------------------------------------------
    def table(self, name: ObjectName | str) -> TableInfo | None:
        key = name.canonical if isinstance(name, ObjectName) else name
        return self.tables.get(key)

    def program(self, name: ObjectName | str) -> ProgramInfo | None:
        key = name.canonical if isinstance(name, ObjectName) else name
        return self.programs.get(key)

    def is_external(self, name: ObjectName) -> bool:
        return name.is_external(self.database)

    def resolve(self, name: ObjectName, _depth: int = 0, _via: str | None = None) -> Resolution:
        if self.is_external(name):
            return Resolution("external", name, _via)
        key = name.canonical
        if key in self.tables:
            return Resolution("table", self.tables[key].name, _via, self.tables[key])
        if key in self.programs:
            p = self.programs[key]
            return Resolution(p.kind, p.name, _via, p)
        if key in self.synonyms and _depth < 5:
            syn = self.synonyms[key]
            return self.resolve(syn.target, _depth + 1, _via or syn.id)
        return Resolution("unknown", name, _via)

    def node_ids(self) -> set[str]:
        """Every entity/program/constraint/synonym node id known to the catalog (no ocols)."""
        ids = {t.id for t in self.tables.values()}
        ids |= {node_id("column", t.name, c) for t in self.tables.values() for c in t.columns}
        ids |= set(self.constraints) | {p.id for p in self.programs.values()} | {s.id for s in self.synonyms.values()}
        return ids

    # --- effective DDL ----------------------------------------------------------------------------------
    def effective_ddl(self, name: ObjectName | str) -> str:
        t = self.table(name)
        if t is None:
            raise KeyError(name)
        lines = []
        for c in t.columns.values():
            if c.is_computed:
                lines.append(f"{c.display} AS {c.computed_expr}" + (" PERSISTED" if c.persisted else ""))
            else:
                ident = " IDENTITY" if c.is_identity else ""
                lines.append(f"{c.display} {c.data_type.upper()}{ident} {'NULL' if c.nullable else 'NOT NULL'}")
        indexes = []
        for cid in t.constraints:
            k = self.constraints[cid]
            head = "" if k.auto else f"CONSTRAINT {k.name} "
            cols = ", ".join(t.columns[c].display if c in t.columns else c for c in k.columns)
            if k.kind == "PRIMARY_KEY":
                lines.append(f"{head}PRIMARY KEY ({cols})")
            elif k.kind == "UNIQUE":
                lines.append(f"{head}UNIQUE ({cols})")
            elif k.kind == "FOREIGN_KEY":
                lines.append(f"{head}FOREIGN KEY ({cols}) REFERENCES {k.ref_table} ({', '.join(k.ref_columns)})")
            elif k.kind == "CHECK":
                lines.append(f"{head}CHECK ({k.expression})")
            elif k.kind == "DEFAULT":
                lines.append(f"{head}DEFAULT {k.expression} FOR {cols}")
            elif k.kind == "INDEX":
                inc = f" INCLUDE ({', '.join(t.columns[c].display if c in t.columns else c for c in k.include)})"                     if k.include else ""
                flt = f" WHERE {k.filter}" if k.filter else ""
                indexes.append(f"CREATE {k.index_type} {k.name} ON {t.name.canonical} ({cols}){inc}{flt};")
        body = ",\n".join(f"    {ln}" for ln in lines)
        return "\n".join([f"CREATE TABLE {t.name.canonical} (\n{body}\n);", *indexes])

    # --- serialization ----------------------------------------------------------------------------------
    def to_dict(self) -> dict:
        """Order-independent, JSON-friendly view (used by the golden test)."""
        def col(c: ColumnInfo) -> dict:
            d = {"name": c.name, "type": c.data_type, "nullable": c.nullable}
            if c.is_identity:
                d["identity"] = True
            if c.is_computed:
                d.update(computed=True, persisted=c.persisted)
            return d

        def con(k: ConstraintInfo) -> dict:
            d = {"kind": k.kind, "table": k.table, "columns": k.columns}
            for key in ("include", "ref_table", "ref_columns", "expression"):
                if getattr(k, key):
                    d[key] = getattr(k, key)
            return d

        def prog(p: ProgramInfo) -> dict:
            d: dict = {"kind": p.kind, "params": [asdict(x) for x in p.params]}
            for key in ("func_type", "return_type", "return_var", "view_columns", "timing", "events"):
                if getattr(p, key):
                    d[key] = getattr(p, key)
            if p.return_columns:
                d["return_columns"] = [list(x) for x in p.return_columns]
            if p.schemabound:
                d["schemabound"] = True
            if p.parent_table:
                d["parent_table"] = p.parent_table.canonical
            return d

        return {
            "database": self.database,
            "tables": {k: [col(c) for c in t.columns.values()] for k, t in sorted(self.tables.items())},
            "constraints": {k: con(c) for k, c in sorted(self.constraints.items())},
            "synonyms": {
                k: {"target": s.target.full, "external": s.external, "resolved_id": s.resolved_id}
                for k, s in sorted(self.synonyms.items())
            },
            "programs": {p.id: prog(p) for _, p in sorted(self.programs.items())},
        }


# ============================================================================================================
# builder
# ============================================================================================================


class _Builder:
    def __init__(self) -> None:
        self.cat = Catalog()
        self.db = DatabaseContext()
        self.deferred: list[tuple[SqlBatch, exp.Expression | None, str]] = []   # (batch, stmt, text) ALTER/INDEX

    # --- constraints ------------------------------------------------------------------------------------
    def _add_constraint(self, t: TableInfo, kind: str, name: str | None, columns: list[str], *, batch: SqlBatch,
                        line: int | None, **kw) -> ConstraintInfo:
        cols = [unquote(c) for c in columns]
        if name:
            cid = (node_id("constraint", t.name, unquote(name)) if kind == "INDEX"
                   else node_id("constraint", ObjectName(unquote(name), t.name.schema)))
            display, auto = name, False
        else:
            suffix = {"PRIMARY_KEY": "pk", "UNIQUE": "uq", "FOREIGN_KEY": "fk", "CHECK": "ck", "DEFAULT": "df"}[kind]
            base = f"$auto_{suffix}" + ("" if kind == "PRIMARY_KEY" else "_" + "_".join(cols))
            cid = node_id("constraint", t.name, base)
            n = 2
            while cid in self.cat.constraints:
                cid = node_id("constraint", t.name, f"{base}_{n}")
                n += 1
            display, auto = cid.split(".", 2)[-1], True
        if cid in self.cat.constraints:
            self.cat.warnings.append(f"{batch.file}:{line}: duplicate constraint {cid}; last definition wins")
            t.constraints.remove(cid)
        info = ConstraintInfo(id=cid, name=display, kind=kind, table=t.name.canonical, columns=cols, auto=auto,
                              source_file=batch.file, line=line, **kw)
        self.cat.constraints[cid] = info
        t.constraints.append(cid)
        if kind == "PRIMARY_KEY":
            for c in cols:
                if c in t.columns:
                    t.columns[c].is_pk = True
                    t.columns[c].nullable = False
        return info

    def _column_constraints(self, t: TableInfo, col: ColumnInfo, cdef: exp.ColumnDef, batch: SqlBatch) -> None:
        for cc in cdef.args.get("constraints") or []:
            kind, name = cc.args.get("kind"), cc.this.name if cc.this else None
            line = batch.file_line(_line_of(cc) or 1) if _line_of(cc) else col.line
            if isinstance(kind, exp.NotNullColumnConstraint):
                col.nullable = bool(kind.args.get("allow_null"))
            elif isinstance(kind, exp.GeneratedAsIdentityColumnConstraint):
                col.is_identity = True
            elif isinstance(kind, exp.ComputedColumnConstraint):
                col.is_computed, col.persisted = True, bool(kind.args.get("persisted"))
                col.computed_expr = _sql(kind.this)
                if kind.args.get("not_null"):
                    col.nullable = False
            elif isinstance(kind, exp.PrimaryKeyColumnConstraint):
                self._add_constraint(t, "PRIMARY_KEY", name, [col.name], batch=batch, line=line)
            elif isinstance(kind, exp.UniqueColumnConstraint):
                self._add_constraint(t, "UNIQUE", name, [col.name], batch=batch, line=line)
            elif isinstance(kind, exp.Reference):
                self._fk(t, name, [col.name], kind, batch, line)
            elif isinstance(kind, exp.CheckColumnConstraint):
                self._add_constraint(t, "CHECK", name, [col.name], batch=batch, line=line,
                                     expression=_sql(kind.this))
            elif isinstance(kind, exp.DefaultColumnConstraint):
                self._add_constraint(t, "DEFAULT", name, [col.name], batch=batch, line=line,
                                     expression=_sql(kind.this))

    def _fk(self, t: TableInfo, name: str | None, cols: list[str], ref: exp.Reference, batch: SqlBatch,
            line: int | None) -> None:
        schema = ref.this
        rt = schema.this if isinstance(schema, exp.Schema) else schema
        rcols = [i.name for i in schema.expressions] if isinstance(schema, exp.Schema) else []
        rname = from_table(rt) if isinstance(rt, exp.Table) else None
        self._add_constraint(t, "FOREIGN_KEY", name, cols, batch=batch, line=line,
                             ref_table=rname.canonical if rname else None, ref_columns=[unquote(c) for c in rcols])

    @staticmethod
    def _ordered_cols(items: Iterable[exp.Expression]) -> list[str]:
        out = []
        for it in items:
            node = it.this if isinstance(it, exp.Ordered) else it
            out.append(node.name)
        return out

    def _check_columns(self, t: TableInfo, expr: exp.Expression) -> list[str]:
        return sorted({c.name.lower() for c in expr.find_all(exp.Column) if c.name.lower() in t.columns})

    def _table_constraint(self, t: TableInfo, node: exp.Expression, batch: SqlBatch) -> None:
        name = None
        parts = [node]
        if isinstance(node, exp.Constraint):
            name, parts = node.this.name, list(node.expressions)
        line = batch.file_line(_line_of(node)) if _line_of(node) else None
        clustered = next((p for p in parts if isinstance(p, exp.ClusteredColumnConstraint)), None)
        for p in parts:
            if isinstance(p, exp.PrimaryKey):
                self._add_constraint(t, "PRIMARY_KEY", name, self._ordered_cols(p.expressions), batch=batch, line=line)
            elif isinstance(p, exp.PrimaryKeyColumnConstraint):
                cols = self._ordered_cols(clustered.this) if clustered is not None else []
                self._add_constraint(t, "PRIMARY_KEY", name, cols, batch=batch, line=line)
            elif isinstance(p, exp.UniqueColumnConstraint):
                sch = p.this
                cols = [i.name for i in sch.expressions] if isinstance(sch, exp.Schema) else (
                    self._ordered_cols(clustered.this) if clustered is not None else [])
                self._add_constraint(t, "UNIQUE", name, cols, batch=batch, line=line)
            elif isinstance(p, exp.ForeignKey):
                self._fk(t, name, [i.name for i in p.expressions], p.args["reference"], batch, line)
            elif isinstance(p, exp.CheckColumnConstraint):
                self._add_constraint(t, "CHECK", name, self._check_columns(t, p.this), batch=batch, line=line,
                                     expression=_sql(p.this))

    # --- tables -----------------------------------------------------------------------------------------
    def _column(self, t: TableInfo, cdef: exp.ColumnDef, batch: SqlBatch) -> None:
        name = cdef.name
        ln = cdef.this.meta.get("line")
        col = ColumnInfo(name=name.lower(), display=name, ordinal=len(t.columns) + 1,
                         data_type=type_of(cdef.args.get("kind")), line=batch.file_line(ln) if ln else None)
        if col.name in t.columns:
            self.cat.warnings.append(f"{batch.file}:{col.line}: duplicate column {t.name.canonical}.{col.name}")
        t.columns[col.name] = col
        self._column_constraints(t, col, cdef, batch)

    def create_table(self, stmt: exp.Create, batch: SqlBatch) -> None:
        schema = stmt.this
        tbl = schema.this
        if tbl.this.args.get("temporary") or tbl.this.args.get("global_") or isinstance(tbl.this, exp.Parameter):
            return  # #temp / ##temp at top level: not catalog
        name = from_table(tbl)
        if self.cat.is_external(name):
            self.cat.warnings.append(f"{batch.file}:{batch.start_line}: CREATE TABLE in another database: {name}")
            return
        key = name.canonical
        if key in self.cat.tables:
            self.cat.warnings.append(f"{batch.file}:{batch.start_line}: table {key} redefined; last definition wins")
            for cid in self.cat.tables[key].constraints:
                self.cat.constraints.pop(cid, None)
        t = TableInfo(name=ObjectName(name.name, name.schema), display=tbl.sql(dialect="tsql"),
                      source_file=batch.file, start_line=batch.start_line, end_line=batch.end_line,
                      definition=batch.text)
        self.cat.tables[key] = t
        for item in schema.expressions:
            if isinstance(item, exp.ColumnDef):
                self._column(t, item, batch)
        for item in schema.expressions:
            if not isinstance(item, exp.ColumnDef):
                self._table_constraint(t, item, batch)

    def _target_table(self, tbl: exp.Table, batch: SqlBatch) -> TableInfo | None:
        name = from_table(tbl)
        t = self.cat.table(name)
        if t is None:
            self.cat.warnings.append(f"{batch.file}:{batch.start_line}: ALTER/INDEX on unknown table {name}")
        return t

    def apply_alter(self, stmt: exp.Alter, batch: SqlBatch) -> None:
        t = self._target_table(stmt.this, batch)
        if t is None:
            return
        t.alterations.append(batch.text)
        for action in stmt.args.get("actions") or []:
            if isinstance(action, exp.ColumnDef):
                self._column(t, action, batch)
            elif isinstance(action, exp.AddConstraint):
                for c in action.expressions:
                    self._table_constraint(t, c, batch)
            else:
                self.cat.warnings.append(
                    f"{batch.file}:{batch.start_line}: unsupported Batch 1 ALTER TABLE action {type(action).__name__}")

    _DEFAULT_FOR = re.compile(
        r"ALTER\s+TABLE\s+(?P<table>[^\s]+)\s+ADD\s+(?:CONSTRAINT\s+(?P<name>[^\s]+)\s+)?DEFAULT\s+"
        r"(?P<expr>.+?)\s+FOR\s+(?P<col>[^\s,;]+)", re.IGNORECASE | re.DOTALL)

    def apply_alter_text(self, text: str, batch: SqlBatch) -> None:
        """Fallback for ALTER TABLE forms sqlglot returns as Command (``ADD CONSTRAINT … DEFAULT … FOR col``)."""
        m = self._DEFAULT_FOR.search(text)
        if not m:
            self.cat.warnings.append(f"{batch.file}:{batch.start_line}: unparsed ALTER: {' '.join(text.split())[:80]}")
            return
        t = self.cat.table(parse_object_name(m["table"]))
        if t is None:
            self.cat.warnings.append(f"{batch.file}:{batch.start_line}: ALTER on unknown table {m['table']}")
            return
        t.alterations.append(batch.text)
        self._add_constraint(t, "DEFAULT", m["name"], [m["col"]], batch=batch, line=batch.start_line,
                             expression=m["expr"].strip())

    def create_index(self, stmt: exp.Create, batch: SqlBatch) -> None:
        idx = stmt.this
        t = self._target_table(idx.args["table"], batch)
        if t is None:
            return
        params = idx.args.get("params")
        cols = self._ordered_cols(params.args.get("columns") or []) if params else []
        include = [i.name for i in (params.args.get("include") or [])] if params else []
        where = params.args.get("where") if params else None
        kind = str(stmt.args.get("kind") or "INDEX")
        if stmt.args.get("unique") and "UNIQUE" not in kind:
            kind = "UNIQUE " + kind
        t.alterations.append(batch.text)
        self._add_constraint(t, "INDEX", idx.name, cols, batch=batch, line=batch.start_line,
                             include=[unquote(c) for c in include], index_type=kind,
                             filter=_sql(where.this) if where is not None else None)

    # --- synonyms & programs ----------------------------------------------------------------------------
    def synonym(self, toks: list[Tok], batch: SqlBatch, name: ObjectName) -> None:
        i = next((k for k, t in enumerate(toks) if t.kw("FOR")), None)
        target, _ = read_name(toks, i + 1) if i is not None else (None, 0)
        if not isinstance(target, ObjectName):
            self.cat.warnings.append(f"{batch.file}:{batch.start_line}: unreadable synonym target")
            return
        key = ObjectName(name.name, name.schema).canonical
        self.cat.synonyms[key] = SynonymInfo(
            name=ObjectName(name.name, name.schema), target=target, external=False,
            source_file=batch.file, line=batch.start_line,
        )

    def program(self, toks: list[Tok], batch: SqlBatch, header) -> None:
        name = header.name
        if self.cat.is_external(name):
            self.cat.warnings.append(f"{batch.file}:{batch.start_line}: {header.kind} in another database: {name}")
            return
        name = ObjectName(name.name, name.schema)
        p = ProgramInfo(kind=header.kind, name=name, verb=header.verb, source_file=batch.file,
                        start_line=batch.start_line, end_line=batch.end_line, definition=batch.text, batch=batch)
        p.body_token = find_body_start(toks, header.kind)
        _parse_program_header(p, toks, batch.text)
        if p.timing == "BEFORE":
            self.cat.warnings.append(f"{batch.file}:{batch.start_line}: non_tsql_trigger_timing: {p.id} uses BEFORE, "
                                     "which T-SQL does not have; treated like INSTEAD OF")
        if p.body_token is None:
            self.cat.warnings.append(f"{batch.file}:{batch.start_line}: no body found for {p.id}")
        if name.canonical in self.cat.programs:
            self.cat.warnings.append(f"{batch.file}:{batch.start_line}: {p.id} redefined; last definition wins")
        self.cat.programs[name.canonical] = p

    # --- driver -----------------------------------------------------------------------------------------
    def batch(self, b: SqlBatch) -> None:
        toks, err = try_lex(b.text)
        if err:
            self.cat.warnings.append(f"{b.file}:{b.start_line}: {err}")
            return
        header = sniff_header(toks)
        if header and header.kind in PROGRAM_KINDS and header.name:  # ALTER PROC in Batch 1: last wins
            self.program(toks, b, header)
            return
        if header and header.kind == "synonym" and header.name:
            self.synonym(toks, b, header.name)
            return
        for stmt in sqlglot.parse(b.text, read="tsql", error_level=ErrorLevel.IGNORE):
            if stmt is None:
                continue
            if isinstance(stmt, exp.Create) and str(stmt.args.get("kind")).upper() == "TABLE":
                self.create_table(stmt, b)
            elif isinstance(stmt, exp.Alter) and str(stmt.args.get("kind")).upper() == "TABLE":
                self.deferred.append((b, stmt, ""))
            elif isinstance(stmt, exp.Create) and isinstance(stmt.this, exp.Index):
                self.deferred.append((b, stmt, ""))
            elif isinstance(stmt, exp.Command) and stmt.this.upper() == "ALTER" and \
                    str(stmt.expression).upper().lstrip().startswith("TABLE"):
                self.deferred.append((b, None, f"ALTER {stmt.expression}"))

    def finish(self) -> Catalog:
        for b, stmt, text in self.deferred:
            if stmt is None:
                self.apply_alter_text(text, b)
            elif isinstance(stmt, exp.Alter):
                self.apply_alter(stmt, b)
            else:
                self.create_index(stmt, b)
        for s in self.cat.synonyms.values():
            s.external = self.cat.is_external(s.target)
            r = self.cat.resolve(s.target) if not s.external else None
            s.resolved_id = r.id if r is not None else None
        return self.cat


def build_catalog(sources: Iterable[SqlSourceFile]) -> Catalog:
    sources = list(sources)
    split = [(src, split_go_batches(src)) for src in sources]
    b = _Builder()
    for src, res in split:
        b.cat.warnings.extend(res.warnings)
    directives = [(d, b_) for _, res in split for b_ in res.batches
                  for d in database_directives(try_lex(b_.text)[0])]
    dbs = {db for (_, db, _), _ in directives}
    if len(dbs) == 1:
        b.db.use(dbs.pop())
        sequential = False
    else:
        sequential = bool(dbs)
        if sequential:
            b.cat.warnings.append(f"several databases named ({', '.join(sorted(dbs))}); applying USE in file order")
    for _, res in split:
        for batch in res.batches:
            if sequential:
                for verb, db, _ in database_directives(try_lex(batch.text)[0]):
                    b.db.use(db) if verb == "use" else b.db.created(db)
            b.cat.database = b.db.current
            b.batch(batch)
    return b.finish()


# ============================================================================================================
# program headers (token-level)
# ============================================================================================================


def _slice(text: str, toks: list[Tok], a: int, b: int) -> str:
    """Source text of toks[a:b] (b exclusive)."""
    if a >= b:
        return ""
    return re.sub(r"\s+", " ", text[toks[a].start : toks[b - 1].end + 1]).strip()


def _split_commas(toks: list[Tok], a: int, b: int) -> list[tuple[int, int]]:
    out, depth, start = [], 0, a
    for i in range(a, b):
        if toks[i].type == "L_PAREN":
            depth += 1
        elif toks[i].type == "R_PAREN":
            depth -= 1
        elif toks[i].type == "COMMA" and depth == 0:
            out.append((start, i))
            start = i + 1
    if start < b:
        out.append((start, b))
    return out


def _parse_params(p: ProgramInfo, toks: list[Tok], text: str, a: int, b: int) -> None:
    for s, e in _split_commas(toks, a, b):
        if toks[s].type != "VARIABLE":
            continue
        name = toks[s].text.lower()
        j = s + 1
        if j < e and toks[j].kw("AS"):
            j += 1
        k, default, direction, readonly = j, None, "in", False
        while k < e and toks[k].type != "EQ" and not toks[k].kw("OUT", "OUTPUT", "READONLY", "VARYING"):
            k += 1
        dtype = norm_type(_slice(text, toks, j, k))
        m = k
        while m < e:
            t = toks[m]
            if t.type == "EQ":
                n = m + 1
                while n < e and not toks[n].kw("OUT", "OUTPUT", "READONLY"):
                    n += 1
                default, m = _slice(text, toks, m + 1, n), n
                continue
            if t.kw("OUT", "OUTPUT"):
                direction = "out"
            elif t.kw("READONLY"):
                readonly = True
            m += 1
        p.params.append(ParamInfo(name=name, data_type=dtype, direction=direction, default=default, readonly=readonly))


def _parse_program_header(p: ProgramInfo, toks: list[Tok], text: str) -> None:
    # locate the name end
    i = next(k for k, t in enumerate(toks) if t.kw("PROCEDURE", "PROC", "FUNCTION", "VIEW", "TRIGGER"))
    _, j = read_name(toks, i + 1)
    body_as = (p.body_token - 1) if p.body_token else len(toks)
    head_end = body_as
    if p.kind in ("proc",):
        end = head_end
        # WITH <options> / FOR REPLICATION before AS
        depth = 0
        for k in range(j, head_end):
            if toks[k].type == "L_PAREN":
                depth += 1
            elif toks[k].type == "R_PAREN":
                depth -= 1
            elif depth == 0 and toks[k].kw("WITH", "FOR"):
                end = k
                break
        a, b = j, end
        if a < b and toks[a].type == "L_PAREN":
            a, b = a + 1, skip_parens(toks, a) - 1
        _parse_params(p, toks, text, a, b)
    elif p.kind == "func":
        if j < len(toks) and toks[j].type == "L_PAREN":
            close = skip_parens(toks, j)
            _parse_params(p, toks, text, j + 1, close - 1)
            j = close
        r = next((k for k in range(j, head_end) if toks[k].kw("RETURNS")), None)
        if r is not None:
            k = r + 1
            if toks[k].kw("TABLE"):
                p.func_type = "inline_tvf"
            elif toks[k].type == "VARIABLE" and k + 1 < len(toks) and toks[k + 1].kw("TABLE"):
                p.func_type, p.return_var = "multi_tvf", toks[k].text.lower()
                lp = k + 2
                close = skip_parens(toks, lp)
                for s, e in _split_commas(toks, lp + 1, close - 1):
                    if toks[s].type in ("VAR", "IDENTIFIER") and not toks[s].kw(
                            "PRIMARY", "UNIQUE", "CONSTRAINT", "CHECK", "INDEX"):
                        n = s + 1
                        while n < e and not toks[n].kw("PRIMARY", "PRIMARY KEY", "NOT", "NULL", "UNIQUE",
                                                        "DEFAULT", "CHECK", "IDENTITY", "COLLATE"):
                            n += 1
                        dtype = norm_type(_slice(text, toks, s + 1, n)) or None
                        p.return_columns.append((toks[s].text.lower(), dtype))
            else:
                p.func_type = "scalar"
                n = k
                while n < head_end and not toks[n].kw("WITH", "AS"):
                    n += 1
                p.return_type = norm_type(_slice(text, toks, k, n))
    elif p.kind == "view":
        if j < len(toks) and toks[j].type == "L_PAREN":
            close = skip_parens(toks, j)
            p.view_columns = [toks[s].text.lower() for s, _ in _split_commas(toks, j + 1, close - 1)]
    elif p.kind == "trigger":
        on = next((k for k in range(j, head_end) if toks[k].kw("ON")), None)
        if on is not None:
            tbl, k = read_name(toks, on + 1)
            if isinstance(tbl, ObjectName):
                p.parent_table = ObjectName(tbl.name, tbl.schema)
            p.timing, p.events = _trigger_timing_events(toks, k, head_end)
    # WITH SCHEMABINDING anywhere in the header (views / functions)
    p.schemabound = any(toks[k].kw("SCHEMABINDING") for k in range(j, head_end))


TRIGGER_EVENTS = ("INSERT", "UPDATE", "DELETE")


def _trigger_timing_events(toks: list[Tok], start: int, end: int) -> tuple[str, list[str]]:
    """``[WITH …] {FOR | AFTER | INSTEAD OF | BEFORE} {INSERT, UPDATE, DELETE} [WITH APPEND] [NOT FOR REPLICATION]``.

    ``FOR`` and a missing timing word mean ``AFTER`` (the T-SQL default); ``BEFORE`` is not T-SQL and is kept as
    written (the catalog warns). Events are read only after the timing word, in canonical order."""
    timing, at = "AFTER", None
    for k in range(start, end):
        t = toks[k]
        if t.kw("FOR") and not (k > start and toks[k - 1].kw("NOT")):
            timing, at = "AFTER", k + 1
        elif t.kw("AFTER"):
            timing, at = "AFTER", k + 1
        elif t.kw("BEFORE"):
            timing, at = "BEFORE", k + 1
        elif t.kw("INSTEAD") and k + 1 < end and toks[k + 1].kw("OF"):
            timing, at = "INSTEAD_OF", k + 2
        if at is not None:
            break
    seen: set[str] = set()
    for k in range(at if at is not None else start, end):
        if toks[k].kw("NOT", "WITH"):
            break
        if toks[k].kw(*TRIGGER_EVENTS):
            seen.add(toks[k].text.upper())
    return timing, [e for e in TRIGGER_EVENTS if e in seen]


__all__ = [
    "Catalog", "ColumnInfo", "ConstraintInfo", "ParamInfo", "ProgramInfo", "Resolution", "SynonymInfo",
    "TRIGGER_EVENTS", "TableInfo", "build_catalog",
]
