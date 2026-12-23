"""Pass 2: per-statement lineage over the scoped symbol table (PLAN.md §3.1–3.2).

For every program body (and for inline SQL in tests / Batch 2) this produces, per statement:

- ``reads``         column / ocol ref → clauses, file lines, via-tags (synonym, local, cte, wildcard, …)
- ``object_reads``  table / view / function ids read
- ``writes``        catalog column ids (or a table id for DELETE / TRUNCATE) → ops, lines, positional,
                    ``derives`` (the refs whose values flow into the written column)
- ``local_writes``  ``__local__…`` column keys → derives (scope-only, never nodes)
- ``result_set``    the projection of a top-level SELECT (proc result set, view / iTVF output)
- ``refs``          every resolved reference with its alias binding (``o.Status → column:dbo.orders.status``)
- ``unresolved``    references that bind to nothing in the catalog (external synonyms, unknown objects)
- ``comparisons``   type contacts of column values (M5): predicates (``o.Status = 'Shipped'``, ``= @Status``,
                    ``c.CustomerId = o.CustomerId``), assignments (``SET o.Status = 'x'``, ``SELECT @v = t.c``,
                    ``INSERT … VALUES``) and TVF arguments (``CROSS APPLY dbo.fn(c.Code)``); the cascade checks
                    them against a Batch 2 type change (literal / parameter type conflicts)

Views and inline TVFs expose their projection as output columns (``ocol:``); multi-statement TVFs expose
their ``@Result`` columns. Output columns are computed on demand, memoized, in dependency order; a cycle
yields an opaque source and a warning.

EXEC call sites, INSERT … EXEC mapping, scalar variable lineage, scalar UDF call sites, dynamic SQL and
inherited / ``##global`` temps were added in M3.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import sqlglot
from sqlglot import exp
from sqlglot.errors import ErrorLevel

from spire.sql import local_relations as lr
from spire.sql.catalog import Catalog, ProgramInfo, Resolution, TableInfo, type_of
from spire.sql.dynamic_sql import (
    DynamicSql,
    assemble,
    is_placeholder,
    literal_mentions,
    parse_param_declarations,
    string_fragments,
)
from spire.sql.functions import ArgBinding, UdfCall, udf_callee
from spire.sql.identifiers import ObjectName, column_id, from_parts, local_relation_key, ocol_id
from spire.sql.lexer import try_lex
from spire.sql.procedures import CallSite, bind_call, exec_string_inner, split_insert_exec
from spire.sql.rewrite import OutputInto, extract_update_checks, normalize_statement
from spire.sql.segments import Segment, segment
from spire.sql.symbols import (
    ColumnBinding,
    CteDef,
    LocalColumn,
    LocalRelation,
    ProgramContext,
    ProjectedColumn,
    QueryScope,
    ResolvedRef,
    Source,
    VarSymbol,
)

_QUERY_TYPES = (exp.Select, exp.Union, exp.Except, exp.Intersect)
_INLINE_PROGRAM = ObjectName("__inline__")
_BARE_EXPRESSIONS = (exp.Column, exp.Alias, exp.Identifier, exp.Literal, exp.Anonymous, exp.Paren)
_COMPARISONS = (exp.EQ, exp.NEQ, exp.GT, exp.GTE, exp.LT, exp.LTE, exp.Like, exp.In)
_OPS = {exp.EQ: "=", exp.NEQ: "<>", exp.GT: ">", exp.GTE: ">=", exp.LT: "<", exp.LTE: "<=", exp.Like: "like",
        exp.In: "in"}


# ============================================================================================================
# results
# ============================================================================================================


@dataclass
class Usage:
    clauses: set[str] = field(default_factory=set)
    lines: set[int] = field(default_factory=set)
    via: set[str] = field(default_factory=set)

    def add(self, clause: str, line: int | None, via: frozenset[str] | set[str] = frozenset()) -> None:
        self.clauses.add(clause)
        if line is not None:
            self.lines.add(line)
        self.via |= set(via)


@dataclass
class WriteUse:
    ops: set[str] = field(default_factory=set)
    lines: set[int] = field(default_factory=set)
    positional: bool = False
    derives: set[str] = field(default_factory=set)
    via: set[str] = field(default_factory=set)


@dataclass(frozen=True)
class Operand:
    """One side of a comparison / assignment."""

    kind: str                           # column | expression | literal | variable | parameter
    text: str                           # as written (literal: its value, unquoted)
    refs: frozenset[str] = frozenset()  # value refs (column / ocol), also a variable's derives
    data_type: str | None = None        # column binding / variable / parameter declared type
    is_string: bool = False             # literal: string (vs number)
    direct: bool = False                # a bare column carrying a base / output column's value unchanged
    local_key: str | None = None        # set when the column belongs to a #temp / @table (its type may be declared)


@dataclass(frozen=True)
class Comparison:
    """A type contact between two values (§3.4.3): predicate, assignment or TVF argument.

    ``op``: = <> > >= < <= like in (predicates), set (UPDATE / MERGE SET), values (INSERT … VALUES),
    assign (``SELECT @v = …`` / ``SET @v = …``), arg (TVF argument → parameter). For assignments ``left`` is the
    target (column / variable / parameter) and ``right`` the value.
    """

    left: Operand
    right: Operand
    op: str
    clause: str
    line: int | None

    def sides(self) -> tuple[tuple[Operand, Operand], tuple[Operand, Operand]]:
        return (self.left, self.right), (self.right, self.left)


@dataclass
class StatementLineage:
    kind: str
    line: int | None = None
    end_line: int | None = None
    text: str = ""
    reads: dict[str, Usage] = field(default_factory=dict)
    object_reads: dict[str, Usage] = field(default_factory=dict)
    writes: dict[str, WriteUse] = field(default_factory=dict)
    local_writes: dict[str, set[str]] = field(default_factory=dict)
    result_set: list[ProjectedColumn] | None = None
    assigns_variables: bool = False
    refs: list[ResolvedRef] = field(default_factory=list)
    unresolved: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    in_try: bool = False
    in_catch: bool = False
    parsed: bool = True
    calls: list[CallSite] = field(default_factory=list)
    invokes: list[UdfCall] = field(default_factory=list)
    dynamic: list[DynamicSql] = field(default_factory=list)
    comparisons: list[Comparison] = field(default_factory=list)
    update_guard: frozenset[str] | None = None   # IF UPDATE(…) columns governing this statement (triggers)

    def write(self, target: str, op: str, line: int | None, derives: set[str] | frozenset[str] = frozenset(),
              *, positional: bool = False, via: frozenset[str] = frozenset()) -> None:
        w = self.writes.setdefault(target, WriteUse())
        w.ops.add(op)
        if line is not None:
            w.lines.add(line)
        w.positional |= positional
        w.derives |= set(derives)
        w.via |= set(via)


@dataclass
class ProgramLineage:
    program_id: str
    kind: str
    statements: list[StatementLineage] = field(default_factory=list)
    locals: dict[str, LocalRelation] = field(default_factory=dict)
    output_columns: list[ProjectedColumn] | None = None
    warnings: list[str] = field(default_factory=list)
    variables: dict[str, VarSymbol] = field(default_factory=dict)
    output_params: list[ProjectedColumn] = field(default_factory=list)   # ocol:<proc>.@<param>
    return_refs: set[str] = field(default_factory=set)                   # scalar UDF return value
    missing_locals: set[str] = field(default_factory=set)
    inherited: set[str] = field(default_factory=set)                     # #temps resolved through callers
    update_columns: list[str] | None = None   # triggers: every effect is under IF UPDATE(…) of these (§3.5)

    @property
    def calls(self) -> list[CallSite]:
        return [c for s in self.statements for c in s.calls]

    @property
    def invokes(self) -> list[UdfCall]:
        return [c for s in self.statements for c in s.invokes]

    @property
    def dynamic(self) -> list[DynamicSql]:
        return [d for s in self.statements for d in s.dynamic]

    @property
    def comparisons(self) -> list[Comparison]:
        return [c for s in self.statements for c in s.comparisons]

    def result_set_columns(self) -> list[tuple[str, list[ProjectedColumn]]]:
        """``[('rs1', cols), …]`` — static result sets of a proc, in order."""
        if self.kind != "proc":
            return []
        return [(f"rs{i}", rs) for i, rs in enumerate(self.result_sets(), 1)]

    @property
    def rs_wildcard(self) -> bool:
        return any(c.wildcard for _, rs in self.result_set_columns() for c in rs)

    @property
    def refs(self) -> list[ResolvedRef]:
        return [r for s in self.statements for r in s.refs]

    @property
    def unresolved(self) -> list[str]:
        out: list[str] = []
        for s in self.statements:
            out += [u for u in s.unresolved if u not in out]
        return out

    def reads(self) -> dict[str, Usage]:
        merged: dict[str, Usage] = {}
        for s in self.statements:
            for ref, u in s.reads.items():
                m = merged.setdefault(ref, Usage())
                m.clauses |= u.clauses
                m.lines |= u.lines
                m.via |= u.via
        return merged

    def object_reads(self) -> dict[str, Usage]:
        merged: dict[str, Usage] = {}
        for s in self.statements:
            for ref, u in s.object_reads.items():
                m = merged.setdefault(ref, Usage())
                m.clauses |= u.clauses
                m.lines |= u.lines
                m.via |= u.via
        return merged

    def writes(self) -> dict[str, WriteUse]:
        merged: dict[str, WriteUse] = {}
        for s in self.statements:
            for ref, w in s.writes.items():
                m = merged.setdefault(ref, WriteUse())
                m.ops |= w.ops
                m.lines |= w.lines
                m.positional |= w.positional
                m.derives |= w.derives
                m.via |= w.via
        return merged

    def result_sets(self) -> list[list[ProjectedColumn]]:
        return [s.result_set for s in self.statements
                if s.kind in ("SELECT", "WITH") and s.result_set is not None and not s.assigns_variables]


# ============================================================================================================
# statement resolver
# ============================================================================================================


def _first_line(node: exp.Expression) -> int | None:
    for n in node.walk():
        line = n.meta.get("line") if isinstance(n, exp.Expression) else None
        if line:
            return line
    return None


def _return_as_select(text: str) -> str | None:
    """``RETURN (SELECT …)`` → the inner query; ``RETURN <expr>`` → ``SELECT <expr>``; bare ``RETURN`` → None.

    Offsets are kept (``RETURN`` and ``SELECT`` are both 6 characters; removed parens become spaces).
    """
    toks, err = try_lex(text)
    if err or len(toks) < 2:
        return None
    if toks[1].type == "L_PAREN" and toks[-1].type == "R_PAREN" and len(toks) > 3 and toks[2].kw("SELECT", "WITH"):
        depth = 0
        for i, t in enumerate(toks[1:], 1):
            depth += t.type == "L_PAREN"
            depth -= t.type == "R_PAREN"
            if depth == 0 and i != len(toks) - 1:
                break   # the first paren closes early: RETURN (a) + (b)
        else:
            a, b, z = toks[0].start, toks[1].end + 1, toks[-1].start
            return " " * (b - a) + text[b:z] + " " + text[z + 1:]
    return "SELECT" + text[toks[0].end + 1:]


def _has_agg(node: exp.Expression) -> bool:
    return any(isinstance(n, exp.AggFunc) for n in node.walk())


def _table_name(t: exp.Table) -> tuple[str, ObjectName | str | None]:
    """('local', '#t' | '@t') | ('object', ObjectName) | ('call', ObjectName) | ('cte', 'name')."""
    this = t.this
    if isinstance(this, exp.Parameter):
        return "local", "@" + this.name.lower()
    if isinstance(this, exp.Anonymous):
        parts = [p.name for p in t.parts[:-1]] + [this.name]
        return "call", from_parts(parts)
    if isinstance(this, exp.Identifier) and (this.args.get("temporary") or this.args.get("global_")):
        return "local", ("##" if this.args.get("global_") else "#") + this.name.lower()
    parts = [p.name for p in t.parts]
    if len(parts) == 1:
        return "cte", parts[0].lower()   # may also be a single-part object name; caller decides
    return "object", from_parts(parts)


class _Resolver:
    def __init__(self, an: Analyzer, ctx: ProgramContext, lin: StatementLineage,
                 map_line: Callable[[int | None], int | None]) -> None:
        self.an, self.cat, self.ctx, self.lin, self.map_line = an, an.cat, ctx, lin, map_line
        self.where_clause = "where"   # "condition" for IF / WHILE conditions
        self.seg_text = ""            # normalized text of the statement being resolved
        self.last_binding: ColumnBinding | None = None   # binding of the most recently bound column

    # --- bookkeeping ------------------------------------------------------------------------------------
    def warn(self, msg: str) -> None:
        if msg not in self.lin.warnings:
            self.lin.warnings.append(msg)

    def unresolved(self, label: str) -> None:
        if label not in self.lin.unresolved:
            self.lin.unresolved.append(label)

    def line(self, node: exp.Expression | None) -> int | None:
        return self.map_line(_first_line(node)) if node is not None else None

    def object_read(self, src: Source, clause: str, line: int | None) -> None:
        if src.object_id:
            self.lin.object_reads.setdefault(src.object_id, Usage()).add(clause, line, src.via)

    def record(self, node: exp.Column, alias: str | None, refs: frozenset[str], via: frozenset[str],
               clause: str, *, read: bool = True) -> None:
        line = self.line(node)
        self.lin.refs.append(ResolvedRef(line, node.sql(dialect="tsql", comments=False), alias,
                                         node.name.lower(), refs, via, clause))
        if read:
            for r in refs:
                self.lin.reads.setdefault(r, Usage()).add(clause, line, via)

    # --- type contacts (M5) ----------------------------------------------------------------------------
    def operand(self, node: exp.Expression, refs: set[str] | frozenset[str],
                binding: ColumnBinding | None = None) -> Operand:
        n = node
        while isinstance(n, exp.Paren):
            n = n.this
        if isinstance(n, exp.Neg) and isinstance(n.this, exp.Literal) and not n.this.is_string:
            return Operand("literal", "-" + n.this.this)
        if isinstance(n, exp.National):
            return Operand("literal", n.this, is_string=True)
        if isinstance(n, exp.Literal):
            return Operand("literal", n.this, is_string=bool(n.is_string))
        text = n.sql(dialect="tsql", comments=False)
        if isinstance(n, exp.Parameter) and not isinstance(n.this, exp.Parameter):
            v = self.ctx.variables.get("@" + n.name.lower())
            return Operand("variable", "@" + n.name.lower(), frozenset(refs), v.data_type if v else None)
        if isinstance(n, exp.Column) and binding is not None:
            return Operand("column", text, frozenset(refs), binding.data_type, direct=binding.transform == "direct",
                           local_key=binding.local_key)
        return Operand("expression", text, frozenset(refs))

    def value_operand(self, node: exp.Expression | None, scope: QueryScope, clause: str,
                      select_aliases: dict[str, ProjectedColumn] | None = None) -> tuple[Operand | None, set[str]]:
        """Resolve ``node`` (side effects as ``expr``) and describe it as an operand."""
        if not isinstance(node, exp.Expression):
            return None, set()
        self.last_binding = None
        refs = self.expr(node, scope, clause, select_aliases)
        inner = node
        while isinstance(inner, exp.Paren):
            inner = inner.this
        binding = self.last_binding if isinstance(inner, exp.Column) else None
        return self.operand(node, refs, binding), refs

    def compare(self, left: Operand | None, right: Operand | None, op: str, clause: str, line: int | None) -> None:
        if left is None or right is None or not (left.refs or right.refs):
            return
        self.lin.comparisons.append(Comparison(left, right, op, clause, line))

    def column_target(self, cid: str, text: str) -> Operand:
        return Operand("column", text, frozenset({cid}), self.an.ref_type(cid), direct=True)

    # --- sources ----------------------------------------------------------------------------------------
    def _catalog_source(self, res: Resolution, alias: str, explicit: bool, label: str) -> Source:
        via = frozenset({"synonym"}) if res.via_synonym else frozenset()
        if res.kind == "table":
            t: TableInfo = res.info  # type: ignore[assignment]
            cols = {c.name: ColumnBinding(frozenset({column_id(t.name, c.name)}), "direct", c.data_type)
                    for c in t.columns.values()}
            return Source("table", alias, cols, t.id, t.name, explicit, via, res.via_synonym, label=label)
        if res.kind in ("view", "func"):
            p: ProgramInfo = res.info  # type: ignore[assignment]
            if res.kind == "func" and p.func_type == "scalar":
                self.warn(f"scalar function {p.name.canonical} used as a table source")
            ocols = self.an.output_columns(p)
            if ocols is None:
                self.warn(f"output columns of {p.id} unavailable (cycle or unparsed body)")
                cols = None
            else:
                cols = {c.name: ColumnBinding(frozenset({ocol_id(p.name, c.name)}), "direct", c.data_type)
                        for c in ocols}
            kind = "view" if res.kind == "view" else "tvf"
            return Source(kind, alias, cols, p.id, p.name, explicit, via | {kind}, res.via_synonym, label=label)
        if res.kind == "external":
            self.unresolved(res.name.full)
            return Source("external", alias, None, None, res.name, explicit, via, res.via_synonym, label=res.name.full)
        if self.ctx.dynamic and is_placeholder(res.name.name):   # FROM <placeholder> in dynamic SQL
            self.lin.object_reads.setdefault("dynamic:unresolved", Usage()).add("from", None, {"dynamic"})
            return Source("unknown", alias, None, None, res.name, explicit, frozenset({"dynamic"}), label=label)
        self.unresolved(res.name.full if res.name.database else res.name.canonical)
        self.warn(f"unknown object {label}")
        return Source("unknown", alias, None, None, res.name, explicit, via, label=label)

    def _local_source(self, name: str, alias: str, explicit: bool) -> Source:
        if name.startswith("##"):
            g = self.an.globals.get(name)
            if g is None:
                self.ctx.missing_locals.add(name)
                self.unresolved(name)
                return Source("global_temp", alias, None, label=name, explicit_alias=explicit)
            return Source("global_temp", alias, g.binding_columns(), g.id, None, explicit,
                          frozenset({"global_temp"}), label=name)
        rel = self.ctx.locals.get(name)
        via = frozenset({"local"})
        if rel is None and name in self.ctx.inherited:
            rel, via = self.ctx.inherited[name], frozenset({"local", "inherited"})
        if rel is None:
            self.ctx.missing_locals.add(name)
            self.unresolved(name)
            if not name.startswith("#"):
                self.warn(f"table variable {name} used before it is declared")
            return Source("local", alias, None, label=name, explicit_alias=explicit, via=via)
        return Source("local", alias, rel.binding_columns(), None, None, explicit, via, local_key=rel.key, label=name)

    def _pseudo_source(self, which: str, target: ObjectName, alias: str, explicit: bool) -> Source:
        t = self.cat.table(target)
        if t is None:
            return Source("pseudo", alias, None, label=which, explicit_alias=explicit)
        cols = {c.name: ColumnBinding(frozenset({column_id(t.name, c.name)}), "direct", c.data_type)
                for c in t.columns.values()}
        return Source("pseudo", alias, cols, t.id, t.name, explicit, frozenset({"pseudo"}), label=which)

    def table_source(self, t: exp.Table, scope: QueryScope, *, pseudo_target: ObjectName | None = None) -> Source:
        explicit = t.alias != ""
        if not t.name and not isinstance(t.this, (exp.Anonymous, exp.Parameter)):
            self.lin.parsed = False   # e.g. truncated "SELECT x FROM" (IGNORE mode yields an empty Table)
            self.warn("incomplete table reference")
            return Source("unknown", (t.alias or "?").lower(), None, explicit_alias=explicit, label="?")
        kind, name = _table_name(t)
        if kind == "local":
            return self._local_source(name, (t.alias or name).lower(), explicit)  # type: ignore[arg-type]
        if kind == "call":
            obj: ObjectName = name  # type: ignore[assignment]
            res = self.cat.resolve(obj)
            self.call_args(res, list(t.this.expressions), scope, self.line(t))
            return self._catalog_source(res, (t.alias or obj.name).lower(), explicit, obj.full)
        if kind == "cte":
            n: str = name  # type: ignore[assignment]
            cte = scope.find_cte(n)
            if cte is not None:
                return Source("cte", (t.alias or n).lower(), dict(cte.columns), explicit_alias=explicit,
                              via=frozenset({"cte"}), label=n)
            if n in ("inserted", "deleted"):
                target = pseudo_target or self.ctx.trigger_parent
                if target is not None:
                    return self._pseudo_source(n, target, (t.alias or n).lower(), explicit)
            obj = ObjectName(n)
        else:
            obj = name  # type: ignore[assignment]
        res = self.cat.resolve(obj)
        return self._catalog_source(res, (t.alias or obj.name).lower(), explicit, obj.full)

    def _derived_source(self, query: exp.Expression, alias_node: exp.TableAlias | None, parent: QueryScope | None,
                        kind: str = "derived") -> Source:
        proj = self.query(query, parent)
        cols = self._rename([(p.name, ColumnBinding(p.refs, p.transform, p.data_type)) for p in proj], alias_node)
        alias = alias_node.name.lower() if alias_node is not None and alias_node.name else ""
        return Source(kind, alias, cols, explicit_alias=True, via=frozenset({kind}), label=alias)

    @staticmethod
    def _rename(cols: list[tuple[str, ColumnBinding]], alias_node: exp.TableAlias | None) -> dict[str, ColumnBinding]:
        names = [c.name.lower() for c in alias_node.args.get("columns") or []] if alias_node is not None else []
        out: dict[str, ColumnBinding] = {}
        for i, (n, b) in enumerate(cols):
            out[names[i] if i < len(names) else n] = b
        return out

    def add_from(self, scope: QueryScope, node: exp.Expression | None, clause: str = "from") -> None:
        """Add a FROM / JOIN / APPLY item (and joins nested under it) to ``scope``."""
        if node is None:
            return
        if isinstance(node, exp.From):
            node = node.this
        src: Source | None = None
        if isinstance(node, exp.Table):
            src = self.table_source(node, scope)
        elif isinstance(node, exp.Subquery):
            src = self._derived_source(node.this, node.args.get("alias"), scope.parent)
        elif isinstance(node, exp.Lateral):
            inner = node.this
            if isinstance(inner, exp.Subquery):
                src = self._derived_source(inner.this, node.args.get("alias"), scope)   # sees left sources
            else:  # dbo.fn(args) / fn(args)
                fn = inner
                parts: list[str] = []
                while isinstance(fn, exp.Dot):
                    parts.insert(0, fn.this.name)
                    fn = fn.expression
                if isinstance(fn, exp.Anonymous):
                    obj = from_parts([*parts, fn.name])
                    res = self.cat.resolve(obj)
                    self.call_args(res, list(fn.expressions), scope, self.line(node))
                    alias = node.args.get("alias")
                    src = self._catalog_source(res, (alias.name if alias is not None else obj.name).lower(),
                                               alias is not None, obj.full)
                    if alias is not None and alias.args.get("columns") and src.columns is not None:
                        src.columns = self._rename(list(src.columns.items()), alias)
                else:
                    self.warn(f"unsupported APPLY source {type(inner).__name__}")
        elif isinstance(node, exp.Values):
            cols = {}
            alias = node.args.get("alias")
            for i, c in enumerate(alias.args.get("columns") or [] if alias is not None else []):
                refs: set[str] = set()
                for row in node.expressions:
                    if isinstance(row, exp.Tuple) and i < len(row.expressions):
                        refs |= self.expr(row.expressions[i], scope, "values")
                cols[c.name.lower()] = ColumnBinding(frozenset(refs), "expression")
            src = Source("derived", alias.name.lower() if alias is not None else "", cols, explicit_alias=True)
        else:
            self.warn(f"unsupported FROM item {type(node).__name__}")
        if src is not None:
            scope.add(src)
            self.object_read(src, clause, self.line(node))
        for j in node.args.get("joins") or []:
            self.join(scope, j)

    def call_args(self, res: Resolution, args: list[exp.Expression], scope: QueryScope, line: int | None) -> None:
        """TVF arguments: read with clause ``apply_arg``; each one is a type contact with its parameter."""
        params = list(getattr(res.info, "params", None) or []) if res.kind == "func" else []
        for i, arg in enumerate(args):
            opnd, _ = self.value_operand(arg, scope, "apply_arg")
            p = params[i] if i < len(params) else None
            if p is not None and opnd is not None:
                self.compare(Operand("parameter", f"{res.name.canonical}.{p.name}", data_type=p.data_type), opnd,
                             "arg", "apply_arg", self.line(arg) or line)

    def join(self, scope: QueryScope, j: exp.Join) -> None:
        self.add_from(scope, j.this, "join")
        if j.args.get("on") is not None:
            self.expr(j.args["on"], scope, "join")
        for u in j.args.get("using") or []:
            for src in scope.sources.values():
                if src.columns and u.name.lower() in src.columns:
                    b = src.columns[u.name.lower()]
                    self.record(exp.column(u.name), src.alias, b.refs, src.via, "join")

    # --- column binding ---------------------------------------------------------------------------------
    def _find_qualified(self, scope: QueryScope, qual: str, db: str | None) -> Source | None:
        s: QueryScope | None = scope
        while s is not None:
            if db is None and qual in s.sources:
                return s.sources[qual]
            for src in s.sources.values():   # bare / schema-qualified object name as qualifier
                if src.name is not None and src.name.name == qual and (db is None or src.name.schema == db):
                    if not src.explicit_alias or db is not None:
                        return src
            s = s.parent
        return None

    def bind(self, col: exp.Column, scope: QueryScope, clause: str,
             select_aliases: dict[str, ProjectedColumn] | None = None) -> frozenset[str]:
        name = col.name.lower()
        qual = col.table.lower() if col.table else None
        if self.ctx.dynamic and is_placeholder(name):
            # a column chosen at run time: every source in scope may be read (table-level, dynamic_unresolved)
            for src in scope.sources.values():
                if src.object_id:
                    self.lin.object_reads.setdefault(src.object_id, Usage()).add(
                        clause, self.line(col), src.via | {"dynamic", "dynamic_unresolved"})
            return frozenset()
        if qual:
            db = col.db.lower() if col.db else None
            src = self._find_qualified(scope, qual, db)
            if src is None:
                self.unresolved(f"{qual}.{name}")
                self.warn(f"unknown qualifier {qual!r} for column {name}")
                self.record(col, qual, frozenset(), frozenset(), clause)
                return frozenset()
            return self._bind_in(col, src, name, qual, clause)
        s: QueryScope | None = scope
        while s is not None:
            cands = [src for src in s.sources.values() if src.columns is not None and name in src.columns]
            opaque = [src for src in s.sources.values() if src.columns is None]
            if len(cands) == 1 and not opaque:
                return self._bind_in(col, cands[0], name, None, clause)
            if len(cands) == 1 and opaque:
                return self._bind_in(col, cands[0], name, None, clause)   # best effort
            if len(cands) > 1:
                refs = frozenset().union(*(c.columns[name].refs for c in cands))  # type: ignore[index]
                via = frozenset({"ambiguous"}).union(*(c.via for c in cands))
                self.warn(f"ambiguous column {name!r} ({', '.join(c.alias for c in cands)})")
                self.record(col, None, refs, via, clause)
                for c in cands:
                    self.object_read(c, clause, self.line(col))
                return refs
            if opaque:
                self.unresolved(f"{opaque[0].label or opaque[0].alias}.{name}")
                self.record(col, None, frozenset(), frozenset(), clause)
                return frozenset()
            s = s.parent
        if select_aliases and name in select_aliases:
            p = select_aliases[name]
            self.record(col, None, p.refs, frozenset({"select_alias"}), clause)
            return p.refs
        self.unresolved(name)
        self.warn(f"unresolved column {name!r}")
        self.record(col, None, frozenset(), frozenset(), clause)
        return frozenset()

    def _bind_in(self, col: exp.Column, src: Source, name: str, qual: str | None, clause: str) -> frozenset[str]:
        if src.columns is None:
            self.unresolved(f"{src.label or src.alias}.{name}")
            self.record(col, qual, frozenset(), src.via, clause)
            return frozenset()
        b = src.columns.get(name)
        if b is None:
            self.unresolved(f"{src.label or src.alias}.{name}")
            self.warn(f"column {name!r} not found in {src.label or src.alias}")
            self.record(col, qual, frozenset(), src.via, clause)
            return frozenset()
        self.last_binding = b
        self.record(col, qual, b.refs, src.via, clause)
        return b.refs

    # --- variables --------------------------------------------------------------------------------------
    def read_variable(self, node: exp.Parameter, clause: str) -> frozenset[str]:
        """A use of ``@v``: its value derives from the variable's refs (read with via 'variable')."""
        if isinstance(node.this, exp.Parameter):   # @@ROWCOUNT etc. — system functions
            return frozenset()
        v = self.ctx.variables.get("@" + node.name.lower())
        if v is None or not v.derives:
            return frozenset()
        line = self.line(node) or self.map_line(1)   # sqlglot keeps no line on Parameter nodes
        for r in v.derives:
            self.lin.reads.setdefault(r, Usage()).add(clause, line, {"variable"})
        return frozenset(v.derives)

    def assign_variable(self, name: str, value: exp.Expression | None, scope: QueryScope, clause: str,
                        line: int | None) -> None:
        compound = isinstance(value, exp.EQ) and value.this is None   # sqlglot's shape for `SET @v += x`
        if compound:
            value = value.expression
        opnd, derives = self.value_operand(value, scope, clause)
        v = self.ctx.variables.get(name)
        self.compare(Operand("variable", name, data_type=v.data_type if v else None), opnd, "assign", clause, line)
        frags = string_fragments(value, self.ctx.variables) if value is not None else None
        if frags is not None and all(f is None for f in frags) and not isinstance(value, (exp.Add, exp.DPipe)):
            frags = None   # not a string expression at all
        self.lin.assigns_variables = True
        lr.assign(self.ctx, name, derives, frags, compound=compound, line=line)

    # --- expressions ------------------------------------------------------------------------------------
    def expr(self, node: exp.Expression | None, scope: QueryScope, clause: str,
             select_aliases: dict[str, ProjectedColumn] | None = None) -> set[str]:
        """Resolve every column in ``node``; return the refs its *value* derives from."""
        out: set[str] = set()
        if not isinstance(node, exp.Expression):
            return out

        def visit(n: exp.Expression, value: bool) -> None:
            if isinstance(n, exp.Subquery) or isinstance(n, _QUERY_TYPES):
                q = n.this if isinstance(n, exp.Subquery) else n
                proj = self.query(q, scope)
                if value:
                    for p in proj:
                        out.update(p.refs)
                return
            if isinstance(n, exp.Column):
                if isinstance(n.this, exp.Star):
                    return
                refs = self.bind(n, scope, clause, select_aliases)
                if value:
                    out.update(refs)
                return
            if isinstance(n, exp.Parameter):
                refs = self.read_variable(n, clause)
                if value:
                    out.update(refs)
                return
            if isinstance(n, _COMPARISONS):
                lhs = n.this
                rhs = list(n.expressions) if isinstance(n, exp.In) else [n.expression]
                left, lrefs = self.value_operand(lhs, scope, clause, select_aliases)
                rights = [self.value_operand(r, scope, clause, select_aliases) for r in rhs]
                for child in n.iter_expressions():   # IN (subquery), LIKE … ESCAPE
                    if child is not lhs and all(child is not r for r in rhs):
                        visit(child, False)
                if value and not isinstance(n, exp.In):
                    out.update(lrefs)
                    for _, r in rights:
                        out.update(r)
                line = self.line(n)
                for right, _ in rights:
                    self.compare(left, right, _OPS[type(n)], clause, line)
                return
            if isinstance(n, exp.Dot):
                hit = udf_callee(n, self.cat)
                if hit is not None:
                    func, fn = hit
                    args = []
                    for i, a in enumerate(fn.expressions):
                        before = len(self.lin.refs)
                        sub = self.expr(a, scope, clause, select_aliases)
                        if value:
                            out.update(sub)
                        p = func.params[i] if i < len(func.params) else None
                        kind = ("variable" if isinstance(a, exp.Parameter) else "column" if isinstance(a, exp.Column)
                                else "literal" if not sub and len(self.lin.refs) == before else "expression")
                        arg_type = self.last_binding.data_type if kind == "column" and self.last_binding else None
                        if kind == "variable":
                            v = self.ctx.variables.get("@" + a.name.lower())
                            arg_type = v.data_type if v else None
                        args.append(ArgBinding(p.name if p else None, kind, a.sql(dialect="tsql"),
                                               derives=set(sub), arg_type=arg_type,
                                               param_type=p.data_type if p else None))
                    self.lin.invokes.append(UdfCall(func.id, clause, self.line(n), args))
                    return
            child_value = value and not isinstance(n, (exp.Exists, exp.In))   # predicates: no value flow
            for child in n.iter_expressions():
                visit(child, child_value)

        visit(node, True)
        return out

    # --- queries ----------------------------------------------------------------------------------------
    def ctes(self, with_: exp.With | None, scope: QueryScope) -> None:
        if with_ is None:
            return
        for cte in with_.expressions:
            alias = cte.args.get("alias")
            name = alias.name.lower()
            body = cte.this
            if isinstance(body, exp.Union) and any(
                    isinstance(t, exp.Table) and t.name.lower() == name and not t.db for t in body.expression.find_all(exp.Table)):
                anchor = self.query(body.this, scope)   # recursive CTE: the anchor defines the columns
                scope.ctes[name] = CteDef(name, self._rename(
                    [(p.name, ColumnBinding(p.refs, p.transform)) for p in anchor], alias))
            proj = self.query(body, scope)
            scope.ctes[name] = CteDef(name, self._rename(
                [(p.name, ColumnBinding(p.refs, p.transform, p.data_type)) for p in proj], alias))

    def query(self, node: exp.Expression, parent: QueryScope | None) -> list[ProjectedColumn]:
        if isinstance(node, exp.Subquery):
            return self.query(node.this, parent)
        if isinstance(node, (exp.Union, exp.Except, exp.Intersect)):
            scope = QueryScope(parent)
            self.ctes(node.args.get("with_"), scope)
            left = self.query(node.this, scope)
            right = self.query(node.expression, scope)
            merged = []
            for i, p in enumerate(left):
                r = right[i] if i < len(right) else None
                refs = p.refs | (r.refs if r else frozenset())
                transform = p.transform if r is None or r.transform == p.transform else "expression"
                merged.append(ProjectedColumn(p.name, p.ordinal, refs, transform, p.wildcard, p.data_type))
            return merged
        if not isinstance(node, exp.Select):
            self.warn(f"unsupported query node {type(node).__name__}")
            return []
        scope = QueryScope(parent)
        self.ctes(node.args.get("with_"), scope)
        self.add_from(scope, node.args.get("from_"))
        for j in node.args.get("joins") or []:
            self.join(scope, j)
        if node.args.get("where") is not None:
            self.expr(node.args["where"].this, scope, self.where_clause)
        for g in (node.args["group"].expressions if node.args.get("group") is not None else []):
            self.expr(g, scope, "group_by")
        if node.args.get("having") is not None:
            self.expr(node.args["having"].this, scope, "having")
        proj = self.projection(node, scope)
        if node.args.get("order") is not None:
            aliases = {p.name: p for p in proj if p.name}
            for o in node.args["order"].expressions:
                self.expr(o, scope, "order_by", aliases)
        return proj

    def projection(self, sel: exp.Select, scope: QueryScope) -> list[ProjectedColumn]:
        out: list[ProjectedColumn] = []

        def add(name: str, refs: frozenset[str] | set[str], transform: str, wildcard: bool = False,
                dtype: str | None = None) -> None:
            out.append(ProjectedColumn(name, len(out) + 1, frozenset(refs), transform, wildcard, dtype))

        def expand(src: Source, node: exp.Expression) -> None:
            if src.columns is None:
                self.warn(f"SELECT * over {src.label or src.alias}: columns unknown")
                return
            for cname, b in src.columns.items():
                line = self.line(node)
                for r in b.refs:
                    self.lin.reads.setdefault(r, Usage()).add("select", line, src.via | {"wildcard"})
                add(cname, b.refs, b.transform, True, b.data_type)

        for e in sel.expressions:
            if isinstance(e, exp.Star):
                for src in scope.sources.values():
                    expand(src, e)
                continue
            if isinstance(e, exp.Column) and isinstance(e.this, exp.Star):
                src = self._find_qualified(scope, e.table.lower(), e.db.lower() if e.db else None)
                if src is None:
                    self.warn(f"unknown qualifier {e.table!r} in {e.table}.*")
                else:
                    expand(src, e)
                continue
            if isinstance(e, exp.EQ) and isinstance(e.this, exp.Parameter):   # SELECT @v = expr
                self.assign_variable("@" + e.this.name.lower(), e.expression, scope, "select", self.line(e))
                continue
            if isinstance(e, exp.Alias):
                name, inner = e.alias.lower(), e.this
            elif isinstance(e, exp.Column):
                name, inner = e.name.lower(), e
            else:
                name, inner = "", e
            self.last_binding = None
            refs = self.expr(inner, scope, "select")
            if isinstance(inner, exp.Column):   # a bare column keeps its source's transform (aggregate, …)
                transform = self.last_binding.transform if self.last_binding is not None else "direct"
            elif _has_agg(inner):
                transform = "aggregate"
            elif not refs:
                transform = "literal"
            else:
                transform = "expression"
            dtype = None
            if transform == "direct" and isinstance(inner, exp.Column) and len(refs) == 1:
                dtype = self.an.ref_type(next(iter(refs)))
            add(name, refs, transform, dtype=dtype)
        return out

    # --- locals -----------------------------------------------------------------------------------------
    def register_local(self, name: str, kind: str, cols: list[tuple[str, str | None, set[str]]],
                       line: int | None, *, inferred: bool = False) -> LocalRelation | None:
        if name.startswith("##"):   # shared entity temp:##name; the first creating statement defines it
            g = self.an.globals.define(name, [(c, t) for c, t, _ in cols], self.ctx.program.canonical)
            self.lin.write(g.id, "create", line, via=frozenset({"global_temp"}))
            for c, _, d in cols:
                if c in g.columns:
                    self.lin.write(g.column_id(c), "insert" if d else "create", line, d,
                                   via=frozenset({"global_temp"}))
            return None
        rel = LocalRelation(local_relation_key(self.ctx.program, name), name, kind, line=line, inferred=inferred)
        for i, (c, t, d) in enumerate(cols, 1):
            rel.columns[c] = LocalColumn(c, i, t, set(d))
        if name in self.ctx.locals:
            self.warn(f"local relation {name} re-created")
        self.ctx.locals[name] = rel
        for c in rel.columns.values():
            self.lin.local_writes.setdefault(f"{rel.key}.{c.name}", set()).update(c.derives)
        return rel

    def write_local(self, rel: LocalRelation, col: str, derives: set[str]) -> None:
        c = rel.columns.get(col)
        if c is None:
            self.warn(f"column {col!r} not in {rel.name}")
            return
        c.derives |= derives
        self.lin.local_writes.setdefault(f"{rel.key}.{col}", set()).update(derives)

    # --- DML targets ------------------------------------------------------------------------------------
    def _target(self, t: exp.Table, scope: QueryScope) -> Source:
        """A DML target: an alias from FROM (``UPDATE o … FROM dbo.Orders o``) or an object."""
        if not t.db and not t.catalog and isinstance(t.this, exp.Identifier) and not (
                t.this.args.get("temporary") or t.this.args.get("global_")):
            hit = scope.sources.get(t.name.lower())
            if hit is not None:
                return hit
        src = self.table_source(t, scope)
        if src.alias not in scope.sources:
            scope.add(src)
        return src

    def _write_to(self, src: Source, col_name: str, derives: set[str], op: str, line: int | None,
                  ref_node: exp.Expression | None = None, *, positional: bool = False) -> frozenset[str]:
        col = col_name.lower()
        written: frozenset[str] = frozenset()
        if src.kind == "table" and src.name is not None:
            t = self.cat.table(src.name)
            if t is not None and col in t.columns:
                cid = column_id(t.name, col)
                self.lin.write(cid, op, line, derives, positional=positional, via=src.via)
                written = frozenset({cid})
            else:
                self.warn(f"write to unknown column {src.label}.{col}")
                self.unresolved(f"{src.label}.{col}")
        elif src.kind == "local" and src.local_key is not None:
            rels = [*self.ctx.locals.values(), *self.ctx.inherited.values()]
            rel = next((r for r in rels if r.key == src.local_key), None)
            if rel is not None:
                self.write_local(rel, col, derives)
        elif src.kind == "global_temp" and src.columns is not None:
            if col in src.columns:
                cid = next(iter(src.columns[col].refs))
                self.lin.write(cid, op, line, derives, positional=positional, via=src.via)
                written = frozenset({cid})
            else:
                self.warn(f"column {col!r} not in {src.label}")
        elif src.kind == "cte" and src.columns is not None:      # updatable CTE: write through
            b = src.columns.get(col)
            targets = [r for r in (b.refs if b else ()) if r.startswith("column:")]
            if b is None or b.transform != "direct" or len(targets) != 1:
                self.warn(f"cannot write through CTE column {src.alias}.{col}")
            else:
                self.lin.write(targets[0], op, line, derives, positional=positional, via=src.via)
                written = frozenset(targets)
        elif src.kind in ("external", "unknown"):
            self.unresolved(f"{src.label}.{col}")
        else:
            self.warn(f"write to {src.kind} {src.label or src.alias} is not tracked")
        if isinstance(ref_node, exp.Column):
            self.record(ref_node, ref_node.table.lower() or None, written, src.via, "set_target", read=False)
        return written

    def _write_table(self, src: Source, op: str, line: int | None) -> None:
        if src.kind in ("table", "global_temp") and src.object_id:
            self.lin.write(src.object_id, op, line, via=src.via)

    def _positional_targets(self, src: Source, explicit: list[str]) -> list[str]:
        if explicit:
            return explicit
        if src.kind == "table" and src.name is not None:
            t = self.cat.table(src.name)
            return [c.name for c in t.insertable_columns()] if t else []
        if src.kind in ("local", "global_temp") and src.columns is not None:
            return list(src.columns)
        return []

    def _write_rows(self, src: Source, cols: list[str], values: list[set[str]], op: str, line: int | None,
                    positional: bool) -> None:
        if len(cols) != len(values):
            self.warn(f"{op}: {len(values)} value(s) for {len(cols)} target column(s) in {src.label or src.alias}")
        for c, d in zip(cols, values):
            self._write_to(src, c, d, op, line, positional=positional)

    def output_clause(self, ret: exp.Returning | None, target: Source, into: OutputInto | None,
                      scope: QueryScope) -> None:
        if ret is None:
            return
        out_scope = QueryScope(scope)
        if target.name is not None and target.kind == "table":
            for which in ("inserted", "deleted"):
                out_scope.add(self._pseudo_source(which, target.name, which, False))
        values = [self.expr(e.this if isinstance(e, exp.Alias) else e, out_scope, "output") for e in ret.expressions]
        if into is None:
            return
        line = self.map_line(into.line)
        if isinstance(into.target, str):
            dest = self._local_source(into.target, into.target, False)
        else:
            dest = self._catalog_source(self.cat.resolve(into.target), into.target.name, False, into.target.full)
        cols = self._positional_targets(dest, list(into.columns))
        self._write_rows(dest, cols, values, "output_into", line, positional=not into.columns)

    # --- statements -------------------------------------------------------------------------------------
    def statement(self, st: exp.Expression, into: OutputInto | None) -> None:
        if isinstance(st, _QUERY_TYPES):
            self.select_statement(st)
        elif isinstance(st, exp.Insert):
            self.insert(st, into)
        elif isinstance(st, exp.Update):
            self.update(st, into)
        elif isinstance(st, exp.Delete):
            self.delete(st, into)
        elif isinstance(st, exp.Merge):
            self.merge(st, into)
        elif isinstance(st, exp.Create) and str(st.args.get("kind")).upper() == "TABLE":
            self.create_local(st)
        elif isinstance(st, exp.Declare):
            self.declare(st)
        elif isinstance(st, exp.Return):
            if st.this is not None and isinstance(st.this, (exp.Subquery, *_QUERY_TYPES)):
                self.lin.result_set = self.query(st.this, None)
            elif st.this is not None:
                self.expr(st.this, QueryScope(), "return")
        elif isinstance(st, (exp.TruncateTable,)):
            for t in st.expressions:
                src = self.table_source(t, QueryScope())
                self._write_table(src, "truncate", self.line(t))
        elif isinstance(st, (exp.Execute, exp.ExecuteSql)):
            self.exec_statement(st)
        elif isinstance(st, (exp.Drop, exp.Command)):
            pass   # DROP #t; commands
        elif isinstance(st, exp.Set):
            for item in st.expressions:   # only SET @v = expr carries lineage; SET NOCOUNT ON etc. don't
                e = item.this if isinstance(item, exp.SetItem) else item
                if isinstance(e, exp.EQ) and isinstance(e.this, exp.Parameter):
                    self.assign_variable("@" + e.this.name.lower(), e.expression, QueryScope(), "set", self.line(e))
        else:
            self.expr(st, QueryScope(), "other")   # SET @v = (SELECT …) etc.: capture reads

    def select_statement(self, st: exp.Expression) -> None:
        into = st.args.get("into") if isinstance(st, exp.Select) else None
        proj = self.query(st, None)
        if into is not None:
            t = into.this
            kind, name = _table_name(t) if isinstance(t, exp.Table) else ("?", None)
            if kind == "local":
                n: str = name  # type: ignore[assignment]
                self.register_local(n, "global_temp" if n.startswith("##") else "temp",
                                    [(p.name, p.data_type, set(p.refs)) for p in proj], self.line(t), inferred=True)
            else:
                self.warn("SELECT … INTO a permanent table is not tracked")
            return
        if not self.lin.assigns_variables:
            self.lin.result_set = proj

    def _stmt_scope(self, st: exp.Expression) -> QueryScope:
        scope = QueryScope()
        self.ctes(st.args.get("with_"), scope)
        return scope

    def insert(self, st: exp.Insert, into: OutputInto | None) -> None:
        scope = self._stmt_scope(st)
        target_node = st.this
        explicit: list[str] = []
        if isinstance(target_node, exp.Schema):
            explicit = [c.name.lower() for c in target_node.expressions]
            target_node = target_node.this
        if not isinstance(target_node, exp.Table):
            self.warn("unsupported INSERT target")
            return
        dest = self.table_source(target_node, scope)
        line = self.line(target_node)
        src = st.expression
        if src is None:   # INSERT … EXEC (sqlglot drops the EXEC part): recover it from tokens
            self.insert_exec(dest, explicit, line)
            return
        operands: list[tuple[int, Operand | None]] = []
        if isinstance(src, exp.Values):
            rows = [r for r in src.expressions if isinstance(r, exp.Tuple)]
            n = max((len(r.expressions) for r in rows), default=0)
            values = [set() for _ in range(n)]
            for r in rows:
                for i, e in enumerate(r.expressions):
                    opnd, refs = self.value_operand(e, scope, "values")
                    values[i] |= refs
                    operands.append((i, opnd))
        else:
            values = [set(p.refs) for p in self.query(src, scope)]
        cols = self._positional_targets(dest, explicit)
        if dest.kind == "table" and dest.name is not None:
            t = self.cat.table(dest.name)
            for i, opnd in operands:
                if t is not None and i < len(cols) and cols[i] in t.columns:
                    self.compare(self.column_target(column_id(t.name, cols[i]), cols[i]), opnd, "values", "values",
                                 line)
        if not explicit and dest.kind == "table" and len(cols) != len(values):
            self.warn(f"positional INSERT into {dest.label}: {len(values)} value(s) for {len(cols)} column(s)")
        self._write_rows(dest, cols, values, "insert", line, positional=not explicit)
        self.output_clause(st.args.get("returning"), dest, into, scope)

    def update(self, st: exp.Update, into: OutputInto | None) -> None:
        scope = self._stmt_scope(st)
        self.add_from(scope, st.args.get("from_"))
        for j in st.args.get("joins") or []:
            self.join(scope, j)
        target = self._target(st.this, scope)
        if not st.args.get("from_"):
            self.object_read(target, "update", self.line(st.this))
        if st.args.get("where") is not None:
            self.expr(st.args["where"].this, scope, "where")
        for item in st.expressions:
            if isinstance(item, exp.EQ) and isinstance(item.this, exp.Column):
                opnd, derives = self.value_operand(item.expression, scope, "set")
                line = self.line(item.this)
                written = self._write_to(target, item.this.name, derives, "update", line, item.this)
                for cid in sorted(written):
                    self.compare(self.column_target(cid, item.this.sql(dialect="tsql")), opnd, "set", "set", line)
            elif isinstance(item, exp.EQ) and isinstance(item.this, exp.Parameter):
                self.assign_variable("@" + item.this.name.lower(), item.expression, scope, "set", self.line(item))
            else:
                self.expr(item, scope, "set")
        self.output_clause(st.args.get("returning"), target, into, scope)

    def delete(self, st: exp.Delete, into: OutputInto | None) -> None:
        scope = self._stmt_scope(st)
        self.add_from(scope, st.this)
        for j in st.args.get("joins") or []:
            self.join(scope, j)
        tables = st.args.get("tables") or []
        target = self._target(tables[0], scope) if tables else next(iter(scope.sources.values()), None)
        if st.args.get("where") is not None:
            self.expr(st.args["where"].this, scope, "where")
        if target is not None:
            self._write_table(target, "delete", self.line(st.this))
            self.output_clause(st.args.get("returning"), target, into, scope)

    def merge(self, st: exp.Merge, into: OutputInto | None) -> None:
        scope = self._stmt_scope(st)
        target = self.table_source(st.this, scope)
        scope.add(target)
        self.object_read(target, "merge", self.line(st.this))
        self.add_from(scope, st.args.get("using"), "using")
        if st.args.get("on") is not None:
            self.expr(st.args["on"], scope, "merge_on")
        whens = st.args.get("whens")
        for w in (whens.expressions if whens is not None else []):
            if w.args.get("condition") is not None:
                self.expr(w.args["condition"], scope, "merge_on")
            then = w.args.get("then")
            if isinstance(then, exp.Update):
                for item in then.expressions:
                    if isinstance(item, exp.EQ) and isinstance(item.this, exp.Column):
                        opnd, d = self.value_operand(item.expression, scope, "set")
                        line = self.line(item.this)
                        written = self._write_to(target, item.this.name, d, "merge_update", line, item.this)
                        for cid in sorted(written):
                            self.compare(self.column_target(cid, item.this.sql(dialect="tsql")), opnd, "set", "set",
                                         line)
            elif isinstance(then, exp.Insert):
                cols_node, vals_node = then.this, then.expression
                cols = [c.name.lower() for c in (cols_node.expressions if cols_node is not None else [])]
                vals = [self.expr(v, scope, "values") for v in (vals_node.expressions if vals_node is not None else [])]
                cols = self._positional_targets(target, cols)
                self._write_rows(target, cols, vals, "merge_insert", self.line(then), positional=False)
            elif isinstance(then, exp.Var) and then.name.upper() == "DELETE":
                self._write_table(target, "merge_delete", self.line(st.this))
        self.output_clause(st.args.get("returning"), target, into, scope)

    def create_local(self, st: exp.Create) -> None:
        schema = st.this
        t = schema.this if isinstance(schema, exp.Schema) else schema
        if not isinstance(t, exp.Table):
            return
        kind, name = _table_name(t)
        if kind != "local":
            self.warn("CREATE TABLE of a permanent table inside a program is not tracked")
            return
        cols = [(c.name.lower(), type_of(c.args.get("kind")), set())
                for c in (schema.expressions if isinstance(schema, exp.Schema) else [])
                if isinstance(c, exp.ColumnDef)]
        n: str = name  # type: ignore[assignment]
        self.register_local(n, "global_temp" if n.startswith("##") else "temp", cols, self.line(t))

    def declare(self, st: exp.Declare) -> None:
        for item in st.expressions:
            kind = item.args.get("kind")
            names = item.this if isinstance(item.this, list) else [item.this]
            if isinstance(kind, exp.Schema):
                for n in names:
                    cols = [(c.name.lower(), type_of(c.args.get("kind")), set())
                            for c in kind.expressions if isinstance(c, exp.ColumnDef)]
                    self.register_local("@" + n.name.lower(), "table_var", cols, self.line(item))
            else:
                dtype = type_of(kind) if isinstance(kind, exp.DataType) else None
                for n in names:
                    lr.declare(self.ctx, "@" + n.name.lower(), dtype, self.line(item))
                    default = item.args.get("default")
                    if isinstance(default, exp.Expression):   # sqlglot stores False when absent
                        self.assign_variable("@" + n.name.lower(), default, QueryScope(), "declare", self.line(item))


    # --- EXEC / INSERT … EXEC / dynamic SQL (§3.4, §3.5) -----------------------------------------------
    def insert_exec(self, dest: Source, explicit: list[str], line: int | None) -> None:
        ie = split_insert_exec(self.seg_text)
        node = None
        if ie is not None:
            parsed = [s for s in sqlglot.parse(ie.exec_text, read="tsql", error_level=ErrorLevel.IGNORE) if s]
            node = parsed[0] if parsed else None
        if not isinstance(node, (exp.Execute, exp.ExecuteSql)):
            self.warn("unparsed INSERT … EXEC")
            self._write_table(dest, "insert_exec", line)
            return
        target_label = dest.object_id or dest.label or dest.alias
        site = self.exec_statement(node, insert_target=target_label, exec_text=ie.exec_text)
        cols = self._positional_targets(dest, explicit)
        rs_cols: list[ProjectedColumn] | None = None
        if site is not None and site.callee_id and site.callee_id.startswith("proc:"):
            callee = self.cat.program(site.callee_id.split(":", 1)[1])
            pl = self.an.program(callee) if callee else None
            sets = pl.result_set_columns() if pl else []
            if pl is None:
                self.warn(f"result sets of {site.callee_id} unavailable (call cycle)")
            elif not sets:
                self.warn(f"INSERT … EXEC: {site.callee_id} has no static result set")
            else:
                if len(sets) > 1:
                    self.warn(f"INSERT … EXEC: {site.callee_id} returns {len(sets)} result sets; using rs1")
                rs_name, rs_cols = sets[0]
                values = [{ocol_id(callee.name, rs_name, c.name)} for c in rs_cols]
                if len(values) != len(cols):
                    self.warn(f"insert_exec_count_mismatch: {site.callee_id}.{rs_name} has {len(values)} "
                              f"column(s), {target_label} expects {len(cols)}")
                self._write_rows_quiet(dest, cols, values, "insert_exec", line)
        if rs_cols is None:
            self._write_table(dest, "insert_exec", line)

    def _write_rows_quiet(self, src: Source, cols: list[str], values: list[set[str]], op: str,
                          line: int | None) -> None:
        for c, d in zip(cols, values):
            self._write_to(src, c, d, op, line, positional=True)

    def exec_statement(self, node: exp.Expression, *, insert_target: str | None = None,
                       exec_text: str | None = None) -> CallSite | None:
        line = self.line(node) or self.map_line(1)
        if isinstance(node, exp.ExecuteSql):
            self.sp_executesql(node, line)
            return None
        if isinstance(node.this, exp.Subquery):   # EXEC ('…' + @x)
            self.exec_string(exec_text or self.seg_text, line)
            return None
        site = bind_call(node, self.cat, self.ctx.variables, caller=self.an.program_id(self.ctx.program),
                         line=line, in_try=self.lin.in_try, in_catch=self.lin.in_catch, insert_target=insert_target)
        if site.dynamic:
            self.lin.dynamic.append(DynamicSql(line, "exec_variable_proc"))
        elif site.callee_id is None and not site.system and not site.external:
            self.unresolved(site.callee)
            self.warn(f"EXEC of unknown procedure {site.callee}")
        elif site.external:
            self.unresolved(site.callee)
        for a in site.args:
            for r in a.derives:
                self.lin.reads.setdefault(r, Usage()).add("exec_arg", line, {"variable"})
        callee = self.cat.program(site.callee_id.split(":", 1)[1]) if site.callee_id else None
        for param, var in site.output_bindings.items():
            p = next((x for x in callee.params if x.name == param), None) if callee else None
            derives = {ocol_id(callee.name, param)} if p is not None and p.direction == "out" else set()
            lr.assign(self.ctx, var, derives, None, compound=False, line=line)
        if site.return_var:
            lr.assign(self.ctx, site.return_var, set(), None, compound=False, line=line)
        self.lin.calls.append(site)
        return site

    def sp_executesql(self, node: exp.ExecuteSql, line: int | None) -> None:
        args = list(node.expressions)
        if not args:
            return
        frags = string_fragments(args[0], self.ctx.variables) or [None]
        decl = {}
        if len(args) > 1 and isinstance(args[1], (exp.National, exp.Literal)) and args[1].is_string:
            decl = parse_param_declarations(args[1].this)
        dyn_vars: dict[str, VarSymbol] = {}
        positional = iter(decl)
        for a in args[2:]:
            out = isinstance(a, exp.Alias) and a.alias.upper() in ("OUTPUT", "OUT")
            if out:
                a = a.this
            if isinstance(a, exp.EQ) and isinstance(a.this, exp.Parameter):
                pname, value = "@" + a.this.name.lower(), a.expression
            else:
                pname, value = next(positional, None), a
            if pname is None:
                continue
            derives = self.expr(value, QueryScope(), "exec_arg")
            dyn_vars[pname] = VarSymbol(pname, decl.get(pname), "in", set(derives))
        self.resolve_dynamic(frags, "sp_executesql", line, dyn_vars)

    def exec_string(self, text: str, line: int | None) -> None:
        inner = exec_string_inner(text)
        frags: list = [None]
        if inner is not None:
            try:
                sel = sqlglot.parse_one("SELECT " + inner, read="tsql", error_level=ErrorLevel.IGNORE)
                frags = string_fragments(sel.expressions[0], self.ctx.variables) or [None]
            except Exception:   # noqa: BLE001
                pass
        self.resolve_dynamic(frags, "exec_string", line, dict(self.ctx.variables))

    def resolve_dynamic(self, frags: list, kind: str, line: int | None, variables: dict[str, VarSymbol]) -> None:
        text, n = assemble(frags)
        d = DynamicSql(line, kind, text if any(f is not None for f in frags) else None, n)
        self.lin.dynamic.append(d)
        if d.text is None:
            return
        sub = ProgramContext(program=self.ctx.program, locals=self.ctx.locals, trigger_parent=self.ctx.trigger_parent,
                             variables=variables, inherited=self.ctx.inherited, dynamic=True)
        stmts = self.an.analyze_text(d.text, sub, lambda _n: line)
        d.parsed = bool(stmts) and all(s.parsed for s in stmts)
        dyn = frozenset({"dynamic"})
        for s in stmts:
            for ref, u in s.reads.items():
                tgt = self.lin.reads.setdefault(ref, Usage())
                for clause in u.clauses or {"dynamic"}:
                    tgt.add(clause, line, u.via | dyn)
            for ref, u in s.object_reads.items():
                tgt = self.lin.object_reads.setdefault(ref, Usage())
                tgt.clauses |= u.clauses
                tgt.lines |= {line} if line else set()
                tgt.via |= u.via | dyn
            for ref, w in s.writes.items():
                self.lin.write(ref, next(iter(w.ops)), line, w.derives, positional=w.positional, via=w.via | dyn)
            self.lin.refs += [ResolvedRef(line, r.text, r.alias, r.column, r.binds_to, r.via | dyn, r.clause)
                              for r in s.refs]
            self.lin.calls += s.calls
            self.lin.invokes += s.invokes
            self.lin.dynamic += s.dynamic
            self.lin.comparisons += [Comparison(c.left, c.right, c.op, c.clause, line) for c in s.comparisons]
            d.unresolved_objects += [u for u in s.unresolved if u not in d.unresolved_objects]
        if not d.parsed:
            d.literal_mentions = literal_mentions(d.text, self.cat)
            for ref in d.literal_mentions:
                bucket = self.lin.object_reads if ref.startswith("table:") else self.lin.reads
                bucket.setdefault(ref, Usage()).add("literal_mention", line, {"dynamic", "literal"})

# ============================================================================================================
# analyzer
# ============================================================================================================


def _update_columns(statements: list[StatementLineage]) -> list[str] | None:
    """§3.5 update guard: the trigger's effects (catalog / ``##temp`` writes, procedure calls, dynamic SQL) all
    sit under ``IF UPDATE(…)``: the union of their guard columns. Any unguarded effect, or none at all → None."""
    effects = [s for s in statements if s.writes or s.calls or s.dynamic]
    if not effects or any(s.update_guard is None for s in effects):
        return None
    return sorted(set().union(*(s.update_guard for s in effects)))


class Analyzer:
    """Pass 2 over a catalog. ``analyze_all()`` or ``program(name)``; inline SQL via ``analyze_sql()``.

    ``analyze_all`` runs twice when needed: pass A collects which callers create ``#temp`` relations and
    ``EXEC`` callees that use them without creating them (inherited temps), and which ``##global`` temps get
    defined; pass B re-resolves with that knowledge.
    """

    def __init__(self, catalog: Catalog) -> None:
        self.cat = catalog
        self._done: dict[str, ProgramLineage] = {}
        self._active: set[str] = set()
        self.globals = lr.GlobalTempRegistry()
        self._inherit: dict[str, dict[str, LocalRelation]] = {}   # callee canonical -> {#name: relation}

    def ref_type(self, ref: str) -> str | None:
        if ref.startswith("column:"):
            schema, table, col = ref.split(":", 1)[1].split(".", 2)
            t = self.cat.table(f"{schema}.{table}")
            c = t.columns.get(col) if t else None
            return c.data_type if c else None
        return None

    def program_id(self, name: ObjectName) -> str:
        p = self.cat.program(name)
        return p.id if p is not None else "<inline>"

    # --- whole catalog ----------------------------------------------------------------------------------
    def analyze_all(self) -> dict[str, ProgramLineage]:
        for _ in range(3):   # pass A, then re-runs while inherited / global temps keep appearing
            for key in sorted(self.cat.programs):
                self.program(self.cat.programs[key])
            if not self._link():
                break
            self._done.clear()
        return {self._done[k].program_id: self._done[k] for k in sorted(self._done)}

    def _link(self) -> bool:
        """Propagate callers' ``#temp`` relations into callees; True if anything new was learned."""
        changed = False
        for key, pl in self._done.items():
            for site in pl.calls:
                if not site.callee_id or not site.callee_id.startswith("proc:"):
                    continue
                callee_key = site.callee_id.split(":", 1)[1]
                callee = self._done.get(callee_key)
                if callee is None:
                    continue
                wanted = {n for n in callee.missing_locals if n.startswith("#") and not n.startswith("##")}
                inh = self._inherit.setdefault(callee_key, {})
                callee_name = self.cat.programs[callee_key].name
                for n in sorted(wanted):
                    src = pl.locals.get(n) or self._inherit.get(key, {}).get(n)
                    if src is None:
                        continue
                    rel = inh.get(n)
                    if rel is None:
                        rel = LocalRelation(local_relation_key(callee_name, n), n, "temp", line=src.line,
                                            inferred=src.inferred)
                        inh[n] = rel
                        changed = True
                    for c in src.columns.values():
                        mine = rel.columns.get(c.name)
                        if mine is None:
                            rel.columns[c.name] = LocalColumn(c.name, c.ordinal, c.data_type, set(c.derives))
                            changed = True
                        elif not c.derives <= mine.derives:
                            mine.derives |= c.derives
                            changed = True
        for pl in self._done.values():
            if any(n.startswith("##") and self.globals.get(n) is not None for n in pl.missing_locals):
                changed = True
        return changed

    def output_columns(self, p: ProgramInfo) -> list[ProjectedColumn] | None:
        pl = self.program(p)
        return pl.output_columns if pl is not None else None

    def program(self, p: ProgramInfo | str) -> ProgramLineage | None:
        if isinstance(p, str):
            info = self.cat.program(p)
            if info is None:
                raise KeyError(p)
            p = info
        key = p.name.canonical
        if key in self._done:
            return self._done[key]
        if key in self._active:
            return None   # dependency cycle; caller treats the source as opaque
        self._active.add(key)
        try:
            pl = self._analyze_program(p)
        finally:
            self._active.discard(key)
        self._done[key] = pl
        return pl

    def _analyze_program(self, p: ProgramInfo) -> ProgramLineage:
        pl = ProgramLineage(p.id, p.kind)
        key = p.name.canonical
        inherited = {n: LocalRelation(r.key, r.name, r.kind,
                                      {c.name: LocalColumn(c.name, c.ordinal, c.data_type, set(c.derives))
                                       for c in r.columns.values()}, r.line, r.inferred)
                     for n, r in self._inherit.get(key, {}).items()}
        ctx = ProgramContext(program=p.name, trigger_parent=p.parent_table, inherited=inherited)
        for prm in p.params:
            ctx.variables[prm.name] = VarSymbol(prm.name, prm.data_type, prm.direction)
        if p.func_type == "multi_tvf" and p.return_var:
            rel = LocalRelation(local_relation_key(p.name, p.return_var), p.return_var, "return_table")
            for i, (c, t) in enumerate(p.return_columns, 1):
                rel.columns[c] = LocalColumn(c, i, (t or "").replace(" primary key", "") or None)
            ctx.locals[p.return_var] = rel
        toks, err = try_lex(p.batch.text)
        if err or p.body_token is None:
            pl.warnings.append(err or "no program body")
            return pl
        segs = segment(p.batch.text, toks, p.body_token)
        pl.warnings += segs.warnings
        for seg in segs.segments:
            def map_line(n: int | None, seg: Segment = seg) -> int | None:
                return p.batch.file_line(seg.text_line(n)) if n else None
            pl.statements.append(self._statement(seg, ctx, map_line))
        if p.kind == "trigger" and "UPDATE" in p.events:
            pl.update_columns = _update_columns(pl.statements)
        pl.locals = dict(ctx.locals)
        pl.variables = dict(ctx.variables)
        pl.missing_locals = set(ctx.missing_locals) - set(ctx.inherited)
        pl.inherited = set(ctx.inherited)
        pl.output_params = [
            ProjectedColumn(prm.name, i, frozenset(ctx.variables[prm.name].derives),
                            "direct" if len(ctx.variables[prm.name].derives) <= 1 else "expression",
                            False, prm.data_type)
            for i, prm in enumerate((x for x in p.params if x.direction == "out"), 1)]
        if p.func_type == "scalar":
            for s in pl.statements:
                if s.kind == "RETURN" and s.result_set:
                    for c in s.result_set:
                        pl.return_refs |= c.refs
        # output columns
        if p.kind == "view" or p.func_type == "inline_tvf":
            body = [s for s in pl.statements if s.result_set is not None]
            if body:
                cols = body[-1].result_set or []
                if p.view_columns:
                    cols = [ProjectedColumn(p.view_columns[i] if i < len(p.view_columns) else c.name,
                                            c.ordinal, c.refs, c.transform, c.wildcard, c.data_type)
                            for i, c in enumerate(cols)]
                pl.output_columns = cols
            else:
                pl.warnings.append(f"{p.id}: no output columns found")
        elif p.func_type == "multi_tvf" and p.return_var in ctx.locals:
            rel = ctx.locals[p.return_var]
            pl.output_columns = [ProjectedColumn(c.name, c.ordinal, frozenset(c.derives),
                                                 "direct" if len(c.derives) <= 1 else "expression", False, c.data_type)
                                 for c in rel.columns.values()]
        return pl

    def _statement(self, seg: Segment, ctx: ProgramContext, map_line: Callable[[int | None], int | None]) -> StatementLineage:
        lin = StatementLineage(seg.kind, map_line(1), map_line(seg.end_line - seg.line + 1), seg.text,
                               in_try=seg.in_try, in_catch=seg.in_catch, update_guard=seg.update_guard)
        r = _Resolver(self, ctx, lin, map_line)
        text = seg.text
        if seg.kind == "CONDITION":
            text, checks = extract_update_checks(text)
            for col, ln in checks:
                parent = ctx.trigger_parent and self.cat.table(ctx.trigger_parent)
                refs = frozenset({column_id(parent.name, col)}) if parent and col in parent.columns else frozenset()
                if not refs:
                    r.unresolved(col)
                fake = exp.column(col)
                fake.this.meta["line"] = ln
                r.record(fake, None, refs, frozenset({"pseudo"}), "update_check")
            text = "SELECT 1 WHERE " + text
            r.where_clause = "condition"
        elif seg.kind in ("THROW", "PRINT", "RAISERROR", "TRANSACTION", "COMMIT", "ROLLBACK", "SAVE",
                          "BREAK", "CONTINUE", "WAITFOR", "OPEN", "FETCH", "CLOSE", "DEALLOCATE", "REVERT"):
            return lin   # no lineage
        elif seg.kind == "RETURN":
            text = _return_as_select(text)
            if text is None:
                return lin   # bare RETURN
        text, into = normalize_statement(text)
        r.seg_text = text
        if seg.kind == "EXEC" and exec_string_inner(text) is not None:
            r.exec_string(text, map_line(1))   # EXEC ('…' + @x): sqlglot mis-parses the string expression
            return lin
        try:
            stmts = [s for s in sqlglot.parse(text, read="tsql", error_level=ErrorLevel.IGNORE) if s is not None]
        except Exception as e:   # noqa: BLE001 — sqlglot can raise on pathological input even with IGNORE
            lin.parsed = False
            lin.warnings.append(f"parse error: {e}")
            return lin
        # an unknown statement (DBCC, BULK INSERT, CHECKPOINT …) comes back as a bare Column / Alias expression
        stmts = [s for s in stmts if not isinstance(s, _BARE_EXPRESSIONS)]
        if not stmts or all(isinstance(s, exp.Command) for s in stmts):
            lin.parsed = False
            lin.warnings.append(f"unparsed {seg.kind} statement")
            return lin
        if len(stmts) > 1:
            lin.warnings.append(f"segment parsed as {len(stmts)} statements")
        for st in stmts:
            try:
                r.statement(st, into)
            except ValueError as e:   # malformed names in IGNORE-mode trees; keep what was resolved so far
                lin.parsed = False
                lin.warnings.append(f"resolve error: {e}")
        if seg.kind == "CONDITION":
            lin.result_set = None
        return lin

    def analyze_text(self, text: str, ctx: ProgramContext,
                     map_line: Callable[[int | None], int | None]) -> list[StatementLineage]:
        """Segment ``text`` and resolve each statement in ``ctx``; ``map_line(seg, n)`` gives file lines."""
        segs = segment(text)
        out = []
        for seg in segs.segments:
            def seg_line(n: int | None, seg: Segment = seg) -> int | None:
                return map_line(seg.text_line(n)) if n else None
            st = self._statement(seg, ctx, seg_line)
            out.append(st)
        if not segs.segments and text.strip():
            out.append(StatementLineage("UNKNOWN", map_line(1), map_line(1), text, parsed=False))
        return out

    def analyze_sql(self, sql: str, *, program: ObjectName | None = None,
                    trigger_parent: ObjectName | None = None, line_offset: int = 0) -> list[StatementLineage]:
        """Resolve free-standing statements (tests, Batch 2). Local relations persist across them."""
        ctx = ProgramContext(program=program or _INLINE_PROGRAM, trigger_parent=trigger_parent)
        return self.analyze_text(sql, ctx, lambda n: line_offset + n if n else None)


def analyze_batch1(catalog: Catalog) -> dict[str, ProgramLineage]:
    return Analyzer(catalog).analyze_all()


__all__ = ["Analyzer", "Comparison", "Operand", "ProgramLineage", "StatementLineage", "Usage", "WriteUse",
           "analyze_batch1"]
