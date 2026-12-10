"""Python scanner (PLAN.md §10.3): stdlib ``ast`` → SQLAlchemy / Django / SQLModel / DB-API data access.

Pass 1 (all modules) collects mapped models:

- SQLAlchemy declarative: ``__tablename__``, ``__table_args__ = {"schema": …}``, ``Column("Status", String(20))``,
  ``mapped_column(…)``, the attribute name when no column name is given
- Django: ``class Meta: db_table = …``, ``models.CharField(db_column="Status", …)``
- SQLModel: ``class Order(SQLModel, table=True)``, annotated fields, ``Field(sa_column=Column(…))``
- plain dataclasses / Pydantic models are not mapped unless they declare a table

Pass 2 scans every function (module-level code is attributed to the ``py_module``):

- ORM reads ``session.get(Model, …)`` / ``query(Model)`` / ``select(Model)`` / ``Model.objects…`` →
  ``app_reads`` 1.0 with ``whole_entity``; ``Model.attr`` → that column; literal comparisons are recorded.
- ORM writes ``session.add(Model(…))``, ``insert(Model)``, ``Model.__table__.insert()``, ``Model.objects.create``.
- ``cursor.execute`` / ``executemany`` / ``session.execute(text(…))`` / ``exec_driver_sql`` / ``read_sql``:
  SQL from literals, f-strings, adjacent literals, ``+``, ``%`` and local constants (0.85, ``embedded_sql.py``).
- ``cursor.callproc("dbo.usp_X", (a, b))`` → ``app_calls_proc`` 1.0 with ``positional_args``; ODBC
  ``{CALL …}`` text → 0.85.
- ``row.Col`` / ``row["Col"]`` bind to result-set columns of a procedure the function runs (0.5, heuristic).
"""

from __future__ import annotations

import ast
import io
import re
import tokenize
from dataclasses import dataclass, field

from spire.code.embedded_sql import EmbeddedQuery, Piece, analyze_embedded, literal_text, query_refs
from spire.code.linker import CatalogLinker, literal_operand
from spire.code.models import AppModel, AppNode, AppRef, CodeStatement
from spire.code.sources import CodeSource
from spire.sql.lineage import Comparison

SQL_STYLES = ("qmark", "format", "named")
DRIVERS = ("pyodbc", "pymssql", "psycopg2", "psycopg", "sqlite3", "mysql", "MySQLdb", "oracledb", "cx_Oracle",
           "aioodbc", "asyncpg")
FRAMEWORKS = ("sqlalchemy", "django", "sqlmodel", "pandas")
EXECUTE_APIS = {"execute", "executemany", "exec_driver_sql", "read_sql", "read_sql_query"}
DJANGO_WRITES = {"create": "insert", "bulk_create": "insert", "get_or_create": "insert", "update_or_create": "update",
                 "update": "update", "bulk_update": "update", "delete": "delete"}
DJANGO_PARTIAL = {"values", "values_list", "count", "exists", "aggregate", "annotate", "only", "defer"}
_CMP = {ast.Eq: "=", ast.NotEq: "<>", ast.Lt: "<", ast.Gt: ">", ast.LtE: "<=", ast.GtE: ">="}


def _tail(node: ast.AST) -> str:
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Name):
        return node.id
    return ""


def _const_str(node: ast.AST | None) -> str | None:
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


def _kw(call: ast.Call, name: str) -> ast.AST | None:
    return next((k.value for k in call.keywords if k.arg == name), None)


# ============================================================================================================
# pass 1: models
# ============================================================================================================


@dataclass
class ColumnMap:
    column_id: str
    attr: str
    orm_type: str
    nullable: bool | None
    line: int


@dataclass
class ModelMap:
    name: str
    module: str
    node: ast.ClassDef
    source: CodeSource
    framework: str
    rel_id: str | None
    rel_name: str
    line: int
    columns: dict[str, ColumnMap] = field(default_factory=dict)        # attribute → column
    missing: list[str] = field(default_factory=list)

    @property
    def id(self) -> str:
        return f"py_class:{self.module}.{self.name}"


def _model_table(cls: ast.ClassDef) -> tuple[str, str | None, str | None, int] | None:
    """(framework, table, schema, line) for a mapped model class, else None."""
    bases = [ast.unparse(b) for b in cls.bases]
    table_kw = any(k.arg == "table" and isinstance(k.value, ast.Constant) and k.value.value is True
                   for k in cls.keywords)
    tablename, schema, line = None, None, cls.lineno
    django_table = None
    for st in cls.body:
        if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
            name = st.targets[0].id
            if name == "__tablename__" and _const_str(st.value):
                tablename, line = _const_str(st.value), st.lineno
            elif name == "__table_args__":
                d = st.value
                if isinstance(d, ast.Tuple) and d.elts:
                    d = d.elts[-1]
                if isinstance(d, ast.Dict):
                    for k, v in zip(d.keys, d.values):
                        if _const_str(k) == "schema":
                            schema = _const_str(v)
        elif isinstance(st, ast.ClassDef) and st.name == "Meta":
            for m in st.body:
                if isinstance(m, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "db_table" for t in m.targets):
                    django_table, line = _const_str(m.value), m.lineno
    if any(b.endswith("SQLModel") for b in bases) and table_kw:
        return "sqlmodel", tablename or cls.name, schema, line
    if any(b.endswith("models.Model") for b in bases):
        return "django", django_table or cls.name, None, line
    if tablename:
        return "sqlalchemy", tablename, schema, line
    return None


def _column_call(call: ast.Call, attr: str, annotation: ast.AST | None) -> tuple[str, str, bool | None, bool] | None:
    """(column name, orm type, nullable, explicit name) for a SQLAlchemy / SQLModel / Django column declaration."""
    fn = _tail(call.func)
    if fn in ("Column", "mapped_column"):
        name = _const_str(call.args[0]) if call.args else None
        type_node = next((a for a in call.args if _const_str(a) is None and _tail(getattr(a, "func", a)) != "ForeignKey"),
                         None)
        orm_type = ast.unparse(type_node) if type_node is not None else (ast.unparse(annotation) if annotation else "")
        nullable_kw = _kw(call, "nullable")
        if isinstance(nullable_kw, ast.Constant):
            nullable = bool(nullable_kw.value)
        elif isinstance(_kw(call, "primary_key"), ast.Constant) and _kw(call, "primary_key").value:
            nullable = False
        elif annotation is not None:
            nullable = "Optional" in ast.unparse(annotation) or "None" in ast.unparse(annotation)
        else:
            nullable = None
        return (name or attr), orm_type, nullable, name is not None
    if fn == "Field":
        sa = _kw(call, "sa_column")
        if isinstance(sa, ast.Call):
            return _column_call(sa, attr, annotation)
        ann = ast.unparse(annotation) if annotation is not None else ""
        return attr, ann, ("Optional" in ann or "None" in ann), False
    if fn.endswith("Field") or fn in ("ForeignKey", "OneToOneField"):
        if fn == "ManyToManyField":
            return None
        db_col = _const_str(_kw(call, "db_column"))
        null_kw = _kw(call, "null")
        default = attr + "_id" if fn in ("ForeignKey", "OneToOneField") else attr
        return (db_col or default), ast.unparse(call), (bool(null_kw.value) if isinstance(null_kw, ast.Constant)
                                                        else False), db_col is not None
    return None


# ============================================================================================================
# pass 2: functions
# ============================================================================================================


class _ModuleCtx:
    def __init__(self, ps: PythonScanner, src: CodeSource, tree: ast.Module) -> None:
        self.ps, self.src, self.tree = ps, src, tree
        self.module = src.module or "__main__"
        self.imports: dict[str, str] = {}               # local name → imported module / object path
        self.drivers: set[str] = set()
        self.frameworks: set[str] = set()
        self.constants: dict[str, list[tuple[int, ast.AST]]] = {}
        for st in tree.body:
            if isinstance(st, ast.Import):
                for a in st.names:
                    self.imports[a.asname or a.name.split(".")[0]] = a.name
            elif isinstance(st, ast.ImportFrom) and st.module:
                for a in st.names:
                    self.imports[a.asname or a.name] = f"{st.module}.{a.name}"
            elif isinstance(st, (ast.Assign, ast.AnnAssign)) and st.value is not None:
                targets = st.targets if isinstance(st, ast.Assign) else [st.target]
                for t in targets:
                    if isinstance(t, ast.Name):
                        self.constants.setdefault(t.id, []).append((st.lineno, st.value))
        for path in self.imports.values():
            root = path.split(".")[0]
            if root in DRIVERS:
                self.drivers.add(root)
            if root in FRAMEWORKS:
                self.frameworks.add(root)

    def model(self, name: str) -> ModelMap | None:
        return self.ps.model(name, self.module, self.imports)


class _FuncScan:
    def __init__(self, ctx: _ModuleCtx, scope: ast.AST, body: list[ast.stmt], app: AppNode) -> None:
        self.ctx, self.scope, self.body, self.app = ctx, scope, body, app
        self.linker = ctx.ps.linker
        self.refs: list[AppRef] = []
        self.procs: list[str] = []
        self.consumed: set[int] = set()
        self.locals: dict[str, list[tuple[int, ast.AST, str]]] = {}
        self.annotations = ""
        if isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef)):
            self.annotations = " ".join(ast.unparse(a.annotation) for a in scope.args.args + scope.args.kwonlyargs
                                        if a.annotation is not None)
        for n in self.nodes():
            if isinstance(n, ast.Assign):
                for t in n.targets:
                    if isinstance(t, ast.Name):
                        self.locals.setdefault(t.id, []).append((n.lineno, n.value, "="))
            elif isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name) and n.value is not None:
                self.locals.setdefault(n.target.id, []).append((n.lineno, n.value, "="))
            elif isinstance(n, ast.AugAssign) and isinstance(n.target, ast.Name) and isinstance(n.op, ast.Add):
                self.locals.setdefault(n.target.id, []).append((n.lineno, n.value, "+="))

    def nodes(self):
        """Every node of the scope; nested helper functions count as part of the enclosing function."""
        for st in self.body:
            yield from ast.walk(st)

    # ------------------------------------------------------------------ strings
    def constant_pieces(self, node: ast.Constant) -> list[Piece]:
        seg = ast.get_source_segment(self.ctx.src.text, node)
        if seg and (node.end_lineno or node.lineno) > node.lineno or (seg and seg.count('"') + seg.count("'") > 2):
            try:
                out = []
                for tok in tokenize.generate_tokens(io.StringIO(seg).readline):
                    if tok.type == tokenize.STRING:
                        val = ast.literal_eval(tok.string)
                        if isinstance(val, str):
                            out.append(Piece(val, node.lineno + tok.start[0] - 1))
                if out and "".join(p.text or "" for p in out) == node.value:
                    return out
            except (tokenize.TokenError, SyntaxError, ValueError, IndentationError):
                pass
        return [Piece(node.value, node.lineno)]

    def pieces(self, node: ast.AST | None, depth: int = 0) -> list[Piece]:
        if node is None:
            return []
        ln = getattr(node, "lineno", 0)
        if depth > 8:
            return [Piece(None, ln, ast.unparse(node)[:60])]
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return self.constant_pieces(node)
        if isinstance(node, ast.JoinedStr):
            out = []
            for v in node.values:
                if isinstance(v, ast.Constant) and isinstance(v.value, str):
                    out.append(Piece(v.value, getattr(v, "lineno", ln)))
                elif isinstance(v, ast.FormattedValue):
                    out.append(Piece(None, getattr(v, "lineno", ln), ast.unparse(v.value)))
            return out
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            return self.pieces(node.left, depth + 1) + self.pieces(node.right, depth + 1)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mod):
            return self.pieces(node.left, depth + 1)
        if isinstance(node, ast.Call) and _tail(node.func) == "text" and node.args:
            return self.pieces(node.args[0], depth + 1)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "format" \
                and _const_str(node.func.value) is not None:
            out = []
            for i, part in enumerate(re.split(r"(\{[^{}]*\})", node.func.value.value)):
                out.append(Piece(None, ln, part) if i % 2 else Piece(part.replace("{{", "{").replace("}}", "}"), ln))
            return [p for p in out if p.is_hole or p.text]
        if isinstance(node, ast.Name):
            defs = [d for d in self.locals.get(node.id, []) if d[0] <= ln]
            if defs:
                base = [d for d in defs if d[2] == "="]
                start = base[-1] if base else defs[0]
                out = self.pieces(start[1], depth + 1)
                for d in defs:
                    if d[2] == "+=" and d[0] >= start[0]:
                        out += self.pieces(d[1], depth + 1)
                return out
            consts = self.ctx.constants.get(node.id)
            if consts:
                return self.pieces(consts[-1][1], depth + 1)
        return [Piece(None, ln, ast.unparse(node)[:60])]

    def resolve(self, node: ast.AST, depth: int = 0) -> ast.AST:
        """Follow a local name to its last assigned value (``q = select(Order)`` → the call)."""
        while isinstance(node, ast.Name) and depth < 5:
            defs = [d for d in self.locals.get(node.id, []) if d[0] <= getattr(node, "lineno", 0) and d[2] == "="]
            if not defs:
                break
            node, depth = defs[-1][1], depth + 1
        return node

    # ------------------------------------------------------------------ records
    def statement_span(self, node: ast.AST) -> tuple[int, int]:
        ln = getattr(node, "lineno", self.app.start_line)
        for st in self.body:
            if st.lineno <= ln <= (st.end_lineno or st.lineno):
                if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    break
                return st.lineno, st.end_lineno or st.lineno
        return ln, getattr(node, "end_lineno", ln) or ln

    def ref(self, kind: str, source: str, conf: str, api: str, node: ast.AST, stmt_kind: str = "orm_query",
            **attrs) -> None:
        ln = getattr(node, "lineno", self.app.start_line)
        self.refs.append(AppRef(kind, source, self.app.id, conf, api, {ln}, attrs))
        a, b = self.statement_span(node)
        self.app.statements.append(CodeStatement(a, b, stmt_kind, {source}, api))

    def drivers(self) -> set[str]:
        named = {d for d in self.ctx.drivers if d in self.annotations}
        return named or set(self.ctx.drivers)

    def query(self, pieces: list[Piece], api: str, node: ast.AST) -> EmbeddedQuery | None:
        if not any(not p.is_hole for p in pieces):
            self.app.flags |= {"needs_review", "dynamic_sql"}
            self.app.unresolved(f"<dynamic SQL: {ast.unparse(node)[:60]}>")
            return None
        q = analyze_embedded(self.linker.analyzer, pieces, api=api, styles=SQL_STYLES)
        if q is None:
            return None
        self.app.queries.append(q)
        self.app.flags |= q.flags & {"needs_review", "dynamic_unresolved"}
        for u in q.unresolved:
            self.app.unresolved(u)
        refs = query_refs(q, self.app.id)
        self.refs += refs
        self.app.comparisons += q.comparisons
        self.app.statements.append(CodeStatement(q.line, q.end_line, "sql", {r.source for r in refs}, api))
        self.procs += [r.source for r in refs if r.kind == "app_calls_proc"]
        return q

    def entity_read(self, m: ModelMap, node: ast.AST, whole: bool, api: str) -> None:
        self.app.framework_tags.add(m.framework)
        if m.rel_id:
            self.ref("app_reads", m.rel_id, "orm", api, node, via_entity=m.name, whole_entity=whole)
        if whole:
            for c in m.columns.values():
                self.ref("app_reads", c.column_id, "orm", api, node, via_entity=m.name, whole_entity=True,
                         property=c.attr)

    def entity_write(self, m: ModelMap, node: ast.AST, op: str, api: str) -> None:
        self.app.framework_tags.add(m.framework)
        if m.rel_id:
            self.ref("app_writes", m.rel_id, "orm", api, node, "orm_write", op={op}, via_entity=m.name)
        if op != "delete":
            for c in m.columns.values():
                self.ref("app_writes", c.column_id, "orm", api, node, "orm_write", op={op}, via_entity=m.name,
                         property=c.attr)

    def model_arg(self, node: ast.AST) -> ModelMap | None:
        return self.ctx.model(node.id) if isinstance(node, ast.Name) else None

    # ------------------------------------------------------------------ scan
    def run(self) -> None:
        calls = [n for n in self.nodes() if isinstance(n, ast.Call)]
        calls.sort(key=lambda c: (c.lineno, c.col_offset))
        for call in calls:
            self.call(call)
        for n in self.nodes():
            if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name):
                m = self.ctx.model(n.value.id)
                c = m.columns.get(n.attr) if m is not None else None
                if c is not None:
                    self.ref("app_reads", c.column_id, "orm", "orm", n, via_entity=m.name, property=c.attr)
            elif isinstance(n, ast.Compare) and len(n.ops) == 1 and type(n.ops[0]) in _CMP:
                left, right = n.left, n.comparators[0]
                if isinstance(right, ast.Attribute):
                    left, right = right, left
                if isinstance(left, ast.Attribute) and isinstance(left.value, ast.Name) and isinstance(right, ast.Constant):
                    m = self.ctx.model(left.value.id)
                    c = m.columns.get(left.attr) if m is not None else None
                    if c is not None:
                        self.app.comparisons.append(Comparison(
                            self.linker.column_operand(c.column_id, ast.unparse(left)),
                            literal_operand(right.value, ast.unparse(right)), _CMP[type(n.ops[0])], "where",
                            n.lineno))
        self.rows()

    def call(self, call: ast.Call) -> None:
        if id(call) in self.consumed:
            return
        fn = _tail(call.func)
        recv = call.func.value if isinstance(call.func, ast.Attribute) else None
        if fn in EXECUTE_APIS and call.args:
            arg = self.resolve(call.args[0])
            if isinstance(arg, ast.Call):
                self.consumed.add(id(arg))
                inner = _tail(arg.func)
                if inner in ("select", "insert", "update", "delete") or self.model_arg(arg.func) is not None:
                    self.orm_call(arg)
                    return
                if inner == "text":
                    self.app.framework_tags.add("sqlalchemy")
            if fn in ("read_sql", "read_sql_query"):
                self.app.framework_tags.add("pandas")
            elif not (isinstance(arg, ast.Call) and _tail(arg.func) == "text"):
                self.app.framework_tags |= self.drivers() or ({"sqlalchemy"} if fn == "exec_driver_sql" else set())
            self.query(self.pieces(call.args[0]), fn, call)
        elif fn == "text" and call.args:
            self.app.framework_tags.add("sqlalchemy")
            self.query(self.pieces(call.args[0]), "text", call)
        elif fn == "callproc" and call.args:
            name = literal_text(self.pieces(call.args[0]))
            self.app.framework_tags |= self.drivers()
            if not name:
                self.app.flags |= {"needs_review", "dynamic_sql"}
                return
            args = call.args[1] if len(call.args) > 1 else _kw(call, "parameters")
            count = len(args.elts) if isinstance(args, (ast.Tuple, ast.List)) else (0 if args is None else None)
            pid, canon = self.linker.proc(name)
            if pid is None:
                self.app.unresolved(canon)
                return
            self.procs.append(pid)
            self.ref("app_calls_proc", pid, "orm", "callproc", call, "proc_call", param_bindings=set(),
                     positional_args=count, output_params=set())
        else:
            self.orm_call(call, recv)

    def orm_call(self, call: ast.Call, recv: ast.AST | None = None) -> None:
        fn = _tail(call.func)
        if recv is None and isinstance(call.func, ast.Attribute):
            recv = call.func.value
        # Django: Model.objects.<op>(…)
        if isinstance(recv, ast.Attribute) and recv.attr == "objects" and isinstance(recv.value, ast.Name):
            m = self.ctx.model(recv.value.id)
            if m is not None:
                if fn in DJANGO_WRITES:
                    self.entity_write(m, call, DJANGO_WRITES[fn], f"objects.{fn}")
                else:
                    self.entity_read(m, call, fn not in DJANGO_PARTIAL, f"objects.{fn}")
                return
        # Model.__table__.insert() / update() / delete()
        if isinstance(recv, ast.Attribute) and recv.attr == "__table__" and isinstance(recv.value, ast.Name) \
                and fn in ("insert", "update", "delete", "select"):
            m = self.ctx.model(recv.value.id)
            if m is not None:
                if fn == "select":
                    self.entity_read(m, call, True, "__table__.select")
                else:
                    self.entity_write(m, call, fn, f"__table__.{fn}")
            return
        if fn in ("get", "query", "select", "scalars", "exec") or (fn in ("insert", "update", "delete") and recv is None):
            for a in call.args:
                m = self.model_arg(a)
                if m is None:
                    continue
                if fn in ("insert", "update", "delete"):
                    self.entity_write(m, call, fn, fn)
                else:
                    self.entity_read(m, call, True, fn)
        elif fn in ("add", "add_all", "merge"):
            items = call.args[0].elts if call.args and isinstance(call.args[0], (ast.List, ast.Tuple)) else call.args[:1]
            for it in items:
                it = self.resolve(it)
                if isinstance(it, ast.Call):
                    m = self.model_arg(it.func)
                    if m is not None:
                        self.entity_write(m, call, "insert" if fn != "merge" else "update", f"session.{fn}")

    def rows(self) -> None:
        cols: dict[str, str] = {}
        for pid in self.procs:
            for name, oid in self.linker.rs_columns.get(pid, {}).items():
                cols.setdefault(name, oid)
        if not cols:
            return
        call_funcs = {id(n.func) for n in self.nodes() if isinstance(n, ast.Call)}
        skip = set(self.ctx.imports) | set(self.ctx.ps.models)
        for n in self.nodes():
            name, base = None, None
            if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and id(n) not in call_funcs:
                name, base = n.attr, n.value.id
            elif isinstance(n, ast.Subscript) and isinstance(n.value, ast.Name) and _const_str(n.slice):
                name, base = _const_str(n.slice), n.value.id
            if name is None or base in skip or base == "self":
                continue
            oid = cols.get(name.lower())
            if oid is not None:
                self.ref("app_reads", oid, "heuristic", "row", n, "row_access", column=name)


# ============================================================================================================
# scanner
# ============================================================================================================


class PythonScanner:
    def __init__(self, linker: CatalogLinker) -> None:
        self.linker = linker
        self.models: dict[str, list[ModelMap]] = {}

    def model(self, name: str, module: str, imports: dict[str, str]) -> ModelMap | None:
        cands = self.models.get(name)
        if not cands:
            imported = imports.get(name)
            if imported:
                cands = self.models.get(imported.rsplit(".", 1)[-1])
            if not cands:
                return None
        same = [m for m in cands if m.module == module]
        if same:
            return same[0]
        imported = imports.get(name, "")
        via = [m for m in cands if imported.startswith(m.module + ".") or imported == f"{m.module}.{m.name}"]
        if via:
            return via[0]
        return cands[0] if len(cands) == 1 else None

    def scan(self, sources: list[CodeSource], model: AppModel) -> None:
        parsed: list[tuple[CodeSource, ast.Module]] = []
        for src in sources:
            try:
                tree = ast.parse(src.text, filename=src.rel)
            except SyntaxError as e:
                model.warnings.append(f"{src.rel}: Python syntax error at line {e.lineno}; skipped")
                continue
            parsed.append((src, tree))
            for st in tree.body:
                if isinstance(st, ast.ClassDef):
                    m = self.model_map(src, st)
                    if m is not None:
                        self.models.setdefault(m.name, []).append(m)
        for src, tree in parsed:
            self.scan_module(src, tree, model)

    def model_map(self, src: CodeSource, cls: ast.ClassDef) -> ModelMap | None:
        info = _model_table(cls)
        if info is None:
            return None
        framework, table, schema, ln = info
        rel_id, canon = self.linker.relation(table, schema)
        m = ModelMap(cls.name, src.module or "__main__", cls, src, framework, rel_id, canon, ln)
        for st in cls.body:
            target, value, ann = None, None, None
            if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
                target, value = st.targets[0].id, st.value
            elif isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name):
                target, value, ann = st.target.id, st.value, st.annotation
            if target is None or target.startswith("__") or target == "model_config":
                continue
            col = None
            if isinstance(value, ast.Call):
                if _tail(value.func) in ("relationship", "Relationship"):
                    continue
                col = _column_call(value, target, ann)
            elif framework == "sqlmodel" and ann is not None:
                text_ann = ast.unparse(ann)
                if any(s in text_ann for s in ("list[", "List[", "Relationship")):
                    continue
                col = (target, text_ann, "Optional" in text_ann or "None" in text_ann, False)
            if col is None:
                continue
            name, orm_type, nullable, _explicit = col
            cid = self.linker.column(rel_id, name) if rel_id else None
            if cid is None:
                if rel_id:
                    m.missing.append(f"{canon}.{name.lower()}")
                continue
            m.columns[target] = ColumnMap(cid, target, orm_type, nullable, st.lineno)
        return m

    def scan_module(self, src: CodeSource, tree: ast.Module, model: AppModel) -> None:
        ctx = _ModuleCtx(self, src, tree)
        lines = src.text.splitlines()
        mod_id = f"py_module:{ctx.module}"
        mnode = AppNode(mod_id, "py_module", "python", ctx.module, src.rel, 1, max(len(lines), 1),
                        signature=f"module {ctx.module}", definition=src.text,
                        framework_tags=set(ctx.drivers) | (ctx.frameworks - {"pandas"}))
        children: list[AppNode] = []
        refs: list[AppRef] = []

        def seg(node: ast.AST) -> str:
            return ast.get_source_segment(src.text, node) or ""

        def signature(fn: ast.AST) -> str:
            first = lines[fn.lineno - 1].strip() if fn.lineno - 1 < len(lines) else ""
            return first.split("#", 1)[0].strip().rstrip(":")

        models_here = [m for ms in self.models.values() for m in ms if m.module == ctx.module and m.source is src]
        class_ids = {m.name: m.id for m in models_here}
        for m in models_here:
            cnode = AppNode(m.id, "py_class", "python", m.name, src.rel, m.node.lineno, m.node.end_lineno or m.node.lineno,
                            signature=signature(m.node), parent=mod_id, framework_tags={m.framework},
                            class_role="entity", definition=seg(m.node))
            if m.rel_id is None:
                cnode.unresolved(m.rel_name)
            for ref in m.missing:
                cnode.unresolved(ref)
            if m.rel_id:
                refs.append(AppRef("app_maps_entity", m.rel_id, m.id, "orm", "mapping", {m.line},
                                   {"mapping": "attribute" if m.framework != "sqlmodel" else "convention",
                                    "entity": m.name}))
            for c in m.columns.values():
                refs.append(AppRef("app_maps_entity", c.column_id, m.id, "orm", "mapping", {c.line},
                                   {"property": c.attr, "orm_type": c.orm_type, "nullable": c.nullable,
                                    "mapping": "attribute"}))
                cnode.statements.append(CodeStatement(c.line, c.line, "mapping", {c.column_id}, "mapping"))
            children.append(cnode)

        seen: dict[str, int] = {}

        def function(fn: ast.FunctionDef | ast.AsyncFunctionDef, qual: str, parent: str) -> None:
            seen[qual] = seen.get(qual, 0) + 1
            fid = f"py_function:{ctx.module}.{qual}" + (f"#{seen[qual]}" if seen[qual] > 1 else "")
            node = AppNode(fid, "py_function", "python", fn.name, src.rel, fn.lineno, fn.end_lineno or fn.lineno,
                           signature=signature(fn), parent=parent, definition=seg(fn))
            scan = _FuncScan(ctx, fn, fn.body, node)
            scan.run()
            if scan.refs or node.unresolved_refs or node.flags:
                refs.extend(scan.refs)
                children.append(node)

        for st in tree.body:
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
                function(st, st.name, mod_id)
            elif isinstance(st, ast.ClassDef):
                parent = class_ids.get(st.name, mod_id)
                for m in st.body:
                    if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        function(m, f"{st.name}.{m.name}", parent)
        top = [st for st in tree.body if not isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef,
                                                              ast.Import, ast.ImportFrom))]
        mscan = _FuncScan(ctx, tree, top, mnode)
        mscan.run()
        refs.extend(mscan.refs)
        if not children and not mscan.refs and not mnode.unresolved_refs:
            return
        model.add_node(mnode)
        for c in children:
            mnode.framework_tags |= c.framework_tags
            model.add_node(c)
        for r in refs:
            model.add_ref(r)


def scan_python(sources: list[CodeSource], linker: CatalogLinker, model: AppModel) -> PythonScanner:
    ps = PythonScanner(linker)
    ps.scan(sources, model)
    return ps


__all__ = ["PythonScanner", "scan_python"]
