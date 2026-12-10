"""C# scanner (PLAN.md §10.2): tree-sitter-c-sharp → EF Core / Dapper / ADO.NET data access.

Pass 1 (all files) collects entity mappings:

- ``[Table("Orders", Schema = "dbo")]`` / ``[Column("Status")]`` / ``[NotMapped]`` (``mapping=attribute``)
- ``modelBuilder.Entity<T>().ToTable(…)`` and ``.Property(x => x.P).HasColumnName(…)``, chained or inside an
  ``Entity<T>(b => { … })`` lambda (``mapping=fluent``)
- convention: ``DbSet<T>`` property name, then the class name; a property maps the column of the same name
  when the catalog has it (``mapping=convention``)

Pass 2 scans every method body:

- LINQ on a ``DbSet`` (method chains and query syntax): lambda parameters bind to the entity, member access
  maps to the column (``app_reads`` 1.0, ``via_entity``); materializing the whole entity sets
  ``whole_entity`` on every mapped column; ``Add`` / ``Update`` / ``Remove`` / ``ExecuteUpdate`` /
  ``ExecuteDelete`` write; literal comparisons are recorded like T-SQL comparisons.
- ``FromSqlRaw`` / ``FromSqlInterpolated`` / ``ExecuteSqlRaw(Async)`` / ``SqlQuery*``, Dapper
  ``Query*`` / ``Execute*``, ``SqlCommand`` text: embedded SQL (0.85, ``embedded_sql.py``).
- Stored procedures through ``SqlCommand`` + ``CommandType.StoredProcedure`` (``SqlParameter`` /
  ``Parameters.Add*``) or Dapper ``commandType: CommandType.StoredProcedure`` (``DynamicParameters.Add`` or an
  anonymous object): ``app_calls_proc`` 1.0 with ``param_bindings`` and ``output_params``.
- ``reader["Col"]`` / ``reader.GetOrdinal("Col")`` bind to the result-set columns of a procedure the method
  runs (``app_reads`` 0.5, heuristic).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterator

import tree_sitter_c_sharp as tscs
from tree_sitter import Language, Node, Parser

from spire.code.embedded_sql import EmbeddedQuery, Piece, analyze_embedded, literal_text, query_refs
from spire.code.linker import CatalogLinker, literal_operand
from spire.code.models import AppModel, AppNode, AppRef, CodeStatement
from spire.code.sources import CodeSource
from spire.sql.lineage import Comparison

LANGUAGE = Language(tscs.language())

EF_SQL_APIS = {"FromSqlRaw", "FromSqlInterpolated", "FromSql", "ExecuteSqlRaw", "ExecuteSqlRawAsync",
               "ExecuteSqlInterpolated", "ExecuteSqlInterpolatedAsync", "ExecuteSql", "ExecuteSqlAsync",
               "SqlQuery", "SqlQueryRaw"}
DAPPER_APIS = {"Query", "QueryFirst", "QueryFirstOrDefault", "QuerySingle", "QuerySingleOrDefault", "QueryMultiple",
               "Execute", "ExecuteScalar", "ExecuteReader"}
COMMAND_TYPES = {"SqlCommand", "OleDbCommand", "OdbcCommand", "SqliteCommand", "NpgsqlCommand", "MySqlCommand",
                 "DbCommand"}
PARAMETER_TYPES = {"SqlParameter", "OleDbParameter", "OdbcParameter", "SqliteParameter", "NpgsqlParameter",
                   "MySqlParameter", "DbParameter"}
NON_MATERIALIZING = {"Select", "SelectMany", "Count", "LongCount", "Any", "All", "Sum", "Min", "Max", "Average",
                     "GroupBy", "ExecuteDelete", "ExecuteUpdate"}
WRITE_OPS = {"Add": "insert", "AddRange": "insert", "Attach": "update", "Update": "update", "UpdateRange": "update",
             "Remove": "delete", "RemoveRange": "delete", "ExecuteDelete": "delete", "ExecuteUpdate": "update"}
COLLECTIONS = {"ICollection", "IList", "List", "IEnumerable", "HashSet", "ISet", "IReadOnlyCollection",
               "IReadOnlyList", "Collection"}
LITERALS = {"string_literal": str, "verbatim_string_literal": str, "raw_string_literal": str,
            "integer_literal": int, "real_literal": float, "boolean_literal": bool, "null_literal": None,
            "character_literal": str}
_CMP = {"==": "=", "!=": "<>", "<": "<", ">": ">", "<=": "<=", ">=": ">="}
_ESC = {"n": "\n", "t": "\t", "r": "\r", "0": "\0", "\\": "\\", '"': '"', "'": "'", "a": "\a", "b": "\b",
        "f": "\f", "v": "\v"}


def parser() -> Parser:
    return Parser(LANGUAGE)


def text(node: Node | None) -> str:
    return node.text.decode("utf-8") if node is not None and node.text is not None else ""


def line(node: Node) -> int:
    return node.start_point[0] + 1


def end_line(node: Node) -> int:
    return node.end_point[0] + 1


def walk(node: Node, *, skip: tuple[str, ...] = ()) -> Iterator[Node]:
    stack = [node]
    while stack:
        n = stack.pop()
        yield n
        if n is not node and n.type in skip:
            continue
        stack.extend(reversed(n.children))


def descendants(node: Node, *types: str) -> list[Node]:
    return [n for n in walk(node) if n.type in types]


def simple_name(node: Node | None) -> str:
    """``identifier`` / ``generic_name`` (``Set<Order>``) / qualified names → the last simple identifier."""
    if node is None:
        return ""
    if node.type == "identifier":
        return text(node)
    if node.type == "generic_name":
        for c in node.children:
            if c.type == "identifier":
                return text(c)
    if node.type in ("qualified_name", "member_access_expression"):
        name = node.child_by_field_name("name")
        if name is not None:
            return simple_name(name)
        ids = [c for c in node.children if c.type in ("identifier", "generic_name")]
        return simple_name(ids[-1]) if ids else ""
    return text(node)


def type_args(node: Node | None) -> list[str]:
    if node is None:
        return []
    for c in node.children:
        if c.type == "type_argument_list":
            return [simple_name(a) for a in c.named_children]
    return []


def decode_escape(s: str) -> str:
    if len(s) >= 2 and s[0] == "\\":
        if s[1] in _ESC:
            return _ESC[s[1]]
        if s[1] in "uUx":
            try:
                return chr(int(s[2:], 16))
            except ValueError:
                return s
    return s


def arguments(inv: Node) -> list[tuple[str | None, Node]]:
    """(name or None, expression) per argument of an invocation / object creation."""
    al = inv.child_by_field_name("arguments")
    out = []
    for a in (al.named_children if al is not None else []):
        if a.type != "argument":
            continue
        nm = a.child_by_field_name("name")
        exprs = [c for c in a.named_children if c is not nm and c.type != "comment"]
        if exprs:
            out.append((text(nm) if nm is not None else None, exprs[-1]))
    return out


def positional(args: list[tuple[str | None, Node]], i: int, name: str | None = None) -> Node | None:
    if name:
        for n, e in args:
            if n == name:
                return e
    pos = [e for n, e in args if n is None]
    return pos[i] if i < len(pos) else None


def string_value(node: Node | None) -> str | None:
    if node is None or node.type not in ("string_literal", "verbatim_string_literal", "raw_string_literal"):
        return None
    return literal_text(literal_pieces(node))


def literal_pieces(node: Node) -> list[Piece]:
    if node.type == "verbatim_string_literal":
        return [Piece(text(node)[2:-1].replace('""', '"'), line(node))]
    if node.type == "raw_string_literal":
        content = "".join(text(c) for c in node.children if c.type == "raw_string_content")
        ln = line(node)
        if "\n" in content:
            first, _, rest = content.partition("\n")
            if not first.strip():
                content, ln = rest, ln + 1
            head, _, last = content.rpartition("\n")
            if not last.strip():
                content = head
        else:
            ln = line(node)
        return [Piece(content, ln)]
    parts = []
    for c in node.children:
        if c.type in ("string_literal_content", "string_content"):
            parts.append(text(c))
        elif c.type == "escape_sequence":
            parts.append(decode_escape(text(c)))
    return [Piece("".join(parts), line(node))]


def literal_value(node: Node) -> tuple[bool, object]:
    if node.type not in LITERALS:
        return False, None
    kind = LITERALS[node.type]
    if kind is None:
        return True, None
    if kind is str:
        return True, (string_value(node) if node.type != "character_literal" else text(node)[1:-1])
    if kind is bool:
        return True, text(node) == "true"
    try:
        return True, kind(re.sub(r"[uUlLfFdDmM_]+$", "", text(node)).replace("_", ""))
    except ValueError:
        return True, text(node)


# ============================================================================================================
# pass 1: classes and entity mappings
# ============================================================================================================


@dataclass
class PropInfo:
    name: str
    type_text: str
    type_node: Node | None
    nullable: bool
    line: int
    column_attr: str | None = None
    not_mapped: bool = False
    computed: bool = False


@dataclass
class ClassInfo:
    short: str
    full: str
    source: CodeSource
    node: Node
    bases: list[str] = field(default_factory=list)
    props: list[PropInfo] = field(default_factory=list)
    table_attr: tuple[str, str | None, int] | None = None     # (name, schema, line)
    consts: dict[str, Node] = field(default_factory=dict)
    dbsets: dict[str, str] = field(default_factory=dict)         # DbSet property name → entity short name

    @property
    def id(self) -> str:
        return f"cs_class:{self.full}"

    @property
    def is_context(self) -> bool:
        return any(b.endswith("DbContext") for b in self.bases) or bool(self.dbsets)


@dataclass
class ColumnMap:
    column_id: str
    prop: str
    clr_type: str
    nullable: bool
    mapping: str
    lines: set[int]


@dataclass
class EntityMap:
    cls: ClassInfo
    rel_id: str | None
    rel_name: str
    mapping: str
    lines: set[int]
    columns: dict[str, ColumnMap] = field(default_factory=dict)     # property name → column


def _attributes(node: Node) -> list[tuple[str, list[tuple[str | None, Node]], int]]:
    out = []
    for al in node.children:
        if al.type != "attribute_list":
            continue
        for a in al.named_children:
            if a.type != "attribute":
                continue
            name = simple_name(a.child_by_field_name("name"))
            args = []
            for aal in a.children:
                if aal.type == "attribute_argument_list":
                    for arg in aal.named_children:
                        if arg.type == "attribute_argument":
                            nm = arg.child_by_field_name("name")
                            ex = [c for c in arg.named_children if c is not nm]
                            if ex:
                                args.append((text(nm) if nm is not None else None, ex[-1]))
            out.append((name.removesuffix("Attribute"), args, line(a)))
    return out


def _class_infos(src: CodeSource, root: Node) -> list[ClassInfo]:
    out: list[ClassInfo] = []

    def visit(node: Node, prefix: str) -> None:
        ns = prefix
        for c in node.children:
            if c.type == "file_scoped_namespace_declaration":
                ns = ".".join(x for x in (prefix, text(c.child_by_field_name("name"))) if x)
            elif c.type == "namespace_declaration":
                inner = ".".join(x for x in (ns, text(c.child_by_field_name("name"))) if x)
                body = c.child_by_field_name("body")
                if body is not None:
                    visit(body, inner)
            elif c.type in ("class_declaration", "record_declaration", "struct_declaration"):
                info = _class_info(src, c, ns)
                out.append(info)
                body = c.child_by_field_name("body")
                if body is not None:
                    visit(body, info.full)
            elif c.type == "declaration_list":
                visit(c, ns)

    visit(root, "")
    return out


def _class_info(src: CodeSource, node: Node, prefix: str) -> ClassInfo:
    short = text(node.child_by_field_name("name"))
    info = ClassInfo(short, f"{prefix}.{short}" if prefix else short, src, node)
    for c in node.children:
        if c.type == "base_list":
            info.bases = [simple_name(b) for b in c.named_children]
    for name, args, ln in _attributes(node):
        if name == "Table" and args:
            tname = string_value(positional(args, 0))
            schema = string_value(positional(args, 99, "Schema"))
            if tname:
                info.table_attr = (tname, schema, ln)
    body = node.child_by_field_name("body")
    for m in (body.named_children if body is not None else []):
        if m.type == "property_declaration":
            tnode = m.child_by_field_name("type")
            pname = text(m.child_by_field_name("name"))
            p = PropInfo(pname, text(tnode), tnode, tnode is not None and tnode.type == "nullable_type", line(m))
            mods = {text(x) for x in m.children if x.type == "modifier"}
            accessors = m.child_by_field_name("accessors")
            p.computed = accessors is None or "static" in mods or not any(
                text(a).startswith(("set", "init")) or "set" in text(a) or "init" in text(a)
                for a in accessors.named_children)
            for aname, aargs, _ in _attributes(m):
                if aname == "Column" and aargs:
                    p.column_attr = string_value(positional(aargs, 0)) or string_value(positional(aargs, 0, "Name"))
                elif aname == "NotMapped":
                    p.not_mapped = True
            info.props.append(p)
            if simple_name(tnode) in ("DbSet", "IDbSet"):
                targs = type_args(tnode)
                if targs:
                    info.dbsets[pname] = targs[0]
        elif m.type == "field_declaration":
            mods = {text(x) for x in m.children if x.type == "modifier"}
            if "const" in mods or {"static", "readonly"} <= mods:
                for vd in descendants(m, "variable_declarator"):
                    val = [c for c in vd.named_children if c.type != "identifier"]
                    if val:
                        info.consts[text(vd.child_by_field_name("name"))] = val[-1]
    return info


def _chain_up(start: Node) -> list[tuple[str, Node, Node]]:
    """From ``start`` up a fluent / LINQ chain: [(method name, invocation, member access), …] in call order."""
    out, cur = [], start
    while True:
        parent = cur.parent
        if parent is None or parent.type != "member_access_expression":
            break
        expr = parent.child_by_field_name("expression")
        if expr is None or expr.id != cur.id:
            break
        grand = parent.parent
        if grand is None or grand.type != "invocation_expression":
            break
        out.append((simple_name(parent.child_by_field_name("name")), grand, parent))
        cur = grand
    return out


def _lambda(node: Node | None) -> tuple[list[str], Node | None]:
    if node is None or node.type != "lambda_expression":
        return [], None
    params = node.child_by_field_name("parameters")
    names = []
    if params is not None:
        if params.type in ("implicit_parameter", "identifier"):
            names = [text(params)]
        else:
            names = [text(p.child_by_field_name("name")) for p in params.named_children if p.type == "parameter"]
    return names, node.child_by_field_name("body")


@dataclass
class _Fluent:
    table: dict[str, tuple[str, str | None, int]] = field(default_factory=dict)      # entity → (table, schema, line)
    columns: dict[tuple[str, str], tuple[str, int]] = field(default_factory=dict)    # (entity, prop) → (col, line)
    entities: set[str] = field(default_factory=set)


def _fluent_chain(fl: _Fluent, entity: str, chain: list[tuple[str, Node, Node]]) -> None:
    prop = None
    for name, inv, _ in chain:
        args = arguments(inv)
        if name == "ToTable" or name == "ToView":
            t = string_value(positional(args, 0, "name"))
            schema = string_value(positional(args, 1, "schema"))
            if t:
                fl.table[entity] = (t, schema, line(inv))
        elif name == "Property":
            params, body = _lambda(positional(args, 0))
            prop = simple_name(body) if body is not None and body.type == "member_access_expression" else (
                string_value(positional(args, 0)))
        elif name == "HasColumnName" and prop:
            col = string_value(positional(args, 0))
            if col:
                fl.columns[(entity, prop)] = (col, line(inv))


def _fluent(root: Node, fl: _Fluent) -> None:
    for inv in descendants(root, "invocation_expression"):
        fn = inv.child_by_field_name("function")
        if fn is None or fn.type != "member_access_expression":
            continue
        name_node = fn.child_by_field_name("name")
        if name_node is None or name_node.type != "generic_name" or simple_name(name_node) != "Entity":
            continue
        targs = type_args(name_node)
        if not targs:
            continue
        entity = targs[0]
        fl.entities.add(entity)
        _fluent_chain(fl, entity, _chain_up(inv))
        params, body = _lambda(positional(arguments(inv), 0))
        if params and body is not None:
            for ident in descendants(body, "identifier"):
                parent = ident.parent
                if text(ident) == params[0] and parent is not None and parent.type == "member_access_expression" \
                        and parent.child_by_field_name("expression") is not None \
                        and parent.child_by_field_name("expression").id == ident.id:
                    _fluent_chain(fl, entity, _chain_up(ident))


# ============================================================================================================
# pass 2: method bodies
# ============================================================================================================


@dataclass
class _Command:
    var: str | None
    node: Node
    pieces: list[Piece] | None = None
    text_line: int = 0
    stored_procedure: bool = False
    params: dict[str, bool] = field(default_factory=dict)      # @name → output


class _MethodScan:
    def __init__(self, sc: CSharpScanner, cls: ClassInfo, node: Node, app: AppNode) -> None:
        self.sc, self.cls, self.node, self.app = sc, cls, node, app
        self.refs: list[AppRef] = []
        self.locals: dict[str, list[tuple[int, Node, str]]] = {}
        self.commands: dict[str, _Command] = {}
        self.procs: list[str] = []
        self.handled: set[int] = set()
        for vd in descendants(node, "variable_declarator"):
            val = [c for c in vd.named_children if c.type not in ("identifier", "comment")]
            if val:
                self.locals.setdefault(text(vd.child_by_field_name("name")), []).append((line(vd), val[-1], "="))
        for asg in descendants(node, "assignment_expression"):
            left = asg.child_by_field_name("left")
            op = asg.child_by_field_name("operator")
            if left is not None and left.type == "identifier":
                self.locals.setdefault(text(left), []).append(
                    (line(asg), asg.child_by_field_name("right"), text(op) if op is not None else "="))

    # ------------------------------------------------------------------ strings
    def pieces(self, node: Node | None, depth: int = 0) -> list[Piece]:
        if node is None:
            return []
        t = node.type
        if depth > 8:
            return [Piece(None, line(node), text(node)[:60])]
        if t in ("string_literal", "verbatim_string_literal", "raw_string_literal"):
            return literal_pieces(node)
        if t == "interpolated_string_expression":
            start = next((text(c) for c in node.children if c.type == "interpolation_start"), "$")
            verbatim, raw = "@" in start, start.count('"') >= 3 or any(
                c.type == "raw_string_start" for c in node.children)
            out = []
            for c in node.children:
                if c.type in ("string_content", "string_literal_content", "raw_string_content"):
                    s = text(c)
                    if verbatim:
                        s = s.replace('""', '"')
                    if not raw:
                        s = s.replace("{{", "{").replace("}}", "}")
                    out.append(Piece(s, line(c)))
                elif c.type == "escape_sequence":
                    out.append(Piece(decode_escape(text(c)), line(c)))
                elif c.type == "interpolation":
                    inner = [x for x in c.named_children if x.type != "interpolation_brace"]
                    out.append(Piece(None, line(c), text(inner[0]) if inner else text(c)))
            return out
        if t == "binary_expression" and text(node.child_by_field_name("operator")) == "+":
            return self.pieces(node.child_by_field_name("left"), depth + 1) + \
                self.pieces(node.child_by_field_name("right"), depth + 1)
        if t == "parenthesized_expression" and node.named_children:
            return self.pieces(node.named_children[0], depth + 1)
        if t == "identifier":
            name = text(node)
            defs = [d for d in self.locals.get(name, []) if d[0] <= line(node) and d[1] is not None]
            if defs:
                base = [d for d in defs if d[2] == "="]
                start = base[-1] if base else defs[0]
                out = self.pieces(start[1], depth + 1)
                for d in defs:
                    if d[2] == "+=" and d[0] >= start[0] and d is not start:
                        out += self.pieces(d[1], depth + 1)
                return out
            const = self.cls.consts.get(name) or self.sc.consts.get(name)
            if const is not None:
                return self.pieces(const, depth + 1)
        if t == "member_access_expression":
            const = self.sc.consts.get(f"{simple_name(node.child_by_field_name('expression'))}."
                                       f"{simple_name(node.child_by_field_name('name'))}")
            if const is not None:
                return self.pieces(const, depth + 1)
        return [Piece(None, line(node), text(node)[:60])]

    # ------------------------------------------------------------------ helpers
    def ref(self, kind: str, source: str, conf: str, api: str, lines: set[int], node: Node | None = None,
            stmt_kind: str = "orm_query", **attrs) -> None:
        self.refs.append(AppRef(kind, source, self.app.id, conf, api, set(lines), attrs))
        if node is not None:
            self.statement(node, stmt_kind, {source}, api)

    def statement(self, node: Node, kind: str, refs: set[str], api: str) -> None:
        cur = node
        while cur.parent is not None and not (cur.type.endswith("_statement") or cur.type == "arrow_expression_clause"):
            if cur.parent.id == self.node.id:
                break
            cur = cur.parent
        self.app.statements.append(CodeStatement(line(cur), end_line(cur), kind, set(refs), api))

    def query(self, pieces: list[Piece], api: str, node: Node, styles: tuple[str, ...] = (),
              entity: EntityMap | None = None) -> EmbeddedQuery | None:
        if not any(not p.is_hole for p in pieces):
            self.app.flags |= {"needs_review", "dynamic_sql"}
            self.app.unresolved(f"<dynamic SQL: {text(node)[:60]}>")
            return None
        q = analyze_embedded(self.sc.linker.analyzer, pieces, api=api, styles=styles)
        if q is None:
            return None
        self.app.queries.append(q)
        self.app.flags |= q.flags & {"needs_review", "dynamic_unresolved"}
        for u in q.unresolved:
            self.app.unresolved(u)
        refs = query_refs(q, self.app.id)
        if entity is not None:
            for r in refs:
                r.attrs["via_entity"] = entity.cls.short
            if q.select_star:
                self.app.flags.add("select_star_entity")
                for r in refs:
                    if r.kind == "app_reads":
                        r.attrs["select_star_entity"] = True
        self.refs += refs
        self.app.comparisons += q.comparisons
        self.app.statements.append(CodeStatement(q.line, q.end_line, "sql", {r.source for r in refs}, api))
        self.procs += [r.source for r in refs if r.kind == "app_calls_proc"]
        return q

    def proc_call(self, name: str, api: str, node: Node, params: dict[str, bool], positional_args: int | None) -> None:
        pid, canon = self.sc.linker.proc(name)
        if pid is None:
            self.app.unresolved(canon)
            return
        self.procs.append(pid)
        self.ref("app_calls_proc", pid, "orm", api, {line(node)}, node, "proc_call",
                 param_bindings={p for p in params}, positional_args=positional_args,
                 output_params={p for p, out in params.items() if out})

    def entity_of(self, node: Node | None) -> EntityMap | None:
        """The DbSet entity at the root of a receiver chain (``_db.Customers.FromSql…``)."""
        while node is not None:
            if node.type == "member_access_expression":
                e = self.sc.entity_by_dbset(simple_name(node.child_by_field_name("name")))
                if e is not None:
                    return e
                node = node.child_by_field_name("expression")
            elif node.type == "invocation_expression":
                fn = node.child_by_field_name("function")
                if fn is not None and simple_name(fn) == "Set" and type_args(
                        fn.child_by_field_name("name") if fn.type == "member_access_expression" else fn):
                    return self.sc.entity_by_class(type_args(
                        fn.child_by_field_name("name") if fn.type == "member_access_expression" else fn)[0])
                node = fn
            else:
                return None
        return None

    # ------------------------------------------------------------------ scan
    def run(self) -> None:
        self.linq()
        for oc in descendants(self.node, "object_creation_expression"):
            if simple_name(oc.child_by_field_name("type")) in COMMAND_TYPES:
                self.command(oc)
        for inv in descendants(self.node, "invocation_expression"):
            self.invocation(inv)
        for asg in descendants(self.node, "assignment_expression"):
            self.command_assignment(asg)
        for cmd in self.commands.values():
            self.finish_command(cmd)
        self.readers()

    def linq(self) -> None:
        for ma in descendants(self.node, "member_access_expression"):
            e = self.sc.entity_by_dbset(simple_name(ma.child_by_field_name("name")))
            if e is None or (ma.parent is not None and ma.parent.type == "member_access_expression"
                             and ma.parent.child_by_field_name("expression") is not None
                             and ma.parent.child_by_field_name("expression").id != ma.id):
                continue
            if ma.parent is not None and ma.parent.type == "from_clause":
                continue
            self.linq_chain(e, ma)
        for gen in descendants(self.node, "invocation_expression"):
            fn = gen.child_by_field_name("function")
            gname = fn.child_by_field_name("name") if fn is not None and fn.type == "member_access_expression" else fn
            if gname is not None and gname.type == "generic_name" and simple_name(gname) == "Set" and type_args(gname):
                e = self.sc.entity_by_class(type_args(gname)[0])
                if e is not None:
                    self.linq_chain(e, gen)
        for qe in descendants(self.node, "query_expression"):
            self.query_syntax(qe)

    def linq_chain(self, e: EntityMap, access: Node) -> None:
        chain = _chain_up(access)
        names = [n for n, _, _ in chain]
        base = {n.removesuffix("Async") for n in names}
        self.app.framework_tags.add("ef_core")
        api = "linq"
        if base & {n for n in EF_SQL_APIS}:
            return
        ops = {WRITE_OPS[n] for n in base if n in WRITE_OPS}
        for name, inv, _ in chain:
            for _, arg in arguments(inv):
                self.lambda_reads(e, arg)
        if ops:
            for op in sorted(ops):
                if e.rel_id:
                    self.ref("app_writes", e.rel_id, "orm", api, {line(access)}, access, "orm_write",
                             op={op}, via_entity=e.cls.short)
                if op != "delete":
                    for c in e.columns.values():
                        self.ref("app_writes", c.column_id, "orm", api, {line(access)}, op={op},
                                 via_entity=e.cls.short, property=c.prop)
            return
        whole = not (base & NON_MATERIALIZING)
        self.entity_read(e, access, whole, api)

    def entity_read(self, e: EntityMap, node: Node, whole: bool, api: str) -> None:
        if e.rel_id:
            self.ref("app_reads", e.rel_id, "orm", api, {line(node)}, node, "orm_query", via_entity=e.cls.short,
                     whole_entity=whole)
        if whole:
            for c in e.columns.values():
                self.ref("app_reads", c.column_id, "orm", api, {line(node)}, via_entity=e.cls.short,
                         whole_entity=True, property=c.prop)

    def lambda_reads(self, e: EntityMap, arg: Node) -> None:
        params, body = _lambda(arg)
        if not params or body is None:
            return
        self.bound_reads(e, params[0], body)

    def bound_reads(self, e: EntityMap, var: str, scope: Node) -> None:
        for ma in descendants(scope, "member_access_expression"):
            ex = ma.child_by_field_name("expression")
            if ex is None or ex.type != "identifier" or text(ex) != var:
                continue
            prop = simple_name(ma.child_by_field_name("name"))
            c = e.columns.get(prop)
            if c is None:
                continue
            self.ref("app_reads", c.column_id, "orm", "linq", {line(ma)}, ma, "orm_query", via_entity=e.cls.short,
                     property=prop)
            parent = ma.parent
            if parent is not None and parent.type == "binary_expression":
                op = text(parent.child_by_field_name("operator"))
                other = parent.child_by_field_name("right") if parent.child_by_field_name("left").id == ma.id \
                    else parent.child_by_field_name("left")
                ok, value = literal_value(other) if other is not None else (False, None)
                if op in _CMP and ok:
                    self.app.comparisons.append(Comparison(
                        self.sc.linker.column_operand(c.column_id, text(ma)), literal_operand(value, text(other)),
                        _CMP[op], "where", line(parent)))

    def query_syntax(self, qe: Node) -> None:
        for fc in [c for c in qe.children if c.type == "from_clause"]:
            var = text(fc.child_by_field_name("name"))
            src = [c for c in fc.named_children if c.type in ("member_access_expression", "invocation_expression")]
            e = self.entity_of(src[-1]) if src else None
            if e is None:
                continue
            self.app.framework_tags.add("ef_core")
            self.bound_reads(e, var, qe)
            sel = [c for c in walk(qe) if c.type == "select_clause"]
            whole = bool(sel) and any(x.type == "identifier" and text(x) == var for x in sel[0].named_children)
            self.entity_read(e, fc, whole, "linq")

    def invocation(self, inv: Node) -> None:
        fn = inv.child_by_field_name("function")
        if fn is None:
            return
        name = simple_name(fn.child_by_field_name("name") if fn.type == "member_access_expression" else fn)
        receiver = fn.child_by_field_name("expression") if fn.type == "member_access_expression" else None
        args = arguments(inv)
        base = name.removesuffix("Async")
        if name in EF_SQL_APIS:
            self.app.framework_tags.add("ef_core")
            sql = positional(args, 0, "sql")
            styles = ("dotnet",) if name.endswith(("Raw", "RawAsync")) else ()
            self.query(self.pieces(sql), name, inv, styles, self.entity_of(receiver))
        elif base in DAPPER_APIS and args:
            sql = positional(args, 0, "sql")
            if sql is None:
                return
            pieces = self.pieces(sql)
            if not any(not p.is_hole for p in pieces):
                return
            self.app.framework_tags.add("dapper")
            ct = positional(args, 99, "commandType")
            param = positional(args, 1, "param")
            if ct is not None and "StoredProcedure" in text(ct):
                self.proc_call(literal_text(pieces) or "", name, inv, self.dapper_params(param), None)
            else:
                self.query(pieces, name, inv)
        elif name == "CreateCommand" and inv.parent is not None and inv.parent.type == "variable_declarator":
            self.app.framework_tags.add("ado_net")
            var = text(inv.parent.child_by_field_name("name"))
            self.commands.setdefault(var, _Command(var, inv))
        elif name in ("Add", "AddWithValue") and receiver is not None and receiver.type == "member_access_expression" \
                and simple_name(receiver.child_by_field_name("name")) == "Parameters":
            cmd = self.command_for(simple_name(receiver.child_by_field_name("expression")))
            if cmd is not None:
                pname, out = self.parameter(positional(args, 0))
                if pname:
                    out = out or self.direction_after(inv)
                    cmd.params[pname] = cmd.params.get(pname, False) or out

    def command_for(self, var: str) -> _Command | None:
        if var in self.commands:
            return self.commands[var]
        return next(iter(self.commands.values())) if len(self.commands) == 1 else None

    def command(self, oc: Node) -> None:
        self.app.framework_tags.add("ado_net")
        parent = oc.parent
        var = None
        if parent is not None and parent.type == "variable_declarator":
            var = text(parent.child_by_field_name("name"))
        elif parent is not None and parent.type == "assignment_expression":
            var = simple_name(parent.child_by_field_name("left"))
        cmd = _Command(var, oc)
        args = arguments(oc)
        sql = positional(args, 0, "cmdText")
        if sql is not None:
            cmd.pieces, cmd.text_line = self.pieces(sql), line(sql)
        init = oc.child_by_field_name("initializer")
        for asg in descendants(init, "assignment_expression") if init is not None else []:
            self.apply_command_property(cmd, asg)
        self.commands[var or f"#{oc.id}"] = cmd

    def apply_command_property(self, cmd: _Command, asg: Node) -> None:
        prop = simple_name(asg.child_by_field_name("left"))
        right = asg.child_by_field_name("right")
        if prop == "CommandType" and "StoredProcedure" in text(right):
            cmd.stored_procedure = True
        elif prop == "CommandText":
            cmd.pieces, cmd.text_line = self.pieces(right), line(right)

    def command_assignment(self, asg: Node) -> None:
        left = asg.child_by_field_name("left")
        if left is None or left.type != "member_access_expression":
            return
        prop = simple_name(left.child_by_field_name("name"))
        target = left.child_by_field_name("expression")
        if prop in ("CommandType", "CommandText") and target is not None and target.type == "identifier":
            cmd = self.commands.get(text(target))
            if cmd is not None:
                self.apply_command_property(cmd, asg)

    def parameter(self, node: Node | None) -> tuple[str | None, bool]:
        if node is None:
            return None, False
        s = string_value(node)
        if s is not None:
            return self.param_name(s), False
        if node.type == "identifier":
            defs = self.locals.get(text(node), [])
            if defs:
                name, out = self.parameter(defs[0][1])
                return name, out or self.direction_assigned(text(node))
        if node.type == "object_creation_expression" and simple_name(node.child_by_field_name("type")) in PARAMETER_TYPES:
            pargs = arguments(node)
            name = string_value(positional(pargs, 0, "parameterName"))
            return (self.param_name(name) if name else None), "ParameterDirection.Output" in text(node) or \
                "ParameterDirection.InputOutput" in text(node)
        return None, False

    def direction_assigned(self, var: str) -> bool:
        for asg in descendants(self.node, "assignment_expression"):
            left = asg.child_by_field_name("left")
            if left is not None and left.type == "member_access_expression" and \
                    simple_name(left.child_by_field_name("name")) == "Direction" and \
                    text(left.child_by_field_name("expression")) == var and "Output" in text(asg):
                return True
        return False

    @staticmethod
    def direction_after(inv: Node) -> bool:
        parent = inv.parent
        return parent is not None and parent.type == "member_access_expression" and \
            simple_name(parent.child_by_field_name("name")) == "Direction" and parent.parent is not None and \
            "Output" in text(parent.parent)

    @staticmethod
    def param_name(s: str) -> str:
        s = s.strip()
        return (s if s.startswith("@") else "@" + s).lower()

    def anonymous_members(self, node: Node) -> list[str]:
        groups, cur = [], []
        for c in node.children:
            if c.type in ("new", "{"):
                continue
            if c.type in (",", "}"):
                if cur:
                    groups.append(cur)
                cur = []
            else:
                cur.append(c)
        names = []
        for g in groups:
            eq = next((i for i, c in enumerate(g) if c.type == "="), None)
            if eq is not None and eq > 0:
                names.append(text(g[eq - 1]))
            elif g:
                names.append(simple_name(g[-1]))
        return [self.param_name(n) for n in names if n]

    def dapper_params(self, node: Node | None) -> dict[str, bool]:
        if node is None:
            return {}
        if node.type == "anonymous_object_creation_expression":
            return dict.fromkeys(self.anonymous_members(node), False)
        if node.type == "identifier":
            var = text(node)
            out: dict[str, bool] = {}
            for d in self.locals.get(var, []):
                if d[1] is not None and d[1].type == "anonymous_object_creation_expression":
                    out.update(dict.fromkeys(self.anonymous_members(d[1]), False))
                elif d[1] is not None and d[1].type == "object_creation_expression":
                    for _, a in arguments(d[1]):
                        out.update(self.dapper_params(a))
            for inv in descendants(self.node, "invocation_expression"):
                fn = inv.child_by_field_name("function")
                if fn is not None and fn.type == "member_access_expression" and \
                        text(fn.child_by_field_name("expression")) == var and \
                        simple_name(fn.child_by_field_name("name")) in ("Add", "AddDynamicParams"):
                    args = arguments(inv)
                    first = positional(args, 0, "name")
                    s = string_value(first)
                    if s is not None:
                        out[self.param_name(s)] = "ParameterDirection.Output" in text(inv) or \
                            "ParameterDirection.InputOutput" in text(inv)
                    elif first is not None:
                        out.update(self.dapper_params(first))
            return out
        if node.type == "object_creation_expression":
            out = {}
            for _, a in arguments(node):
                out.update(self.dapper_params(a))
            return out
        return {}

    def finish_command(self, cmd: _Command) -> None:
        if cmd.pieces is None:
            return
        if cmd.stored_procedure:
            self.proc_call(literal_text(cmd.pieces) or "", "SqlCommand", cmd.node, cmd.params, None)
        else:
            self.query(cmd.pieces, "SqlCommand", cmd.node)

    def readers(self) -> None:
        cols: dict[str, str] = {}
        for pid in self.procs:
            for name, oid in self.sc.linker.rs_columns.get(pid, {}).items():
                cols.setdefault(name, oid)
        if not cols:
            return
        found: list[tuple[str, Node]] = []
        for ea in descendants(self.node, "element_access_expression"):
            sub = ea.child_by_field_name("subscript")
            args = [a for a in (sub.named_children if sub is not None else []) if a.type == "argument"]
            if len(args) == 1 and args[0].named_children:
                s = string_value(args[0].named_children[-1])
                if s:
                    found.append((s, ea))
        for inv in descendants(self.node, "invocation_expression"):
            fn = inv.child_by_field_name("function")
            if fn is None or fn.type != "member_access_expression":
                continue
            mname = simple_name(fn.child_by_field_name("name"))
            if mname.startswith("Get") and mname not in ("Get", "GetValue"):
                args = arguments(inv)
                s = string_value(positional(args, 0)) if len(args) == 1 else None
                if s:
                    found.append((s, inv))
        for name, node in found:
            oid = cols.get(name.lower())
            if oid is None:
                continue
            cast = node.parent if node.parent is not None and node.parent.type == "cast_expression" else None
            self.app.framework_tags.add("ado_net")
            self.ref("app_reads", oid, "heuristic", "reader", {line(node)}, node, "row_access", column=name,
                     clr_type=text(cast.child_by_field_name("type")) if cast is not None else None)


# ============================================================================================================
# scanner
# ============================================================================================================


class CSharpScanner:
    def __init__(self, linker: CatalogLinker) -> None:
        self.linker = linker
        self.parser = parser()
        self.classes: list[ClassInfo] = []
        self.consts: dict[str, Node] = {}
        self.entities: dict[str, EntityMap] = {}                # class short name → mapping
        self.dbsets: dict[str, str] = {}                        # DbSet property name → class short name
        self.trees: list = []
        self.missing: dict[str, list[str]] = {}                # class short name → unresolved column refs

    def entity_by_dbset(self, prop: str) -> EntityMap | None:
        cls = self.dbsets.get(prop)
        return self.entities.get(cls) if cls else None

    def entity_by_class(self, short: str) -> EntityMap | None:
        return self.entities.get(short)

    def scan(self, sources: list[CodeSource], model: AppModel) -> None:
        fluent = _Fluent()
        for src in sources:
            tree = self.parser.parse(src.text.encode("utf-8"))
            self.trees.append(tree)
            if tree.root_node.has_error:
                model.warnings.append(f"{src.rel}: C# syntax errors; results may be incomplete")
            infos = _class_infos(src, tree.root_node)
            self.classes += infos
            _fluent(tree.root_node, fluent)
        for c in self.classes:
            for k, v in c.consts.items():
                self.consts.setdefault(k, v)
                self.consts[f"{c.short}.{k}"] = v
            for prop, ent in c.dbsets.items():
                self.dbsets[prop] = ent
        by_short = {c.short: c for c in self.classes}
        mapped = {c.short for c in self.classes if c.table_attr} | set(self.dbsets.values()) | fluent.entities
        for short in sorted(mapped):
            cls = by_short.get(short)
            if cls is not None:
                self.entities[short] = self.entity_map(cls, fluent, model)
        seen: dict[str, int] = {}
        for cls in self.classes:
            self.scan_class(cls, model, seen)

    def entity_map(self, cls: ClassInfo, fl: _Fluent, model: AppModel) -> EntityMap:
        explicit = cls.table_attr or fl.table.get(cls.short)
        if explicit is not None:
            name, schema, ln = explicit
            rel_id, canon = self.linker.relation(name, schema)
            e = EntityMap(cls, rel_id, canon, "attribute" if cls.table_attr else "fluent", {ln})
        else:
            dbset = next((p for p, ent in self.dbsets.items() if ent == cls.short), None)
            rel_id, canon = None, cls.short
            for cand in [x for x in (dbset, cls.short) if x]:
                rel_id, canon = self.linker.relation(cand)
                if rel_id:
                    break
            e = EntityMap(cls, rel_id, canon, "convention", {line(cls.node)})
        entity_names = {c.short for c in self.classes if c.table_attr} | set(self.dbsets.values()) | fl.entities
        for p in cls.props:
            if p.not_mapped or p.computed or simple_name(p.type_node) in entity_names | COLLECTIONS:
                continue
            fluent_col = fl.columns.get((cls.short, p.name))
            if p.column_attr:
                col, mapping, lines = p.column_attr, "attribute", {p.line}
            elif fluent_col:
                col, mapping, lines = fluent_col[0], "fluent", {fluent_col[1], p.line}
            else:
                col, mapping, lines = p.name, "convention", {p.line}
            cid = self.linker.column(e.rel_id, col) if e.rel_id else None
            if cid is None:
                if mapping != "convention" and e.rel_id:      # explicit mapping to a column the catalog lacks
                    model.warnings.append(f"{cls.source.rel}: {cls.short}.{p.name} maps missing column {col}")
                    self.missing.setdefault(cls.short, []).append(f"{e.rel_name}.{col.lower()}")
                continue
            e.columns[p.name] = ColumnMap(cid, p.name, p.type_text, p.nullable, mapping, lines)
        return e

    def scan_class(self, cls: ClassInfo, model: AppModel, seen: dict[str, int]) -> None:
        entity = self.entities.get(cls.short)
        cnode = AppNode(cls.id, "cs_class", "csharp", cls.short, cls.source.rel, line(cls.node), end_line(cls.node),
                        signature=_signature(cls.node), definition=text(cls.node))
        if entity is not None:
            cnode.class_role = "entity"
            cnode.framework_tags.add("ef_core")
            if entity.rel_id is None:
                cnode.unresolved(entity.rel_name)
            for ref in self.missing.get(cls.short, []):
                cnode.unresolved(ref)
            if entity.rel_id:
                model.add_ref(AppRef("app_maps_entity", entity.rel_id, cls.id, "orm", "mapping", set(entity.lines),
                                     {"mapping": entity.mapping, "entity": cls.short}))
            for c in entity.columns.values():
                model.add_ref(AppRef("app_maps_entity", c.column_id, cls.id, "orm", "mapping", set(c.lines),
                                     {"property": c.prop, "clr_type": c.clr_type, "nullable": c.nullable,
                                      "mapping": c.mapping}))
                cnode.statements.append(CodeStatement(min(c.lines), max(c.lines), "mapping", {c.column_id}, "mapping"))
        elif cls.is_context:
            cnode.class_role = "context"
            cnode.framework_tags.add("ef_core")
        methods: list[AppNode] = []
        body = cls.node.child_by_field_name("body")
        counts: dict[str, int] = {}
        for m in (body.named_children if body is not None else []):
            if m.type not in ("method_declaration", "constructor_declaration"):
                continue
            name = text(m.child_by_field_name("name"))
            counts[name] = counts.get(name, 0) + 1
            mid = f"cs_method:{cls.full}.{name}" + (f"#{counts[name]}" if counts[name] > 1 else "")
            node = AppNode(mid, "cs_method", "csharp", name, cls.source.rel, line(m), end_line(m),
                           signature=_signature(m), parent=cls.id, definition=text(m))
            scan = _MethodScan(self, cls, m, node)
            scan.run()
            if scan.refs or node.unresolved_refs or node.flags:
                for r in scan.refs:
                    model.add_ref(r)
                methods.append(node)
        if methods and cnode.class_role is None:
            cnode.class_role = "repository"
        if cnode.class_role is None:
            return
        for mnode in methods:
            cnode.framework_tags |= mnode.framework_tags
        model.add_node(cnode)
        for mnode in methods:
            model.add_node(mnode)


def _signature(node: Node) -> str:
    body = node.child_by_field_name("body")
    end = body.start_byte if body is not None else node.end_byte
    sig = node.text[: end - node.start_byte].decode("utf-8")
    lines = [ln for ln in sig.splitlines() if not ln.strip().startswith("[")] or sig.splitlines()
    return re.sub(r"\s+", " ", " ".join(lines)).strip().removesuffix("=>").strip()


def scan_csharp(sources: list[CodeSource], linker: CatalogLinker, model: AppModel) -> CSharpScanner:
    sc = CSharpScanner(linker)
    sc.scan(sources, model)
    return sc


__all__ = ["LANGUAGE", "CSharpScanner", "parser", "scan_csharp"]
