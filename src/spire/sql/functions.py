"""User-defined functions (PLAN.md §3.3).

Inline and multi-statement TVFs are handled as sources in ``lineage.py`` (their output columns are
``ocol:`` nodes; ``@Result`` is a local relation). This module covers **scalar UDF call sites**:

- inside program bodies (SELECT lists, WHERE / JOIN, SET right-hand sides, …) — ``find_udf_calls``;
- in catalog expressions: computed columns, CHECK and DEFAULT constraints — ``catalog_expression_links``,
  which also returns the ``computes`` refs (column → computed column).

A call site is a 2-part (or 3-part, local) ``schema.fn(…)`` that resolves to a catalog scalar function.
Built-ins (``ISNULL``, ``CONCAT``, ``SYSUTCDATETIME`` …) are single-part and never match.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import sqlglot
from sqlglot import exp
from sqlglot.errors import ErrorLevel

from spire.sql.catalog import Catalog
from spire.sql.identifiers import column_id, from_parts


@dataclass
class ArgBinding:
    param: str | None                   # callee parameter name ('@customerid'); None if beyond its signature
    kind: str                           # literal | variable | default | column | expression
    value: str | None = None            # literal / expression text
    var: str | None = None              # variable name for kind=variable
    derives: set[str] = field(default_factory=set)
    arg_type: str | None = None
    param_type: str | None = None
    output: bool = False


@dataclass
class UdfCall:
    func_id: str
    clause: str
    line: int | None
    args: list[ArgBinding] = field(default_factory=list)


def udf_callee(node: exp.Expression, catalog: Catalog):
    """``Dot(dbo, Anonymous(fn, args))`` → (ProgramInfo, Anonymous) for a catalog scalar UDF, else None."""
    if not isinstance(node, exp.Dot) or not isinstance(node.expression, exp.Anonymous):
        return None
    fn = node.expression
    parts: list[str] = []
    cur: exp.Expression = node.this          # dbo, or Dot(db, dbo) for 3-part names
    while isinstance(cur, exp.Dot):
        parts.insert(0, cur.expression.name)
        cur = cur.this
    parts.insert(0, cur.name)
    if not all(parts):
        return None
    try:
        name = from_parts([*parts, fn.name])
    except ValueError:
        return None
    res = catalog.resolve(name)
    if res.kind == "func" and getattr(res.info, "func_type", None) == "scalar":
        return res.info, fn
    return None


def literal_type(node: exp.Expression) -> str | None:
    if isinstance(node, exp.Neg):
        node = node.this
    if isinstance(node, exp.National):
        return "nvarchar"
    if isinstance(node, exp.Literal):
        if node.is_string:
            return "varchar"
        return "decimal" if "." in node.this else "int"
    if isinstance(node, exp.Null):
        return "null"
    return None


def _expression_links(expr_sql: str, table, catalog: Catalog) -> tuple[set[str], list[UdfCall]]:
    try:
        tree = sqlglot.parse_one(f"SELECT {expr_sql}", read="tsql", error_level=ErrorLevel.IGNORE)
    except Exception:   # noqa: BLE001
        return set(), []
    refs = {column_id(table.name, c.name) for c in tree.find_all(exp.Column) if c.name.lower() in table.columns}
    calls = []
    for d in tree.find_all(exp.Dot):
        hit = udf_callee(d, catalog)
        if hit is None:
            continue
        func, fn = hit
        args = []
        for i, a in enumerate(fn.expressions):
            p = func.params[i] if i < len(func.params) else None
            cols = {column_id(table.name, c.name) for c in a.find_all(exp.Column) if c.name.lower() in table.columns}
            args.append(ArgBinding(p.name if p else None, "column" if cols else "expression", a.sql(dialect="tsql"),
                                   derives=cols, param_type=p.data_type if p else None))
        calls.append(UdfCall(func.id, "", None, args))
    return refs, calls


@dataclass
class CatalogLink:
    consumer: str                       # column:… (computed) or constraint:…
    clause: str                         # computed | check | default
    computes: set[str] = field(default_factory=set)   # column refs used by the expression
    invokes: list[UdfCall] = field(default_factory=list)


def catalog_expression_links(catalog: Catalog) -> list[CatalogLink]:
    out: list[CatalogLink] = []
    for t in catalog.tables.values():
        for c in t.columns.values():
            if c.is_computed and c.computed_expr:
                refs, calls = _expression_links(c.computed_expr, t, catalog)
                for call in calls:
                    call.clause, call.line = "computed", c.line
                out.append(CatalogLink(column_id(t.name, c.name), "computed", refs, calls))
    for k in catalog.constraints.values():
        if k.kind in ("CHECK", "DEFAULT") and k.expression:
            t = catalog.table(k.table)
            if t is None:
                continue
            refs, calls = _expression_links(k.expression, t, catalog)
            clause = k.kind.lower()
            for call in calls:
                call.clause, call.line = clause, k.line
            if calls:
                out.append(CatalogLink(k.id, clause, refs, calls))
    return out


__all__ = ["ArgBinding", "CatalogLink", "UdfCall", "catalog_expression_links", "literal_type",
           "udf_callee"]
