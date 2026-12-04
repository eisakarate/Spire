"""Local relations and scalar variables (PLAN.md §3.5).

- ``#temp`` / ``@tbl`` / ``@Result``: program-scoped ``LocalRelation``s (``symbols.py``), keyed
  ``__local__.<program>.<name>`` so the same name in two procs never collides. Their columns accumulate
  ``derives`` as rows are written (transitive lineage through staging tables).
- **Inherited temps**: a ``#t`` that proc B uses but doesn't create resolves through callers that create
  ``#t`` and ``EXEC`` B (second analysis pass in ``Analyzer``).
- **``##global``** temps can link procs across sessions: one shared entity ``temp:##name`` with column refs
  ``temp:##name.<col>``; columns come from the first creating statement.
- **Scalar variables**: ``DECLARE @v T = expr``, ``SET @v = expr`` / ``+=``, ``SELECT @v = col``,
  ``UPDATE … SET @v = …`` keep the declared type, the refs the value derives from (flow-insensitive union)
  and, for strings, the fragments used to assemble dynamic SQL.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from spire.sql.symbols import ColumnBinding, LocalColumn, ProgramContext, VarSymbol


def declare(ctx: ProgramContext, name: str, data_type: str | None, line: int | None,
            derives: set[str] | None = None, fragments: list | None = None) -> VarSymbol:
    v = VarSymbol(name.lower(), data_type, "local", set(derives or ()), fragments, line)
    ctx.variables[v.name] = v
    return v


def assign(ctx: ProgramContext, name: str, derives: set[str], fragments: list | None, *, compound: bool,
           line: int | None) -> VarSymbol:
    v = ctx.variables.get(name.lower())
    if v is None:   # undeclared (e.g. SET inside dynamic SQL): create on the fly
        v = declare(ctx, name, None, line)
    v.derives |= derives
    if fragments is not None:
        if compound and v.fragments is not None:
            v.fragments = v.fragments + fragments
        elif compound:
            v.fragments = [None] + fragments
        else:
            v.fragments = fragments
    elif not compound:
        v.fragments = None   # assigned something that isn't a string expression
    return v


@dataclass
class GlobalTemp:
    name: str                           # '##shared'
    columns: dict[str, LocalColumn] = field(default_factory=dict)
    created_by: str | None = None       # program id of the first creator

    @property
    def id(self) -> str:
        return f"temp:{self.name}"

    def column_id(self, col: str) -> str:
        return f"temp:{self.name}.{col}"

    def binding_columns(self) -> dict[str, ColumnBinding]:
        return {c.name: ColumnBinding(frozenset({self.column_id(c.name)}), "direct", c.data_type)
                for c in self.columns.values()}


class GlobalTempRegistry:
    def __init__(self) -> None:
        self.temps: dict[str, GlobalTemp] = {}

    def define(self, name: str, cols: list[tuple[str, str | None]], creator: str) -> GlobalTemp:
        g = self.temps.get(name)
        if g is None:
            g = GlobalTemp(name, created_by=creator)
            for i, (c, t) in enumerate(cols, 1):
                g.columns[c] = LocalColumn(c, i, t)
            self.temps[name] = g
        return g

    def get(self, name: str) -> GlobalTemp | None:
        return self.temps.get(name)
