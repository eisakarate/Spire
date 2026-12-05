"""Scoped symbol table (PLAN.md §3.2).

Resolution never creates nodes: every binding is a set of canonical refs (``column:…`` / ``ocol:…``) taken
from the pass-1 catalog or from program output columns. Aliases, CTE names, derived tables and local
relations (``#t`` / ``@t`` / ``@Result``) are scope-only and are never node ids.

``ProgramContext``  one per program body (or inline analysis): local relations, trigger parent table.
``QueryScope``      one per SELECT / CTE / derived table / subquery / APPLY body / DML statement; ``parent``
                    is the enclosing scope (correlation; the right side of APPLY sees the left side).
``Source``          what an alias in FROM / JOIN / APPLY / DML target stands for.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from spire.sql.identifiers import ObjectName


@dataclass(frozen=True)
class ColumnBinding:
    refs: frozenset[str]                # canonical refs the column's value derives from
    transform: str = "direct"           # direct | expression | aggregate | literal
    data_type: str | None = None
    local_key: str | None = None        # set for columns of local relations


@dataclass
class Source:
    kind: str                           # table | view | tvf | cte | derived | local | pseudo | external | unknown
    alias: str                          # lower-case exposed name
    columns: dict[str, ColumnBinding] | None   # None = opaque: columns can't be checked (external/unknown)
    object_id: str | None = None        # table:/view:/func: node id (object-level read)
    name: ObjectName | None = None      # catalog object behind the source, for `dbo.Orders.Status` qualifiers
    explicit_alias: bool = False
    via: frozenset[str] = frozenset()   # e.g. {"synonym"}, {"local"}, {"view"}
    synonym_id: str | None = None
    local_key: str | None = None
    label: str = ""                     # what was written, for messages (e.g. "remotedb.dbo.orders")


@dataclass
class LocalColumn:
    name: str
    ordinal: int
    data_type: str | None = None
    derives: set[str] = field(default_factory=set)


@dataclass
class LocalRelation:
    key: str                            # __local__.<program>.<name>
    name: str                           # '#temporders' / '@processed' / '@result'
    kind: str                           # temp | global_temp | table_var | return_table
    columns: dict[str, LocalColumn] = field(default_factory=dict)
    line: int | None = None
    inferred: bool = False              # SELECT … INTO: column types follow the source (not declared)

    def binding_columns(self) -> dict[str, ColumnBinding]:
        return {c.name: ColumnBinding(frozenset(c.derives), "direct", c.data_type, f"{self.key}.{c.name}")
                for c in self.columns.values()}


@dataclass
class VarSymbol:
    """A scalar variable or parameter (§3.5): declared type plus the refs its value derives from."""

    name: str                           # '@status'
    data_type: str | None = None
    direction: str = "local"            # local | in | out (parameters)
    derives: set[str] = field(default_factory=set)
    fragments: list[str | None] | None = None   # string assembly for dynamic SQL (None part = unknown)
    line: int | None = None


@dataclass
class ProgramContext:
    program: ObjectName
    locals: dict[str, LocalRelation] = field(default_factory=dict)   # by lower name ('#t', '@t')
    trigger_parent: ObjectName | None = None
    variables: dict[str, VarSymbol] = field(default_factory=dict)    # by lower name ('@x')
    inherited: dict[str, LocalRelation] = field(default_factory=dict)  # #temps created by a caller
    missing_locals: set[str] = field(default_factory=set)            # used but neither created nor inherited
    dynamic: bool = False               # resolving assembled dynamic SQL (placeholders are expected)


@dataclass
class CteDef:
    name: str
    columns: dict[str, ColumnBinding]


@dataclass
class QueryScope:
    parent: QueryScope | None = None
    sources: dict[str, Source] = field(default_factory=dict)
    ctes: dict[str, CteDef] = field(default_factory=dict)

    def find_cte(self, name: str) -> CteDef | None:
        s: QueryScope | None = self
        while s is not None:
            if name in s.ctes:
                return s.ctes[name]
            s = s.parent
        return None

    def add(self, src: Source) -> None:
        self.sources[src.alias] = src   # an inner alias shadows an outer one; same-scope reuse: last wins


@dataclass(frozen=True)
class ProjectedColumn:
    name: str
    ordinal: int
    refs: frozenset[str]
    transform: str = "direct"
    wildcard: bool = False
    data_type: str | None = None


@dataclass(frozen=True)
class ResolvedRef:
    line: int | None                    # file line
    text: str                           # as written, e.g. "o.Status"
    alias: str | None                   # qualifier as written (lower), None when unqualified
    column: str
    binds_to: frozenset[str]            # canonical refs; empty when unresolved
    via: frozenset[str] = frozenset()
    clause: str = "select"
