"""Canonical T-SQL object names and graph node ids (PLAN.md §4.1).

Rules:
- ``[]`` and ``""`` quoting is stripped (with ``]]`` / ``""`` unescaped) and every part is lower-cased.
- A missing schema becomes ``dbo``; ``db..obj`` (empty schema part) does too.
- A 3-part name is local when its database equals the current database, otherwise external.
- A 4-part name (linked server) is always external.
- When the current database is unknown, a 3-part name is treated as local (nothing to compare against).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Iterable, Literal

from sqlglot import exp

DEFAULT_SCHEMA = "dbo"
NODE_KINDS = frozenset(
    {"table", "column", "view", "proc", "func", "trigger", "constraint", "synonym", "temp", "ocol"}
)
LocalKind = Literal["temp", "global_temp", "table_var"]


def unquote(part: str) -> str:
    """``[Order Items]`` → ``order items``; ``"dbo"`` → ``dbo``; ``Orders`` → ``orders``."""
    s = part.strip()
    if len(s) >= 2 and s[0] == "[" and s[-1] == "]":
        s = s[1:-1].replace("]]", "]")
    elif len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        s = s[1:-1].replace('""', '"')
    return s.lower()


def split_parts(text: str) -> list[str]:
    """Split a dotted name on dots outside ``[...]`` / ``"..."``; keeps empty parts (``db..t``)."""
    parts: list[str] = []
    buf: list[str] = []
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if ch in '["':
            close = "]" if ch == "[" else '"'
            j = i + 1
            while j < n:
                if text[j] == close:
                    if j + 1 < n and text[j + 1] == close:  # escaped ]] or ""
                        j += 2
                        continue
                    break
                j += 1
            if j >= n:
                raise ValueError(f"unterminated quoted identifier in {text!r}")
            buf.append(text[i : j + 1])
            i = j + 1
        elif ch == ".":
            parts.append("".join(buf))
            buf = []
            i += 1
        else:
            buf.append(ch)
            i += 1
    parts.append("".join(buf))
    return [unquote(p) for p in parts]


@dataclass(frozen=True, order=True)
class ObjectName:
    """A schema-scoped object name, already canonical (unquoted, lower-case)."""

    name: str
    schema: str = DEFAULT_SCHEMA
    database: str | None = None
    server: str | None = None

    @property
    def canonical(self) -> str:
        """``schema.name`` — the form used in node ids for local objects."""
        return f"{self.schema}.{self.name}"

    @property
    def full(self) -> str:
        """Every known part, e.g. ``remotedb.dbo.orders`` — the form used for external references."""
        return ".".join(p for p in (self.server, self.database, self.schema, self.name) if p is not None)

    def is_external(self, current_db: str | None) -> bool:
        if self.server is not None:
            return True
        if self.database is None or current_db is None:
            return False
        return self.database != current_db.lower()

    def in_database(self, db: str | None) -> ObjectName:
        return replace(self, database=db.lower() if db else None)

    def __str__(self) -> str:
        return self.full


def from_parts(parts: Iterable[str | None], *, default_schema: str = DEFAULT_SCHEMA) -> ObjectName:
    """Build from already-split parts (outermost first); quoting is stripped here."""
    ps = [unquote(p) if p else "" for p in parts]
    if not 1 <= len(ps) <= 4 or not ps[-1]:
        raise ValueError(f"not an object name: {'.'.join(ps)!r}")
    ps = [""] * (4 - len(ps)) + ps
    server, database, schema, name = ps
    return ObjectName(name=name, schema=schema or default_schema, database=database or None, server=server or None)


def parse_object_name(text: str, *, default_schema: str = DEFAULT_SCHEMA) -> ObjectName:
    """``[SpireSales].[dbo].[Orders]`` → ``ObjectName('orders', 'dbo', 'spiresales')``."""
    return from_parts(split_parts(text), default_schema=default_schema)


def from_table(table: exp.Table, *, default_schema: str = DEFAULT_SCHEMA) -> ObjectName:
    """From a sqlglot ``Table`` (sqlglot already strips the quoting)."""
    return from_parts([p.name for p in table.parts], default_schema=default_schema)


def from_dot(node: exp.Expression, *, default_schema: str = DEFAULT_SCHEMA) -> ObjectName | None:
    """From a ``Dot`` chain such as the callee of ``dbo.fn(x)`` (``Dot(dbo, Anonymous(fn))``)."""
    parts: list[str] = []
    cur: exp.Expression | None = node
    while isinstance(cur, exp.Dot):
        parts.insert(0, cur.expression.name)  # Identifier, or the Anonymous call itself for the last part
        cur = cur.this
    if cur is None:
        return None
    parts.insert(0, cur.name)
    if not all(parts):
        return None
    try:
        return from_parts(parts, default_schema=default_schema)
    except ValueError:
        return None


def column_name(text: str) -> str:
    return unquote(text)


# --- local relations ----------------------------------------------------------------------------------------


def classify_local(name: str) -> LocalKind | None:
    """``#t`` temp, ``##t`` global temp, ``@t`` table variable (or scalar variable); otherwise None."""
    if name.startswith("##"):
        return "global_temp"
    if name.startswith("#"):
        return "temp"
    if name.startswith("@"):
        return "table_var"
    return None


def local_relation_key(program: ObjectName, name: str) -> str:
    """Program-scoped key for ``#t`` / ``@t`` / ``@Result`` — never a graph node (§3.5)."""
    return f"__local__.{program.canonical}.{unquote(name)}"


# --- node ids -----------------------------------------------------------------------------------------------


def node_id(kind: str, obj: ObjectName | str, *member: str) -> str:
    if kind not in NODE_KINDS:
        raise ValueError(f"unknown node kind {kind!r}")
    base = obj.canonical if isinstance(obj, ObjectName) else obj.lower()
    return ":".join((kind, ".".join([base, *(m.lower() for m in member)])))


def table_id(obj: ObjectName) -> str:
    return node_id("table", obj)


def column_id(obj: ObjectName, column: str) -> str:
    return node_id("column", obj, column_name(column))


def ocol_id(obj: ObjectName, *path: str) -> str:
    """``ocol:dbo.v.col`` (view/TVF), ``ocol:dbo.p.rs1.col`` (result set), ``ocol:dbo.p.@x`` (output param)."""
    return node_id("ocol", obj, *(column_name(p) for p in path))


def global_temp_id(name: str) -> str:
    n = unquote(name)
    if not n.startswith("##"):
        raise ValueError(f"not a global temp table: {name!r}")
    return f"temp:{n}"


# --- current database ---------------------------------------------------------------------------------------


@dataclass
class DatabaseContext:
    """Tracks the current database across batches (``USE x``; ``CREATE DATABASE x`` when none is set yet)."""

    current: str | None = None

    def use(self, db: str) -> None:
        self.current = unquote(db)

    def created(self, db: str) -> None:
        if self.current is None:
            self.current = unquote(db)

    def is_external(self, obj: ObjectName) -> bool:
        return obj.is_external(self.current)

    def qualify(self, obj: ObjectName) -> ObjectName:
        """Fill in the database part for local 1/2-part names."""
        return obj if obj.database or obj.server else obj.in_database(self.current)
