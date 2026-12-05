"""T-SQL data types as Spire compares them (PLAN.md §3.4.3, §4.4, §5.1).

Types are the normalized strings the catalog stores (``varchar(20)``, ``decimal(12,2)``, ``int``). This
module answers the questions the Batch 2 extractor and the cascade ask:

- ``family``: integer | decimal | float | string | datetime | binary | guid | bit | other;
- ``broad``: numeric (integer / decimal / float / bit) | string | datetime | binary | guid | other;
- ``compare(old, new)``: widening / narrowing / same / family_change;
- ``narrower(target, value)``: would a value of type ``value`` overflow or truncate in ``target``;
- ``literal_converts(literal, type)``: does a literal implicitly convert to the type without a runtime error.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_FAMILY = {
    "tinyint": "integer", "smallint": "integer", "int": "integer", "bigint": "integer",
    "bit": "bit",
    "decimal": "decimal", "numeric": "decimal", "money": "decimal", "smallmoney": "decimal",
    "float": "float", "real": "float",
    "char": "string", "varchar": "string", "nchar": "string", "nvarchar": "string", "text": "string",
    "ntext": "string", "sysname": "string",
    "date": "datetime", "time": "datetime", "datetime": "datetime", "datetime2": "datetime",
    "smalldatetime": "datetime", "datetimeoffset": "datetime",
    "binary": "binary", "varbinary": "binary", "image": "binary",
    "uniqueidentifier": "guid",
}
_BROAD = {"integer": "numeric", "decimal": "numeric", "float": "numeric", "bit": "numeric"}
_INT_BYTES = {"bit": 0, "tinyint": 1, "smallint": 2, "int": 4, "bigint": 8}
_INT_DIGITS = {"bit": 1, "tinyint": 3, "smallint": 5, "int": 10, "bigint": 19}   # decimal digits a value needs
_STRING_DEFAULT = {"sysname": 128, "text": None, "ntext": None}


@dataclass(frozen=True)
class SqlType:
    base: str                    # 'varchar', 'decimal', 'int' …
    args: tuple[str, ...] = ()   # ('20',) / ('12', '2') / ('max',)

    @property
    def family(self) -> str:
        return _FAMILY.get(self.base, "other")

    @property
    def broad(self) -> str:
        return _BROAD.get(self.family, self.family)

    @property
    def length(self) -> int | None:
        """Character / byte length; None = unbounded (max, text) or not a sized type."""
        if self.family not in ("string", "binary"):
            return None
        if self.args:
            return None if self.args[0] == "max" else int(self.args[0])
        if self.base in _STRING_DEFAULT:
            return _STRING_DEFAULT[self.base]
        return 1   # char / varchar without a length

    @property
    def precision(self) -> tuple[int, int] | None:
        """(precision, scale) for exact numerics; integers as (digits, 0)."""
        if self.family == "integer" or self.base == "bit":
            return _INT_DIGITS[self.base], 0
        if self.base in ("decimal", "numeric"):
            p = int(self.args[0]) if self.args else 18
            s = int(self.args[1]) if len(self.args) > 1 else 0
            return p, s
        if self.base == "money":
            return 19, 4
        if self.base == "smallmoney":
            return 10, 4
        return None

    def __str__(self) -> str:
        return self.base + (f"({','.join(self.args)})" if self.args else "")


def parse_type(text: str | None) -> SqlType | None:
    if not text:
        return None
    m = re.match(r"\s*([a-z_][a-z0-9_]*)\s*(?:\(([^)]*)\))?", text.strip().lower())
    if not m:
        return None
    base = {"integer": "int", "character varying": "varchar"}.get(m[1], m[1])
    args = tuple(a.strip() for a in m[2].split(",")) if m[2] else ()
    return SqlType(base, args)


def family(text: str | None) -> str | None:
    t = parse_type(text)
    return t.family if t else None


def broad(text: str | None) -> str | None:
    t = parse_type(text)
    return t.broad if t else None


def narrower(target: str | None, value: str | None) -> bool:
    """True when a value of type ``value`` may not fit ``target`` (same broad family, smaller capacity)."""
    t, v = parse_type(target), parse_type(value)
    if t is None or v is None or t.broad != v.broad:
        return False
    if t.broad == "string" or t.broad == "binary":
        if v.length is None:
            return t.length is not None
        return t.length is not None and t.length < v.length
    if t.broad == "numeric":
        if t.family == "float" or v.family == "float":
            return v.family == "float" and t.family != "float"
        tp, vp = t.precision, v.precision
        if tp is None or vp is None:
            return False
        t_int, v_int = tp[0] - tp[1], vp[0] - vp[1]   # integer digits
        return t_int < v_int or tp[1] < vp[1]
    if t.broad == "datetime":
        order = ["date", "smalldatetime", "datetime", "datetime2", "datetimeoffset"]
        if t.base in order and v.base in order:
            return order.index(t.base) < order.index(v.base)
    return False


def compare(old: str | None, new: str | None) -> str:
    """'same' | 'widening' | 'narrowing' | 'family_change' | 'unknown'."""
    o, n = parse_type(old), parse_type(new)
    if o is None or n is None:
        return "unknown"
    if str(o) == str(n):
        return "same"
    if o.broad != n.broad:
        return "family_change"
    if narrower(str(n), str(o)):
        return "narrowing"
    return "widening"


def conflicts(column_type: str | None, other_type: str | None) -> bool:
    """A column of ``column_type`` compared with / assigned to / passed as ``other_type``: different broad
    family, or a string / binary that is shorter than the column (§3.4.3 ``param_type_conflict``)."""
    c, o = parse_type(column_type), parse_type(other_type)
    if c is None or o is None:
        return False
    if c.broad != o.broad:
        return True
    return c.broad in ("string", "binary") and narrower(str(o), str(c))


_NUMBER = re.compile(r"^\s*[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?\s*$")
_INTEGER = re.compile(r"^\s*[+-]?\d*\s*$")      # '' converts to 0
_DATE = re.compile(r"^\s*\d{4}-?\d{2}-?\d{2}([ T]\d{1,2}:\d{2}(:\d{2}(\.\d+)?)?)?\s*$|^\s*\d{1,2}:\d{2}(:\d{2}(\.\d+)?)?\s*$")


def literal_converts(value: str, is_string: bool, target: str | None) -> bool:
    """Does the literal convert implicitly to ``target`` without a conversion error at run time?"""
    t = parse_type(target)
    if t is None:
        return True
    if not is_string:
        return t.broad in ("numeric", "string")   # numbers into strings are converted the other way round
    if t.family in ("integer", "bit"):
        return bool(_INTEGER.match(value))
    if t.family in ("decimal", "float"):
        return bool(_NUMBER.match(value))
    if t.family == "datetime":
        return bool(_DATE.match(value))
    if t.family == "guid":
        return bool(re.match(r"^\s*\{?[0-9a-fA-F]{8}(-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}\}?\s*$", value))
    return True


__all__ = ["SqlType", "broad", "compare", "conflicts", "family", "literal_converts", "narrower", "parse_type"]
