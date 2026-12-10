"""C# CLR / Python ORM types → T-SQL type families (PLAN.md §10.4 ``clr_type_mismatch`` / ``orm_type_mismatch``).

A mapped property is compatible with a column type when the property's family accepts the column's
``sqltypes.family``. Unknown types (custom value converters, enums, ``object``) are never reported.
"""

from __future__ import annotations

import re

from spire.sql import sqltypes

# family → T-SQL families a value of that kind can be materialized from
_ACCEPTS = {
    "string": {"string"},
    "integer": {"integer"},
    "bit": {"bit"},
    "decimal": {"decimal"},
    "float": {"float"},
    "datetime": {"datetime"},
    "binary": {"binary"},
    "guid": {"guid"},
}

_CLR = {
    "string": "string", "char": "string",
    "byte": "integer", "sbyte": "integer", "short": "integer", "ushort": "integer", "int": "integer",
    "uint": "integer", "long": "integer", "ulong": "integer", "int16": "integer", "int32": "integer",
    "int64": "integer",
    "bool": "bit", "boolean": "bit",
    "decimal": "decimal",
    "double": "float", "float": "float", "single": "float",
    "datetime": "datetime", "datetimeoffset": "datetime", "dateonly": "datetime", "timeonly": "datetime",
    "timespan": "datetime",
    "byte[]": "binary",
    "guid": "guid",
}

_ORM = {
    # SQLAlchemy
    "string": "string", "unicode": "string", "text": "string", "unicodetext": "string", "varchar": "string",
    "nvarchar": "string", "char": "string", "nchar": "string", "enum": "string",
    "integer": "integer", "biginteger": "integer", "smallinteger": "integer", "int": "integer",
    "bigint": "integer", "smallint": "integer",
    "boolean": "bit", "bit": "bit",
    "numeric": "decimal", "decimal": "decimal", "money": "decimal",
    "float": "float", "real": "float", "double": "float",
    "datetime": "datetime", "date": "datetime", "time": "datetime", "interval": "datetime",
    "largebinary": "binary", "varbinary": "binary", "binary": "binary",
    "uuid": "guid", "uniqueidentifier": "guid",
    # Django
    "charfield": "string", "textfield": "string", "emailfield": "string", "slugfield": "string",
    "integerfield": "integer", "bigintegerfield": "integer", "smallintegerfield": "integer",
    "positiveintegerfield": "integer", "autofield": "integer", "bigautofield": "integer",
    "booleanfield": "bit", "decimalfield": "decimal", "floatfield": "float",
    "datetimefield": "datetime", "datefield": "datetime", "timefield": "datetime",
    "binaryfield": "binary", "uuidfield": "guid",
    # SQLModel / Python annotations
    "str": "string", "bool": "bit", "bytes": "binary",
}


def _base(text: str) -> str:
    t = text.strip().rstrip("?").strip()
    t = re.sub(r"^(System\.|global::System\.|sa\.|sqlalchemy\.|models\.|types\.)", "", t)
    t = re.sub(r"^Nullable<(.+)>$", r"\1", t)
    return t.split("(", 1)[0].strip().lower()


def clr_family(clr_type: str | None) -> str | None:
    return _CLR.get(_base(clr_type)) if clr_type else None


def orm_family(orm_type: str | None) -> str | None:
    return _ORM.get(_base(orm_type)) if orm_type else None


def _incompatible(fam: str | None, sql_type: str | None) -> bool:
    target = sqltypes.family(sql_type)
    if fam is None or target is None:
        return False
    return target not in _ACCEPTS[fam]


def clr_incompatible(clr_type: str | None, sql_type: str | None) -> bool:
    """EF Core materializes with typed getters: a family change throws ``InvalidCastException``."""
    return _incompatible(clr_family(clr_type), sql_type)


def orm_incompatible(orm_type: str | None, sql_type: str | None) -> bool:
    return _incompatible(orm_family(orm_type), sql_type)


def clr_non_nullable(clr_type: str | None) -> bool:
    """A value type without ``?`` / ``Nullable<>``, or ``string`` without ``?`` (nullable reference types)."""
    if not clr_type:
        return False
    t = clr_type.strip()
    return not (t.endswith("?") or t.startswith(("Nullable<", "System.Nullable<"))) and clr_family(t) is not None


__all__ = ["clr_family", "clr_incompatible", "clr_non_nullable", "orm_family", "orm_incompatible"]
