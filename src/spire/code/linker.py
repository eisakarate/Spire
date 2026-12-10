"""Catalog lookups shared by the C# and Python scanners (PLAN.md §10).

Names found in application code (``"Orders"``, ``"dbo.usp_X"``, ``[Column("Status")]``) are canonicalized with
the §4.1 rules and resolved through the pass-1 catalog, following synonyms. Lookups never create nodes:
callers record anything that does not resolve in the app node's ``unresolved_refs``.
"""

from __future__ import annotations

from spire.sql.batch1_loader import OcolInfo
from spire.sql.identifiers import ObjectName, column_id, parse_object_name, unquote
from spire.sql.lineage import Analyzer, Operand


class CatalogLinker:
    def __init__(self, analyzer: Analyzer, ocols: dict[str, OcolInfo] | None = None) -> None:
        self.analyzer = analyzer
        self.catalog = analyzer.cat
        self.rs_columns: dict[str, dict[str, str]] = {}      # proc id → {column name: ocol id}
        self.out_params: dict[str, dict[str, str]] = {}      # proc id → {@param: ocol id}
        self.view_columns: dict[str, dict[str, str]] = {}    # view id → {column name: ocol id}
        for oid, o in (ocols or {}).items():
            if o.ocol_kind == "result_set":
                self.rs_columns.setdefault(o.owner, {}).setdefault(o.name.lower(), oid)
            elif o.ocol_kind == "output_param":
                self.out_params.setdefault(o.owner, {})[o.name.lower()] = oid
            elif o.ocol_kind == "view":
                self.view_columns.setdefault(o.owner, {})[o.name.lower()] = oid

    @staticmethod
    def name(text: str, schema: str | None = None) -> ObjectName | None:
        text = text.strip().strip(";")
        if not text:
            return None
        try:
            return parse_object_name(f"{schema}.{text}" if schema and "." not in text else text)
        except ValueError:
            return None

    def relation(self, text: str, schema: str | None = None) -> tuple[str | None, str]:
        """(``table:`` / ``view:`` id or None, canonical name for unresolved_refs)."""
        name = self.name(text, schema)
        if name is None:
            return None, text
        res = self.catalog.resolve(name)
        if res.kind in ("table", "view"):
            return res.id, res.name.canonical
        return None, name.full if res.kind == "external" else name.canonical

    def proc(self, text: str) -> tuple[str | None, str]:
        name = self.name(text)
        if name is None:
            return None, text
        res = self.catalog.resolve(name)
        if res.kind == "proc":
            return res.id, res.name.canonical
        return None, name.canonical

    def columns(self, rel_id: str) -> dict[str, str]:
        """{column name: column / ocol id} of a table or view."""
        kind, _, canon = rel_id.partition(":")
        if kind == "view":
            return dict(self.view_columns.get(rel_id, {}))
        t = self.catalog.table(canon)
        if t is None:
            return {}
        return {c: column_id(t.name, c) for c in t.columns}

    def column(self, rel_id: str, name: str) -> str | None:
        return self.columns(rel_id).get(unquote(name))

    def column_type(self, col_id: str) -> str | None:
        if not col_id.startswith("column:"):
            return None
        canon, _, col = col_id.split(":", 1)[1].rpartition(".")
        t = self.catalog.table(canon)
        c = t.column(col) if t else None
        return c.data_type if c else None

    def column_operand(self, col_id: str, text: str) -> Operand:
        return Operand("column", text, frozenset({col_id}), self.column_type(col_id), direct=True)


def literal_operand(value: object, text: str) -> Operand:
    return Operand("literal", str(value) if value is not None else "NULL", is_string=isinstance(value, str))


__all__ = ["CatalogLinker", "literal_operand"]
