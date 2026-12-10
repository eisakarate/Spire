"""Batch 1 loader (PLAN.md §3.1): files → catalog (pass 1) → program lineage (pass 2) → flags.

``load_batch1(paths)`` returns a ``Batch1Model`` that the graph builder (M4) consumes:

- ``catalog``           tables, columns, constraints, synonyms, program signatures;
- ``programs``          ``ProgramLineage`` per program id (reads / writes / derives / calls / invokes /
                        result sets / output params / dynamic SQL), resolved in two passes so inherited
                        ``#temp`` relations and ``##global`` temps link up;
- ``flags``             token-based ``ProgramFlags`` per program id (synonym-aware);
- ``expression_links``  computed columns / CHECK / DEFAULT expressions with their column refs and UDF calls;
- ``app``               C# / Python application code linked to the catalog (§10, ``spire.code``), scanned last.

Items are ``SqlSourceFile``s, ``CodeSource``s, or paths: ``.cs`` / ``.py`` files and directories are routed
to the application scanners (``spire.code.sources.discover``); any other file is read as T-SQL.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Iterable

from spire.sql.batching import SqlSourceFile
from spire.sql.catalog import Catalog, build_catalog
from spire.sql.flags import ProgramFlags, detect_flags
from spire.sql.functions import CatalogLink, catalog_expression_links
from spire.sql.identifiers import ocol_id, parse_object_name
from spire.sql.lineage import Analyzer, ProgramLineage
from spire.sql.procedures import CallSite

if TYPE_CHECKING:
    from spire.code.models import AppModel
    from spire.code.sources import CodeSource
    from spire.config import CodeSettings


@dataclass(frozen=True)
class OcolInfo:
    id: str
    owner: str                          # program id
    ocol_kind: str                      # view | tvf | result_set | output_param
    name: str
    ordinal: int
    refs: frozenset[str]
    transform: str
    data_type: str | None
    rs_index: int | None = None
    wildcard: bool = False


@dataclass
class Batch1Model:
    catalog: Catalog
    analyzer: Analyzer
    programs: dict[str, ProgramLineage] = field(default_factory=dict)      # by program id
    flags: dict[str, ProgramFlags] = field(default_factory=dict)           # by program id
    expression_links: list[CatalogLink] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    app: AppModel | None = None

    def program(self, ref: str) -> ProgramLineage:
        """By id (``proc:dbo.x``) or by name (``dbo.x`` / ``[dbo].[X]``)."""
        if ref in self.programs:
            return self.programs[ref]
        info = self.catalog.program(parse_object_name(ref))
        if info is None or info.id not in self.programs:
            raise KeyError(ref)
        return self.programs[info.id]

    def call_sites(self) -> list[CallSite]:
        return [c for pl in self.programs.values() for c in pl.calls]

    def exec_edges(self) -> dict[tuple[str, str], list[CallSite]]:
        """Resolved proc calls as ``(callee_id, caller_id) -> [call sites]`` (``exec_by`` direction)."""
        out: dict[tuple[str, str], list[CallSite]] = {}
        for site in self.call_sites():
            if site.callee_id and site.callee_id.startswith("proc:") and not site.dynamic:
                out.setdefault((site.callee_id, site.caller), []).append(site)
        return out

    def ocols(self) -> dict[str, OcolInfo]:
        """Every output column node: view / TVF columns, proc result-set columns, output parameters."""
        out: dict[str, OcolInfo] = {}
        for pid, pl in self.programs.items():
            info = self.catalog.program(pid.split(":", 1)[1])
            if info is None:
                continue
            if pl.output_columns is not None:
                kind = "view" if pl.kind == "view" else "tvf"
                for c in pl.output_columns:
                    oid = ocol_id(info.name, c.name)
                    out[oid] = OcolInfo(oid, pid, kind, c.name, c.ordinal, c.refs, c.transform, c.data_type,
                                        wildcard=c.wildcard)
            for i, (rs, cols) in enumerate(pl.result_set_columns(), 1):
                for c in cols:
                    oid = ocol_id(info.name, rs, c.name)
                    out[oid] = OcolInfo(oid, pid, "result_set", c.name, c.ordinal, c.refs, c.transform,
                                        c.data_type, rs_index=i, wildcard=c.wildcard)
            for c in pl.output_params:
                oid = ocol_id(info.name, c.name)
                out[oid] = OcolInfo(oid, pid, "output_param", c.name, c.ordinal, c.refs, c.transform, c.data_type)
        return out


def _route(items: Iterable[SqlSourceFile | CodeSource | str | Path], code: CodeSettings | None,
           ) -> tuple[list[SqlSourceFile], list[CodeSource], list[str]]:
    from spire.code.sources import CodeSource, discover

    sql: list[SqlSourceFile] = []
    app: list[CodeSource] = []
    warnings: list[str] = []
    for it in items:
        if isinstance(it, SqlSourceFile):
            sql.append(it)
        elif isinstance(it, CodeSource):
            app.append(it)
        elif Path(it).is_dir() or Path(it).suffix.lower() in (".cs", ".py"):
            found = discover([it], code)
            sql += [SqlSourceFile.read(p) for p in found.sql]
            app += found.code
            warnings += found.warnings
        else:
            sql.append(SqlSourceFile.read(Path(it)))
    return sql, app, warnings


def load_batch1(items: Iterable[SqlSourceFile | CodeSource | str | Path], *,
                code: CodeSettings | None = None) -> Batch1Model:
    sources, app_sources, route_warnings = _route(items, code)
    catalog = build_catalog(sources)
    analyzer = Analyzer(catalog)
    model = Batch1Model(catalog, analyzer, analyzer.analyze_all())
    model.warnings += catalog.warnings
    synonyms = list(catalog.synonyms)
    for pid in model.programs:
        info = catalog.program(pid.split(":", 1)[1])
        if info is None:
            continue
        fl = detect_flags(info.batch.text, synonyms=synonyms, line_offset=info.batch.start_line - 1)
        model.flags[pid] = fl
        model.warnings += [f"{pid}: {w}" for w in fl.warnings]
        pl = model.programs[pid]
        model.warnings += [f"{pid}: {w}" for w in pl.warnings]
        model.warnings += [f"{pid}:{s.line}: {w}" for s in pl.statements for w in s.warnings]
    model.expression_links = catalog_expression_links(catalog)
    model.warnings += route_warnings
    if app_sources:
        from spire.code.app_loader import scan_app

        model.app = scan_app(model, app_sources, code)
        model.warnings += model.app.warnings
    return model


__all__ = ["Batch1Model", "OcolInfo", "load_batch1"]
