"""Scan results → ``Batch1Model.app`` (PLAN.md §10.1).

``scan_app`` runs after SQL lineage (stage ``scan_code``), so the full catalog, procedure signatures and
result sets are available to link against. It returns an ``AppModel`` (nodes, ``app_*`` refs,
``app_contains`` structure, warnings); ``graph/builder.py`` turns it into graph nodes and edges (M12).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Iterable

from spire.code.csharp_scanner import scan_csharp
from spire.code.linker import CatalogLinker
from spire.code.models import AppModel
from spire.code.python_scanner import scan_python
from spire.code.sources import CodeSource

if TYPE_CHECKING:
    from spire.config import CodeSettings
    from spire.sql.batch1_loader import Batch1Model


def scan_app(model: Batch1Model, sources: Iterable[CodeSource], settings: CodeSettings | None = None) -> AppModel:
    languages = set(settings.languages) if settings else {"csharp", "python"}
    sources = [s for s in sources if s.language in languages]
    app = AppModel(files=[s.rel for s in sources])
    if not sources:
        return app
    linker = CatalogLinker(model.analyzer, model.ocols())
    cs = [s for s in sources if s.language == "csharp"]
    py = [s for s in sources if s.language == "python"]
    if cs:
        scan_csharp(cs, linker, app)
    if py:
        scan_python(py, linker, app)
    return app


__all__ = ["scan_app"]
