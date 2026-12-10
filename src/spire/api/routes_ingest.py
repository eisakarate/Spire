"""Ingestion: ``POST /api/batches/1`` and ``POST /api/batches/2`` (multipart ``files[]``).

Both return ``202 {job_id}``; progress streams on ``/api/jobs/{job_id}/events``. Batch 1 stages are
split → catalog → resolve → lineage → scan_code → graph → hits → embed → index, Batch 2 stages split → events.
A new Batch 1 resets the migration and the audits.

Batch 1 accepts ``.sql`` plus C# (``.cs``) and Python (``.py``) application files (PLAN.md §10.1). An
application file keeps its relative upload name (a folder upload sends ``app/python/order_service.py``): it
is the node's ``file_path``, and Python module ids follow the uploaded packages (``__init__.py``). Files
matching ``code.exclude_globs``, larger than ``code.max_file_bytes`` or in a disabled language are skipped
and reported (``skipped`` in the response, a ``warning`` on the job). Batch 2 accepts ``.sql`` only.

Errors: 409 when Batch 2 comes before Batch 1, 415 for any other extension, 400 when nothing was uploaded,
when Batch 1 has no ``.sql`` file (application code needs a catalog to link to), or a file cannot be decoded.
"""

from __future__ import annotations

from pathlib import PurePosixPath
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, UploadFile

from spire.code.sources import LANGUAGE_BY_SUFFIX, CodeSource, glob_match, module_from_parts
from spire.sql.batching import SqlSourceFile

from .deps import get_state
from .state import AppState, Conflict

router = APIRouter(prefix="/api/batches", tags=["ingest"])
MAX_FILE_BYTES = 20 * 1024 * 1024
BATCH1_SUFFIXES = (".sql", ".cs", ".py")


def _rel(name: str) -> str:
    parts = [p for p in name.replace("\\", "/").split("/") if p not in ("", ".", "..")]
    return "/".join(parts) or name


def _decode(data: bytes) -> str:
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("latin-1")


def _py_module(rel: str, uploaded: set[str]) -> str:
    """Dotted module id: the file name plus every enclosing uploaded package (a dir with ``__init__.py``)."""
    path = PurePosixPath(rel)
    parts = [path.stem]
    d = path.parent
    while str(d) not in ("", ".") and f"{d.as_posix()}/__init__.py" in uploaded:
        parts.insert(0, d.name)
        d = d.parent
    return module_from_parts(parts)


async def _read(files: list[UploadFile], batch: int, state: AppState
                ) -> tuple[list[SqlSourceFile], list[CodeSource], list[dict[str, str]]]:
    if not files:
        raise HTTPException(400, "no files uploaded (multipart field 'files')")
    allowed = BATCH1_SUFFIXES if batch == 1 else (".sql",)
    bad = [f.filename or "?" for f in files if PurePosixPath((f.filename or "").lower()).suffix not in allowed]
    if bad:
        what = ".sql, .cs and .py files are" if batch == 1 else "only .sql files are"
        raise HTTPException(415, f"{what} accepted in Batch {batch}: {', '.join(bad)}")
    code = state.settings.code
    sql: list[SqlSourceFile] = []
    raw_code: list[tuple[str, str, bytes]] = []          # (rel, language, bytes)
    skipped: list[dict[str, str]] = []
    for f in files:
        data = await f.read()
        if len(data) > MAX_FILE_BYTES:
            raise HTTPException(413, f"{f.filename} is larger than {MAX_FILE_BYTES // 2**20} MiB")
        rel = _rel(f.filename or "?")
        lang = LANGUAGE_BY_SUFFIX[PurePosixPath(rel.lower()).suffix]
        if lang == "sql":
            try:
                sql.append(SqlSourceFile.from_bytes(rel.rsplit("/", 1)[-1], data))
            except UnicodeDecodeError as e:
                raise HTTPException(400, f"{f.filename}: cannot decode ({e})") from e
            continue
        if any(glob_match(rel, g) for g in code.excludes):
            skipped.append({"file": rel, "reason": "excluded"})
        elif lang not in code.languages:
            skipped.append({"file": rel, "reason": f"language {lang} disabled"})
        elif len(data) > code.max_file_bytes:
            skipped.append({"file": rel, "reason": f"{len(data)} bytes > code.max_file_bytes ({code.max_file_bytes})"})
        else:
            raw_code.append((rel, lang, data))
    if batch == 1 and not sql:
        raise HTTPException(400, "Batch 1 needs at least one .sql file: application code is linked to the catalog")
    for names in ([s.name for s in sql], [r for r, _, _ in raw_code]):
        if len(set(names)) != len(names):
            raise HTTPException(400, "duplicate file names in one upload")
    uploaded = {r for r, _, _ in raw_code}
    app = [CodeSource(rel, lang, _decode(data), _py_module(rel, uploaded) if lang == "python" else None)
           for rel, lang, data in sorted(raw_code)]
    return sorted(sql, key=lambda s: s.name), app, skipped


@router.post("/1", status_code=202)
async def upload_batch1(files: list[UploadFile], state: AppState = Depends(get_state)) -> dict[str, Any]:
    sources, app, skipped = await _read(files, 1, state)
    job = state.jobs.create("batch1")
    state.jobs.start(job, lambda j: state.ingest_batch1(j, sources, app, skipped))
    return {"job_id": job.id, "files": [s.name for s in sources] + [c.rel for c in app], "skipped": skipped}


@router.post("/2", status_code=202)
async def upload_batch2(files: list[UploadFile], state: AppState = Depends(get_state)) -> dict[str, Any]:
    if state.ws.model is None:
        raise Conflict("upload Batch 1 before the Batch 2 migration")
    if any(j.kind == "batch1" and not j.finished for j in state.jobs.jobs.values()):
        raise Conflict("Batch 1 is still being ingested")
    sources, _, _ = await _read(files, 2, state)
    job = state.jobs.create("batch2")
    state.jobs.start(job, lambda j: state.ingest_batch2(j, sources))
    return {"job_id": job.id, "files": [s.name for s in sources]}
