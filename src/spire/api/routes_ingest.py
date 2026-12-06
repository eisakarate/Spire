"""Ingestion: ``POST /api/batches/1`` and ``POST /api/batches/2`` (multipart ``files[]``).

Both return ``202 {job_id}``; progress streams on ``/api/jobs/{job_id}/events``. Batch 1 stages are
split → catalog → resolve → lineage → graph → hits → embed → index, Batch 2 stages split → events.
A new Batch 1 resets the migration and the audits. Errors: 409 when Batch 2 comes before Batch 1, 415 when
a file is not ``.sql``, 400 when nothing was uploaded or a file cannot be decoded.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, UploadFile

from spire.sql.batching import SqlSourceFile

from .deps import get_state
from .state import AppState, Conflict

router = APIRouter(prefix="/api/batches", tags=["ingest"])
MAX_FILE_BYTES = 20 * 1024 * 1024


async def _read_sources(files: list[UploadFile]) -> list[SqlSourceFile]:
    if not files:
        raise HTTPException(400, "no files uploaded (multipart field 'files')")
    bad = [f.filename or "?" for f in files if not (f.filename or "").lower().endswith(".sql")]
    if bad:
        raise HTTPException(415, f"only .sql files are accepted: {', '.join(bad)}")
    out = []
    for f in files:
        data = await f.read()
        if len(data) > MAX_FILE_BYTES:
            raise HTTPException(413, f"{f.filename} is larger than {MAX_FILE_BYTES // 2**20} MiB")
        try:
            out.append(SqlSourceFile.from_bytes(f.filename.replace("\\", "/").rsplit("/", 1)[-1], data))
        except UnicodeDecodeError as e:
            raise HTTPException(400, f"{f.filename}: cannot decode ({e})") from e
    names = [s.name for s in out]
    if len(set(names)) != len(names):
        raise HTTPException(400, "duplicate file names in one upload")
    return sorted(out, key=lambda s: s.name)


@router.post("/1", status_code=202)
async def upload_batch1(files: list[UploadFile], state: AppState = Depends(get_state)) -> dict[str, Any]:
    sources = await _read_sources(files)
    job = state.jobs.create("batch1")
    state.jobs.start(job, lambda j: state.ingest_batch1(j, sources))
    return {"job_id": job.id, "files": [s.name for s in sources]}


@router.post("/2", status_code=202)
async def upload_batch2(files: list[UploadFile], state: AppState = Depends(get_state)) -> dict[str, Any]:
    if state.ws.model is None:
        raise Conflict("upload Batch 1 before the Batch 2 migration")
    if any(j.kind == "batch1" and not j.finished for j in state.jobs.jobs.values()):
        raise Conflict("Batch 1 is still being ingested")
    sources = await _read_sources(files)
    job = state.jobs.create("batch2")
    state.jobs.start(job, lambda j: state.ingest_batch2(j, sources))
    return {"job_id": job.id, "files": [s.name for s in sources]}
