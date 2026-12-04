"""Ollama / Qdrant preflight, model pull and warmup (PLAN.md §9.6).

Shared by ``scripts/setup_env.py`` (CLI) and, from M8, the FastAPI lifespan + ``GET /api/health/ollama``.
Every check yields ``ok | warn | fail``; the report's exit code is 0 (ready), 1 (warnings), 2 (blocking).
Nothing here is destructive except ``QdrantProbe.recreate``, which callers must gate behind explicit consent.
"""

from __future__ import annotations

import ctypes
import json
import os
import subprocess
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import ValidationError

from spire.config import AppSettings, normalize_model_name
from spire.llm.ollama_client import OllamaClient, OllamaError, OllamaUnavailable
from spire.llm.schema import AuditVerdict, audit_format

Status = Literal["ok", "warn", "fail"]
INSTALL_HINT = "install natively: `irm https://ollama.com/install.ps1 | iex` (see setup.notes.md), then start Ollama"
PULL_HINT = "run `python -m scripts.setup_env --pull-models`"
RECREATE_HINT = "run `python -m scripts.setup_env --recreate-collection --yes` (drops and re-creates the collection)"


@dataclass
class Check:
    name: str
    status: Status
    message: str
    data: dict[str, Any] = field(default_factory=dict)


@dataclass
class PreflightReport:
    checks: list[Check] = field(default_factory=list)
    ollama_version: str | None = None
    resolved_audit_model: str | None = None
    digests: dict[str, str] = field(default_factory=dict)
    embedding_length: int | None = None
    audit_context_length: int | None = None
    gpu_offload: dict[str, float] = field(default_factory=dict)  # model -> fraction of weights in VRAM
    missing_models: list[str] = field(default_factory=list)
    indexing_enabled: bool = True
    warmup: dict[str, Any] | None = None

    def add(self, name: str, status: Status, message: str, **data: Any) -> Check:
        c = Check(name, status, message, data)
        self.checks.append(c)
        return c

    @property
    def reachable(self) -> bool:
        return not any(c.name == "reachability" and c.status == "fail" for c in self.checks)

    @property
    def status(self) -> Literal["ready", "degraded", "offline"]:
        if not self.reachable:
            return "offline"
        return "degraded" if any(c.status == "fail" for c in self.checks) else "ready"

    @property
    def exit_code(self) -> int:
        if any(c.status == "fail" for c in self.checks):
            return 2
        return 1 if any(c.status == "warn" for c in self.checks) else 0

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.update(status=self.status, exit_code=self.exit_code)
        return d


# --------------------------------------------------------------------------------------- Qdrant
class QdrantProbe:
    """Thin wrapper so tests can use ``QdrantClient(":memory:")``."""

    def __init__(self, client: Any):
        self.client = client

    def vector_size(self, collection: str) -> int | None:
        if not self.client.collection_exists(collection):
            return None
        vectors = self.client.get_collection(collection).config.params.vectors
        if isinstance(vectors, dict):  # named vectors: use the first
            vectors = next(iter(vectors.values()))
        return int(vectors.size)

    def recreate(self, collection: str, dim: int) -> None:
        from qdrant_client.models import Distance, VectorParams

        if self.client.collection_exists(collection):
            self.client.delete_collection(collection)
        self.client.create_collection(collection, vectors_config=VectorParams(size=dim, distance=Distance.COSINE))


# --------------------------------------------------------------------------------------- checks
async def run_preflight(
    settings: AppSettings,
    client: OllamaClient,
    *,
    qdrant: QdrantProbe | None = None,
    runtime_probe: Callable[[], str | None] | None = None,
    available_ram: Callable[[], float | None] | None = None,
) -> PreflightReport:
    s = settings.ollama
    rep = PreflightReport()

    # 1. reachability ------------------------------------------------------------
    try:
        rep.ollama_version = await client.version()
        rep.add("reachability", "ok", f"Ollama {rep.ollama_version} at {s.url}")
    except OllamaUnavailable as e:
        rep.add("reachability", "fail", f"Ollama offline at {s.url} ({e}); {INSTALL_HINT}")

    # 2. runtime / configuration advisories ---------------------------------------
    for msg in s.advisories():
        rep.add("config", "warn", msg)
    if runtime_probe is not None:
        if msg := runtime_probe():
            rep.add("runtime", "warn", msg)
        else:
            rep.add("runtime", "ok", "no Ollama container detected (native install preferred on Windows/macOS)")

    if rep.reachable:
        await _check_models(settings, client, rep, available_ram or available_ram_gb)

    # 6. Qdrant dimension guard ---------------------------------------------------
    if qdrant is not None:
        _check_qdrant(settings, qdrant, rep)
    return rep


async def _check_models(
    settings: AppSettings, client: OllamaClient, rep: PreflightReport, available_ram: Callable[[], float | None]
) -> None:
    s = settings.ollama
    # 3. models present ------------------------------------------------------------
    try:
        tags = await client.tags()
    except OllamaError as e:
        rep.add("models", "fail", f"/api/tags failed: {e}")
        return
    present = {normalize_model_name(m["name"]): m for m in tags}

    embed = normalize_model_name(s.models.embed)
    if embed in present:
        rep.digests[embed] = present[embed].get("digest", "")
        rep.add("embed_model", "ok", f"{embed} present", digest=rep.digests[embed][:12])
    else:
        rep.missing_models.append(s.models.embed)
        rep.add("embed_model", "fail", f"{embed} not pulled; {PULL_HINT}")

    primary = normalize_model_name(s.models.audit)
    candidates = [primary, *(normalize_model_name(m) for m in s.models.audit_fallbacks)]
    resolved = next((m for m in candidates if m in present), None)
    if resolved is None:
        rep.missing_models.append(s.models.audit)
        rep.add("audit_model", "fail", f"none of {candidates} pulled; {PULL_HINT}")
    else:
        rep.resolved_audit_model = resolved
        rep.digests[resolved] = present[resolved].get("digest", "")
        if resolved == primary:
            rep.add("audit_model", "ok", f"{resolved} present", digest=rep.digests[resolved][:12])
        else:
            rep.missing_models.append(s.models.audit)
            rep.add("audit_model", "warn", f"{primary} missing; using fallback {resolved}", digest=rep.digests[resolved][:12])
        pin = s.governance.pin_digest
        if pin and not rep.digests[resolved].startswith(pin):
            rep.add("digest_pin", "fail", f"{resolved} digest {rep.digests[resolved][:12]} != pinned {pin[:12]}")

    # 4. model metadata --------------------------------------------------------------
    if embed in present:
        info = await client.show(embed)
        dim = _model_info(info, "embedding_length")
        rep.embedding_length = dim
        caps = info.get("capabilities") or []
        if dim != s.models.embed_dim:
            rep.add("embed_dim", "fail", f"{embed} produces {dim}-dim vectors but embed_dim={s.models.embed_dim}")
        elif caps and "embedding" not in caps:
            rep.add("embed_dim", "fail", f"{embed} lacks the 'embedding' capability ({caps})")
        else:
            rep.add("embed_dim", "ok", f"{embed}: {dim} dims, context {_model_info(info, 'context_length')}")
    if rep.resolved_audit_model:
        info = await client.show(rep.resolved_audit_model)
        ctx = _model_info(info, "context_length")
        rep.audit_context_length = ctx
        caps = info.get("capabilities") or []
        if ctx is not None and ctx < s.chat.num_ctx:
            rep.add("audit_context", "fail", f"{rep.resolved_audit_model} context_length {ctx} < num_ctx {s.chat.num_ctx}")
        elif caps and "completion" not in caps:
            rep.add("audit_context", "fail", f"{rep.resolved_audit_model} lacks 'completion' capability ({caps})")
        else:
            rep.add("audit_context", "ok", f"{rep.resolved_audit_model}: context_length {ctx} >= num_ctx {s.chat.num_ctx}")

    # 5. resources: loaded models, GPU offload, RAM ------------------------------------
    try:
        loaded = await client.ps()
    except OllamaError:
        loaded = []
    for m in loaded:
        size = m.get("size") or 0
        rep.gpu_offload[normalize_model_name(m["name"])] = round((m.get("size_vram") or 0) / size, 3) if size else 0.0
    if rep.resolved_audit_model and rep.resolved_audit_model in rep.gpu_offload:
        frac = rep.gpu_offload[rep.resolved_audit_model]
        where = "GPU" if frac >= 0.99 else ("CPU" if frac == 0 else f"split {frac:.0%} GPU")
        rep.add("offload", "ok" if frac >= 0.99 or frac == 0 else "warn",
                f"{rep.resolved_audit_model} loaded on {where}", fraction_vram=frac)
    elif rep.resolved_audit_model:
        rep.add("offload", "ok", f"{rep.resolved_audit_model} not loaded yet (run --warmup to measure GPU offload)")

    if rep.resolved_audit_model and rep.resolved_audit_model not in rep.gpu_offload:
        size_gb = (present[rep.resolved_audit_model].get("size") or 0) / 1e9
        free = available_ram()
        need = 22.0 if "30b" in rep.resolved_audit_model else size_gb * 1.2 + 2.0
        if free is not None and free < need:
            rep.add("memory", "warn", f"{free:.1f} GB RAM free; {rep.resolved_audit_model} wants ~{need:.0f} GB")


def _check_qdrant(settings: AppSettings, qdrant: QdrantProbe, rep: PreflightReport) -> None:
    coll, dim = settings.qdrant.collection, settings.ollama.models.embed_dim
    try:
        size = qdrant.vector_size(coll)
    except Exception as e:  # noqa: BLE001 - qdrant-client raises several transport errors
        rep.indexing_enabled = False
        rep.add("qdrant", "warn", f"Qdrant unreachable at {settings.qdrant.url} ({type(e).__name__}); "
                "semantic search disabled until it is back")
        return
    if size is None:
        rep.add("qdrant", "ok", f"collection {coll!r} not created yet; it will be created with {dim}-dim vectors")
    elif size != dim:
        rep.indexing_enabled = False
        rep.add("qdrant", "fail", f"collection {coll!r} has {size}-dim vectors but embed_dim={dim}; "
                f"indexing disabled. {RECREATE_HINT}")
    else:
        rep.add("qdrant", "ok", f"collection {coll!r}: {size}-dim vectors match embed_dim")


def _model_info(show: dict[str, Any], suffix: str) -> int | None:
    for k, v in (show.get("model_info") or {}).items():
        if k.endswith("." + suffix):
            return int(v)
    return None


# --------------------------------------------------------------------------------------- pull & warmup
async def pull_missing(
    settings: AppSettings, client: OllamaClient, rep: PreflightReport, log: Callable[[str], None] = print
) -> list[str]:
    pulled = []
    for model in dict.fromkeys(rep.missing_models):  # de-dup, keep order
        log(f"pulling {model} ...")
        last_pct: dict[str, int] = {}
        async for msg in client.pull(model):
            digest, total, done = msg.get("digest", ""), msg.get("total"), msg.get("completed")
            if digest and total and done is not None:
                pct = int(done * 100 / total)
                if pct // 10 != last_pct.get(digest, -1) // 10 or pct == 100:
                    last_pct[digest] = pct
                    log(f"  {model} {digest[7:19]} {pct:3d}% of {total / 1e9:.2f} GB")
            elif msg.get("status"):
                log(f"  {model}: {msg['status']}")
        pulled.append(model)
    return pulled


_PROBE_SQL = "\n".join(
    f"{i:4d}  SELECT o.OrderId, o.CustomerId, o.SubTotal FROM dbo.Orders AS o WHERE o.OrderId = @Id{i % 7};"
    for i in range(1, 31)
) + "\n  31  UPDATE o SET o.Status = 'Shipped' FROM dbo.Orders o WHERE o.Status = @Status;"


async def warmup(settings: AppSettings, client: OllamaClient, rep: PreflightReport) -> dict[str, Any]:
    """1-token load, embedding dimension check, and a timed ~1k-token structured-output probe."""
    s = settings.ollama
    model = rep.resolved_audit_model or s.models.audit
    ns = 1e-9
    out: dict[str, Any] = {"model": model, "digest": rep.digests.get(normalize_model_name(model), "")[:12]}

    t0 = time.perf_counter()
    d = await client.chat(model, [{"role": "user", "content": "Reply with OK."}], num_predict=1)
    out["load_s"] = round(d.get("load_duration", 0) * ns, 2)
    out["first_call_wall_s"] = round(time.perf_counter() - t0, 2)
    out["thinking_emitted"] = bool((d.get("message") or {}).get("thinking"))
    rep.add("warmup_chat", "fail" if out["thinking_emitted"] else "ok",
            f"{model} answered {d.get('message', {}).get('content', '')!r} (load {out['load_s']} s, think off)"
            if not out["thinking_emitted"] else f"{model} emitted thinking despite think=false")

    e = await client.embed(["ping"], kind="query")
    dims = len(e["embeddings"][0])
    out["embed_dims"] = dims
    rep.add("warmup_embed", "ok" if dims == s.models.embed_dim else "fail",
            f"{s.models.embed} returned {dims} dims (expected {s.models.embed_dim})")

    messages = [
        {"role": "system", "content": "You are a T-SQL breaking-change auditor. Answer only with the JSON schema."},
        {"role": "user", "content": (
            "Batch 2 statement:\nALTER TABLE dbo.Orders ALTER COLUMN Status INT;\n\n"
            "Table DDL:\nCREATE TABLE dbo.Orders (OrderId INT PRIMARY KEY, CustomerId INT, "
            "Status VARCHAR(20) NOT NULL, SubTotal DECIMAL(12,2));\n\n"
            f"Candidate dbo.usp_Probe (@Status VARCHAR(20)):\n{_PROBE_SQL}\n\nClassify the impact.")},
    ]
    t0 = time.perf_counter()
    d = await client.chat(model, messages, fmt=audit_format(), num_predict=256)
    wall = time.perf_counter() - t0
    pe, pd = d.get("prompt_eval_count", 0), d.get("prompt_eval_duration", 0) * ns
    ec, ed = d.get("eval_count", 0), d.get("eval_duration", 0) * ns
    out.update(
        probe_wall_s=round(wall, 2),
        prompt_tokens=pe,
        prompt_tps=round(pe / pd, 1) if pd else None,
        eval_tokens=ec,
        eval_tps=round(ec / ed, 1) if ed else None,
        chars_per_token=round(sum(len(m["content"]) for m in messages) / pe, 2) if pe else None,
    )
    try:
        v = AuditVerdict.model_validate_json(d["message"]["content"])
        out["structured_output_valid"] = True
        out["probe_severity"] = v.severity
    except (ValidationError, KeyError):
        out["structured_output_valid"] = False
    rep.add("warmup_structured", "ok" if out["structured_output_valid"] else "fail",
            "structured output validates against AuditVerdict" if out["structured_output_valid"]
            else "probe response did not validate against AuditVerdict")

    if out["prompt_tps"]:
        worst_prompt = s.chat.num_ctx - s.chat.num_predict
        ttft = worst_prompt / out["prompt_tps"]
        out["projected_worst_ttft_s"] = round(ttft, 1)
        rep.add("ttft_budget", "ok" if ttft <= s.timeouts.generate_read_s else "warn",
                f"prompt {out['prompt_tps']} tok/s, gen {out['eval_tps']} tok/s; worst-case time-to-first-token "
                f"~{ttft:.0f} s vs generate_read_s {s.timeouts.generate_read_s:.0f} s")
    loaded = await client.ps()
    for m in loaded:
        size = m.get("size") or 0
        rep.gpu_offload[normalize_model_name(m["name"])] = round((m.get("size_vram") or 0) / size, 3) if size else 0.0
    out["gpu_offload"] = dict(rep.gpu_offload)
    rep.warmup = out
    return out


# --------------------------------------------------------------------------------------- environment probes
def detect_container_runtime() -> str | None:
    """Warn if Ollama appears to run in Docker (native preferred on Windows/macOS: WSL2/VM overhead)."""
    try:
        r = subprocess.run(["docker", "ps", "--format", "{{.Image}}|{{.Ports}}"],
                           capture_output=True, text=True, timeout=8)
    except (OSError, subprocess.TimeoutExpired):
        return None
    for line in r.stdout.splitlines():
        image, _, ports = line.partition("|")
        if image.startswith("ollama/ollama") and "11434" in ports:
            return f"Ollama is running in a container ({image}); a native install avoids WSL2/VM memory and CPU overhead"
    return None


def available_ram_gb() -> float | None:
    if os.name == "nt":
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        st = MEMORYSTATUSEX()
        st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):  # type: ignore[attr-defined]
            return st.ullAvailPhys / 1e9
        return None
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1e6
    except OSError:
        pass
    return None


def append_ledger(path: Path, record: dict[str, Any]) -> None:
    """Append one JSON line to the performance ledger (data/ is gitignored)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rec = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), **record}
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
