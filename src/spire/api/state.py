"""Application state behind the REST / SSE API (PLAN.md §4.7, §9.6–9.7).

One ``AppState`` per process holds the services and one workspace:

- **services**: an ``OllamaClient`` (over the real server or, with ``SPIRE_FAKE_SERVICES=1``, the in-process
  ``FakeOllama``) and a ``QdrantStore``. If Qdrant is unreachable at startup the store falls back to an
  in-memory client, so exact and lexical search keep working (``qdrant: "memory"`` in health).
- **workspace**: the Batch 1 model (with its C# / Python application code, §10), graph and HITS scores,
  the Batch 2 events, memoized blast radii, and every audit record.

Ollama is optional everywhere (§9.7). Ingestion, HITS, blockers and blast radii never touch it. Embedding is
skipped and the points are stored as ``pending_embeddings``, audits come back ``pending_ollama``, and
``refresh_ollama()`` (lifespan preflight, the health poller, ``POST /api/health/ollama/recheck``) resumes
parked audits and backfills embeddings when Ollama becomes usable again.
"""

from __future__ import annotations

import asyncio
import logging
import os
import statistics
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from spire.config import AppSettings, load_settings, normalize_model_name
from spire.graph.builder import build_graph
from spire.graph.cascade import DECAY, MAX_HOPS, BlastRadius, blast_radius
from spire.code.sources import CodeSource
from spire.graph.model import APP_EDGES, APP_KINDS, SpireGraph
from spire.graph.ranking import rank_graph
from spire.graph.snapshot import _jsonable
from spire.llm.auditor import Auditor, Emit
from spire.llm.fake import FakeOllama
from spire.llm.ollama_client import OllamaClient
from spire.llm.preflight import PreflightReport, QdrantProbe, run_preflight
from spire.llm.queue import AuditQueue
from spire.llm.schema import AuditRecord
from spire.sql.batch1_loader import Batch1Model, load_batch1
from spire.sql.batch2_extractor import Batch2Result, MutationEvent, extract_events
from spire.sql.batching import SqlSourceFile, split_go_batches
from spire.vector.embedder import OllamaEmbedder
from spire.vector.fake import fake_services_enabled
from spire.vector.qdrant_store import DimensionMismatch, QdrantStore

from spire.vector.projection import build_vector_map

from .graph_view import graph_view, verdict_severity
from .jobs import Job, JobManager

log = logging.getLogger("spire.api")

PROGRAM_KINDS = ("view", "proc", "func", "trigger")
FLAG_KEYS = ("has_select_star", "has_dynamic_sql", "uses_temp_tables", "uses_table_vars", "has_insert_exec",
             "has_positional_insert", "uses_synonyms", "has_try_catch", "schemabound")


class Conflict(Exception):
    """A request that does not fit the workspace state (HTTP 409)."""


class NotFound(KeyError):
    """Unknown event / node (HTTP 404)."""


def _short(node_id: str) -> str:
    return node_id.split(":", 1)[1] if ":" in node_id else node_id


def _jsonify(d: dict) -> dict:
    return _jsonable(d)[0]


@dataclass
class Workspace:
    name: str = "default"
    sources1: list[SqlSourceFile] = field(default_factory=list)
    code1: list[CodeSource] = field(default_factory=list)
    model: Batch1Model | None = None
    sg: SpireGraph | None = None
    counts: dict[str, int] = field(default_factory=dict)
    warnings1: list[str] = field(default_factory=list)
    sources2: list[SqlSourceFile] = field(default_factory=list)
    b2: Batch2Result | None = None
    radii: dict[tuple, BlastRadius] = field(default_factory=dict)
    index: dict[str, Any] | None = None           # last IndexReport as a dict, plus the stage status
    index_rev: int = 0                            # bumped on every (re)index / backfill: vector-map cache key
    vector_maps: dict[tuple, dict[str, Any]] = field(default_factory=dict)


class AppState:
    def __init__(self, settings: AppSettings | None = None, *, fake: bool | None = None,
                 fake_ollama: FakeOllama | None = None, ollama_transport: Any = None, qdrant_client: Any = None,
                 available_ram: Any = None, workspace: str | None = None) -> None:
        self.settings = settings or load_settings()
        self.fake = fake_services_enabled() if fake is None else fake
        self.fake_ollama = fake_ollama or (FakeOllama() if self.fake and ollama_transport is None else None)
        transport = ollama_transport or (self.fake_ollama.transport if self.fake_ollama else None)
        self.ollama = OllamaClient(self.settings.ollama, transport=transport)
        self.available_ram = available_ram if available_ram is not None else ((lambda: None) if self.fake else None)
        self.jobs = JobManager()
        self.ws = Workspace(name=workspace or os.environ.get("SPIRE_WORKSPACE", "default"))
        self.store, self.qdrant_status = self._make_store(qdrant_client)
        self.report: PreflightReport | None = None
        self.ollama_status = "unknown"
        self.audit_cache: dict[str, AuditRecord] = {}
        self.records: dict[tuple[str, str], AuditRecord] = {}
        self.queues: list[AuditQueue] = []
        self.auditor: Auditor | None = None
        self.resume_job: Job | None = None            # the last auto-resume job (refresh_ollama)
        self._audit_lock = asyncio.Lock()
        self._ollama_lock = asyncio.Lock()

    # ------------------------------------------------------------------ services
    def _make_store(self, client: Any) -> tuple[QdrantStore, str]:
        if client is not None or self.fake:
            return QdrantStore.from_settings(self.settings, client=client, workspace=self.ws.name,
                                             fake=client is None), "ready" if client is not None else "memory"
        store = QdrantStore.from_settings(self.settings, workspace=self.ws.name)
        try:
            store.vector_size()
            return store, "ready"
        except Exception as e:  # noqa: BLE001 - any transport error: degrade to an in-memory index
            log.warning("Qdrant unreachable at %s (%s); using an in-memory index", self.settings.qdrant.url, e)
            return QdrantStore.from_settings(self.settings, workspace=self.ws.name, fake=True), "memory"

    async def aclose(self) -> None:
        await self.jobs.shutdown()
        await self.ollama.aclose()

    @property
    def audit_usable(self) -> bool:
        return bool(self.report and self.report.reachable and self.report.resolved_audit_model)

    @property
    def embed_usable(self) -> bool:
        r = self.report
        if not (r and r.reachable):
            return False
        embed_missing = normalize_model_name(self.settings.ollama.models.embed) in map(normalize_model_name,
                                                                                         r.missing_models)
        dim_ok = not any(c.name == "embed_dim" and c.status == "fail" for c in r.checks)
        return not embed_missing and dim_ok and r.indexing_enabled

    def embedder(self) -> OllamaEmbedder | None:
        return OllamaEmbedder(self.ollama, self.settings.ollama) if self.embed_usable else None

    async def refresh_ollama(self) -> PreflightReport:
        """Run the preflight; on a transition to usable, resume parked audits and backfill embeddings."""
        self.resume_job = None
        async with self._ollama_lock:
            was_audit, was_embed = self.audit_usable, self.embed_usable
            self.report = await run_preflight(self.settings, self.ollama, qdrant=QdrantProbe(self.store.client),
                                              available_ram=self.available_ram)
            self.ollama_status = self.report.status
            self._configure_auditor()
        if self.embed_usable and not was_embed:
            await self.backfill()
        if self.audit_usable and not was_audit and self.settings.ollama.queue.auto_resume and self.pending_count():
            self.resume_job = self.resume()
        return self.report

    async def backfill(self) -> int:
        emb = self.embedder()
        if emb is None or self.store.vector_size() is None:
            return 0
        try:
            n = await self.store.backfill(emb)
        except Exception as e:  # noqa: BLE001 - stays pending; retried on the next transition
            log.warning("embedding backfill failed: %s", e)
            return 0
        if n:
            self.ws.index_rev += 1
        if self.ws.index is not None and n:
            self.ws.index.update(indexed=self.ws.index.get("indexed", 0) + n,
                                 pending=max(0, self.ws.index.get("pending", 0) - n), status="indexed")
        return n

    # ------------------------------------------------------------------ workspace
    def require_batch1(self) -> tuple[Batch1Model, SpireGraph]:
        if self.ws.model is None or self.ws.sg is None:
            raise Conflict("upload Batch 1 first (POST /api/batches/1)")
        return self.ws.model, self.ws.sg

    def require_batch2(self) -> Batch2Result:
        self.require_batch1()
        if self.ws.b2 is None:
            raise Conflict("upload a Batch 2 migration first (POST /api/batches/2)")
        return self.ws.b2

    def event(self, event_id: str) -> MutationEvent:
        try:
            return self.require_batch2().event(event_id)
        except KeyError:
            raise NotFound(f"unknown event {event_id!r}") from None

    def node(self, node_id: str) -> dict:
        _, sg = self.require_batch1()
        if node_id not in sg:
            raise NotFound(f"unknown node {node_id!r}")
        return sg.node(node_id)

    def radius(self, event_id: str, *, max_hops: int = MAX_HOPS, decay: float = DECAY,
               data_paths: bool = False) -> BlastRadius:
        ev = self.event(event_id)
        key = (event_id, max_hops, round(decay, 6), data_paths)
        if key not in self.ws.radii:
            model, sg = self.require_batch1()
            self.ws.radii[key] = blast_radius(sg, model, ev, max_hops=max_hops, decay=decay, data_paths=data_paths)
        return self.ws.radii[key]

    def _configure_auditor(self) -> None:
        if self.auditor is None:
            return
        r = self.report
        self.auditor.client = self.ollama if self.audit_usable else None
        if r and r.resolved_audit_model:
            self.auditor.audit_model = r.resolved_audit_model
            self.auditor.model_digest = r.digests.get(r.resolved_audit_model, "")

    # ------------------------------------------------------------------ ingestion
    async def ingest_batch1(self, job: Job, sources: list[SqlSourceFile], code: list[CodeSource] | None = None,
                            skipped: list[dict[str, str]] | None = None) -> dict[str, Any]:
        code = list(code or [])
        batches = sum(len(split_go_batches(s).batches) for s in sources)
        await job.emit("stage", {"stage": "split", "files": len(sources), "batches": batches,
                                 "code_files": len(code)})
        for sk in skipped or []:
            await job.emit("warning", {"message": f"{sk['file']}: skipped ({sk['reason']})"})
        model = await asyncio.to_thread(load_batch1, [*sources, *code], code=self.settings.code)
        cat = model.catalog
        await job.emit("stage", {"stage": "catalog", "tables": len(cat.tables),
                                 "programs": len(cat.programs), "synonyms": len(cat.synonyms)})
        unresolved = sum(len(pl.unresolved) for pl in model.programs.values())
        await job.emit("stage", {"stage": "resolve", "programs": len(model.programs), "unresolved": unresolved})
        await job.emit("stage", {"stage": "lineage", "statements": sum(len(pl.statements)
                                                                         for pl in model.programs.values())})
        app = model.app
        if app:
            kinds = Counter(n.kind for n in app.nodes.values())
            await job.emit("stage", {"stage": "scan_code", "files": len(code), "objects": len(app.nodes),
                                     "refs": len(app.refs), **{k: kinds.get(k, 0) for k in sorted(APP_KINDS)}})
        else:
            await job.emit("stage", {"stage": "scan_code", "status": "skipped",
                                     "reason": "no application files" if not code else "no data access found"})
        sg = await asyncio.to_thread(build_graph, model)
        await job.emit("stage", {"stage": "graph", "nodes": sg.g.number_of_nodes(), "edges": sg.g.number_of_edges()})
        await asyncio.to_thread(rank_graph, sg)
        top = max(sg.nodes_of("table"), key=lambda n: sg.node(n).get("hits_authority") or 0, default=None)
        await job.emit("stage", {"stage": "hits", "top_authority": top})
        for w in model.warnings:
            await job.emit("warning", {"message": w})

        # swap the workspace in only once everything above succeeded
        self.ws.sources1, self.ws.code1, self.ws.model, self.ws.sg = list(sources), code, model, sg
        self.ws.warnings1 = list(model.warnings)
        self.ws.b2, self.ws.sources2, self.ws.radii = None, [], {}
        self.records.clear()
        self.queues.clear()
        self.auditor = Auditor(self.settings.ollama, None, sg, model, cache=self.audit_cache)
        self._configure_auditor()
        self.ws.counts = self.counts()
        await job.emit("counts", self.ws.counts)

        emb = self.embedder()
        await job.emit("stage", {"stage": "embed", "status": "running" if emb else "skipped",
                                 **({} if emb else {"reason": self._embed_skip_reason()})})
        idx = await self._index(sg, model, emb)
        self.ws.index_rev += 1
        self.ws.vector_maps.clear()
        await job.emit("stage", {"stage": "index", **idx})
        return {"counts": self.ws.counts, "warnings": len(model.warnings), "index": idx}

    def _embed_skip_reason(self) -> str:
        if not (self.report and self.report.reachable):
            return "ollama offline"
        if not self.report.indexing_enabled:
            return "qdrant indexing disabled"
        return "embedding model unavailable"

    async def _index(self, sg: SpireGraph, model: Batch1Model, emb: OllamaEmbedder | None) -> dict[str, Any]:
        if self.report is not None and not self.report.indexing_enabled and self.qdrant_status == "ready":
            self.ws.index = {"status": "skipped", "reason": "qdrant indexing disabled (dimension mismatch)"}
            return self.ws.index
        try:
            rep = await self.store.index_graph(sg, model, emb)
        except DimensionMismatch as e:
            self.ws.index = {"status": "skipped", "reason": str(e)}
            return self.ws.index
        except Exception as e:  # noqa: BLE001 - Qdrant went away mid-run
            log.warning("indexing failed: %s", e)
            self.ws.index = {"status": "skipped", "reason": f"{type(e).__name__}: {e}"}
            return self.ws.index
        self.ws.index = {"status": "indexed" if rep.pending == 0 else "pending_embeddings", "objects": rep.objects,
                         "points": rep.points, "indexed": rep.indexed, "pending": rep.pending,
                         "removed": rep.removed, "notice": rep.notice}
        return self.ws.index

    async def ingest_batch2(self, job: Job, sources: list[SqlSourceFile]) -> dict[str, Any]:
        model, sg = self.require_batch1()
        batches = sum(len(split_go_batches(s).batches) for s in sources)
        await job.emit("stage", {"stage": "split", "files": len(sources), "batches": batches})
        res = await asyncio.to_thread(extract_events, model, sources)
        self.ws.b2, self.ws.sources2, self.ws.radii = res, list(sources), {}
        self.records.clear()
        self.queues.clear()
        blockers = 0
        for ev in res.events:
            blockers += len(self.radius(ev.id).blockers)
        await job.emit("stage", {"stage": "events", "events": len(res.events), "blockers": blockers})
        for w in res.warnings:
            await job.emit("warning", {"message": w})
        await job.emit("counts", {"events": len(res.events), "blockers": blockers,
                                  "unresolved": sum(not e.resolved for e in res.events)})
        return {"events": [e.id for e in res.events], "warnings": len(res.warnings)}

    # ------------------------------------------------------------------ views
    def counts(self) -> dict[str, int]:
        model, sg = self.require_batch1()
        nc = sg.node_counts()
        ec = sg.edge_counts()
        ocols = Counter(sg.node(n).get("ocol_kind") for n in sg.nodes_of("ocol"))
        return {"files": len(self.ws.sources1), "tables": nc.get("table", 0), "columns": nc.get("column", 0),
                "views": nc.get("view", 0), "procs": nc.get("proc", 0), "funcs": nc.get("func", 0),
                "triggers": nc.get("trigger", 0), "constraints": nc.get("constraint", 0),
                "synonyms": nc.get("synonym", 0), "ocols": nc.get("ocol", 0),
                "result_set_columns": ocols.get("result_set", 0), "output_params": ocols.get("output_param", 0),
                "call_edges": ec.get("exec_by", 0), "nodes": sg.g.number_of_nodes(),
                "edges": sg.g.number_of_edges(), "warnings": len(model.warnings),
                "code_files": len(self.ws.code1), "cs_classes": nc.get("cs_class", 0),
                "cs_methods": nc.get("cs_method", 0), "py_modules": nc.get("py_module", 0),
                "py_classes": nc.get("py_class", 0), "py_functions": nc.get("py_function", 0),
                "app_edges": sum(ec.get(k, 0) for k in APP_EDGES)}

    def event_summaries(self) -> list[dict[str, Any]]:
        out = []
        for ev in self.require_batch2().events:
            br = self.radius(ev.id)
            d = ev.to_dict()
            d.update(blockers=len(br.blockers), impacted=len(br.nodes),
                     hard=sum(n.severity == "hard" for n in br.nodes.values()))
            out.append(d)
        return out

    def blast_radius_doc(self, event_id: str, **params: Any) -> dict[str, Any]:
        _, sg = self.require_batch1()
        br = self.radius(event_id, **params)
        d = br.to_dict(sg)
        for bucket in d["hops"].values():
            for n in bucket:
                rec = self.records.get((event_id, n["node_id"]))
                n["audit"] = self._audit_badge(rec)
        return d

    def graph_view(self, event_id: str, *, layers: list[str], path_kinds: list[str], severities: list[str],
                   via: bool, **params: Any) -> dict[str, Any]:
        """Graph-ready nodes / edges and Mermaid text of a blast radius (§11.1)."""
        _, sg = self.require_batch1()
        br = self.radius(event_id, **params)
        view = graph_view(sg, br, lambda n: verdict_severity(self.records.get((event_id, n))), layers=layers,
                          path_kinds=path_kinds, severities=severities, via=via)
        view["params"] = {**br.params, "layers": layers, "path_kinds": path_kinds, "severities": severities,
                          "via": via}
        return view

    def vector_map(self, event_id: str, *, related: int, limit: int) -> dict[str, Any]:
        """2D projection of the radius and its semantic neighbours (§11.2). Always a payload: degraded cases
        carry ``points: []`` and a ``notice``."""
        br = self.radius(event_id)
        cfg = self.settings.vector_map
        key = (event_id, self.ws.index_rev, related, limit, len(self.records))
        if key in self.ws.vector_maps:
            return self.ws.vector_maps[key]
        idx = self.ws.index or {}
        if idx.get("status") == "skipped" or not idx.get("objects"):
            why = idx.get("reason") or "nothing was indexed"
            return {"event_id": event_id, "points": [], "clusters": [], "explained_variance": [0.0, 0.0],
                    "missing": [], "notice": f"The vector index is empty ({why}): the map needs indexed objects."}
        members: list[dict[str, Any]] = []
        for imp in sorted(br.nodes.values(), key=lambda n: (n.hop, -n.impact, n.node_id)):
            sev = verdict_severity(self.records.get((event_id, imp.node_id)))
            members.append({"node_id": imp.node_id, "in_radius": True, "hop": imp.hop, "role": "radius",
                            "severity": sev[0] if sev else imp.severity})
        for b in br.blockers:
            members.append({"node_id": b.node_id, "in_radius": False, "hop": 0, "role": "blocker",
                            "severity": "blocker"})
        target = br.event.target
        kind, _, canon = target.partition(":")
        seed_table = f"table:{canon.rsplit('.', 1)[0]}" if kind == "column" else target
        if all(m["node_id"] != seed_table for m in members):
            members.append({"node_id": seed_table, "in_radius": False, "hop": 0, "role": "seed", "severity": None})
        try:
            out = build_vector_map(event_id, members, self.store, related=related, limit=limit,
                                   coupling_threshold=cfg.coupling_threshold, max_clusters=cfg.max_clusters,
                                   seed=cfg.seed)
        except Exception as e:  # noqa: BLE001 - Qdrant went away: the map degrades, the API does not fail
            log.warning("vector map failed: %s", e)
            return {"event_id": event_id, "points": [], "clusters": [], "explained_variance": [0.0, 0.0],
                    "missing": [], "notice": f"The vector index is unavailable ({type(e).__name__})."}
        out["params"] = {"related": related, "limit": limit, "coupling_threshold": cfg.coupling_threshold}
        self.ws.vector_maps[key] = out
        return out

    @staticmethod
    def _audit_badge(rec: AuditRecord | None) -> dict[str, Any] | None:
        if rec is None:
            return None
        return {"status": rec.status, "severity": rec.verdict.severity if rec.verdict else None,
                "confidence": rec.verdict.confidence if rec.verdict else None, "cached": rec.cached,
                "error": (rec.error or {}).get("kind")}

    def summary(self) -> dict[str, Any]:
        model, sg = self.require_batch1()
        flags = {k: sum(bool(sg.node(n).get(k)) for n in sg.nodes_of(*PROGRAM_KINDS)) for k in FLAG_KEYS}

        def top(attr: str, kinds: tuple[str, ...], k: int = 5) -> list[dict[str, Any]]:
            ids = sorted(sg.nodes_of(*kinds), key=lambda n: (-(sg.node(n).get(attr) or 0.0), n))[:k]
            return [{"node_id": n, "score": round(sg.node(n).get(attr) or 0.0, 6)} for n in ids]

        out: dict[str, Any] = {
            "workspace": self.ws.name, "counts": self.ws.counts, "flags": flags,
            "top_authority": top("hits_authority", ("table", "column", "func", "view")),
            "top_hub": top("hits_hub", PROGRAM_KINDS), "warnings": self.ws.warnings1[:50],
            "index": self.ws.index, "events": None, "performance": self.performance(),
        }
        if self.ws.b2 is not None:
            out["events"] = [{"id": e["id"], "type": e["type"], "target": e["target"], "blockers": e["blockers"],
                              "impacted": e["impacted"]} for e in self.event_summaries()]
        return out

    def performance(self) -> dict[str, Any]:
        """Per-model averages and p95 over the audits of this process (§9.8 performance ledger)."""
        by_model: dict[str, list[AuditRecord]] = {}
        for rec in self.audit_cache.values():
            if rec.source == "llm":
                by_model.setdefault(rec.model, []).append(rec)
        out = {}
        for m, recs in by_model.items():
            row: dict[str, Any] = {"audits": len(recs)}
            for attr in ("prompt_eval_count", "eval_count", "prompt_ms", "eval_ms"):
                vals = sorted(v for r in recs if (v := getattr(r, attr)) is not None)
                if vals:
                    row[attr] = {"avg": round(statistics.fmean(vals), 1),
                                 "p95": vals[min(len(vals) - 1, int(round(0.95 * (len(vals) - 1))))]}
            out[m] = row
        return out

    def node_card(self, node_id: str) -> dict[str, Any]:
        n = self.node(node_id)
        _, sg = self.require_batch1()
        card = _jsonify({k: v for k, v in n.items() if k != "definition"})
        card["has_definition"] = bool(n.get("definition"))
        card["payload"] = {k: v for k, v in (self.store.get(node_id) or {}).items() if k not in ("text",)} or None
        rel: dict[str, set[str]] = {}
        for u, v, d in sg.g.in_edges(node_id, data=True):
            rel.setdefault(f"in:{d.get('kind')}", set()).add(u)
        for u, v, d in sg.g.out_edges(node_id, data=True):
            rel.setdefault(f"out:{d.get('kind')}", set()).add(v)
        card["neighbors"] = {k: sorted(v) for k, v in sorted(rel.items())}
        card["related"] = self.related(node_id)
        return card

    def related(self, node_id: str, k: int = 6) -> list[dict[str, Any]]:
        """Programs sharing the most columns/tables with this one (one-mode projection, §2)."""
        _, sg = self.require_batch1()
        kind = sg.node(node_id).get("kind")
        if kind not in PROGRAM_KINDS:
            return []
        mine = set(sg.providers(node_id, "reads")) | set(sg.consumers(node_id, "writes"))
        scores: Counter[str] = Counter()
        for e in mine:
            for other in set(sg.consumers(e, "reads")) | set(sg.providers(e, "writes")):
                if other != node_id and sg.node(other).get("kind") in PROGRAM_KINDS:
                    scores[other] += 1
        return [{"node_id": o, "shared": c} for o, c in sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:k]]

    def _app_highlights(self, br: BlastRadius, node_id: str) -> list[dict[str, Any]]:
        """Lines of an application candidate that touch the event (§4.8): the ``app_*`` edges from the
        affected values or the SQL nodes on its paths, plus the evidence lines of its flags."""
        _, sg = self.require_batch1()
        imp = br.node(node_id)
        sources = set(br.affected) | {br.event.target} | {n for p in imp.paths for n in p.nodes if n != node_id}
        hl: dict[int, list[dict]] = {}
        for u, _, k, d in sg.g.in_edges(node_id, keys=True, data=True):
            if k in APP_EDGES and u in sources:
                text = d.get("property") or d.get("column") or d.get("api") or k
                for line in sorted(d.get("lines") or ()):
                    hl.setdefault(line, []).append({"text": f"{k}: {text}", "alias": None, "binds_to": [u],
                                                    "clause": d.get("mapping") or d.get("confidence_source")})
        for flag, lines in sorted(imp.evidence.items()):
            for line in sorted(lines):
                hl.setdefault(line, []).append({"text": flag, "alias": None, "binds_to": [br.event.target],
                                                "clause": "flag"})
        return [{"line": ln, "bindings": b} for ln, b in sorted(hl.items())]

    def source(self, node_id: str, event_id: str | None = None) -> dict[str, Any]:
        n = self.node(node_id)
        text = n.get("definition") or n.get("computed_expr") or n.get("expression") or ""
        start = int(n.get("start_line") or 1)
        out: dict[str, Any] = {"node_id": node_id, "source_file": n.get("source_file"), "start_line": start,
                               "end_line": n.get("end_line"), "language": n.get("language") or "sql",
                               "lines": [{"n": start + i, "text": t} for i, t in enumerate(str(text).split("\n"))],
                               "highlights": []}
        if event_id is not None:
            br = self.radius(event_id)
            ev = br.event
            out["event"] = {"id": ev.id, "statement": ev.statement, "source_file": ev.source_file,
                            "start_line": ev.start_line}
            if node_id in br and n.get("kind") in APP_KINDS:
                out["highlights"] = self._app_highlights(br, node_id)
                rec = self.records.get((event_id, node_id))
                if rec is not None:
                    out["audit"] = rec.model_dump(mode="json")
            elif node_id in br:
                hl: dict[int, list[dict]] = {}
                for r in br.node(node_id).resolved_refs:
                    if r.get("line") is not None:
                        hl.setdefault(r["line"], []).append({"text": r["text"], "alias": r.get("alias"),
                                                             "binds_to": r["binds_to"], "clause": r.get("clause")})
                out["highlights"] = [{"line": ln, "bindings": b} for ln, b in sorted(hl.items())]
                rec = self.records.get((event_id, node_id))
                if rec is not None:
                    out["audit"] = rec.model_dump(mode="json")
        return out

    def call_graph(self, node_id: str, depth: int = 3) -> dict[str, Any]:
        """Callee tree (what this proc executes) and caller tree, with per-call arg / output bindings."""
        self.node(node_id)
        _, sg = self.require_batch1()

        def calls(nid: str, d: int, seen: frozenset[str], down: bool) -> list[dict[str, Any]]:
            if d <= 0:
                return []
            out = []
            nxt = sg.providers(nid, "exec_by") if down else sg.consumers(nid, "exec_by")
            for other in sorted(nxt):
                e = sg.edge(other, nid, "exec_by") if down else sg.edge(nid, other, "exec_by")
                sites = [{"line": s.get("line"), "in_try": s.get("in_try"), "return_var": s.get("return_var"),
                          "insert_exec_target": s.get("insert_exec_target"),
                          "output_bindings": s.get("output_bindings") or {},
                          "arg_bindings": s.get("arg_bindings") or {}} for s in (e or {}).get("sites") or []]
                child = {"node_id": other, "name": sg.node(other).get("name"), "sites": sites,
                         "cycle": other in seen}
                child["children"] = [] if other in seen else calls(other, d - 1, seen | {other}, down)
                out.append(child)
            return out

        root = frozenset({node_id})
        return {"node_id": node_id, "name": sg.node(node_id).get("name"), "depth": depth,
                "callees": calls(node_id, depth, root, True), "callers": calls(node_id, depth, root, False)}

    # ------------------------------------------------------------------ audits
    def require_auditor(self) -> Auditor:
        self.require_batch1()
        assert self.auditor is not None
        return self.auditor

    async def audit_one(self, event_id: str, node_id: str, emit: Emit, *, refresh: bool = False) -> AuditRecord:
        br = self.radius(event_id)
        if node_id not in br:
            raise NotFound(f"{node_id} is not in the blast radius of {event_id}")
        auditor = self.require_auditor()
        req = auditor.prepare(br, node_id)
        if refresh:
            self.audit_cache.pop(req.cache_key, None)
        rec = await auditor.run(req, emit, br=br)
        self.records[(event_id, node_id)] = rec
        return rec

    async def audit_all(self, job: Job, event_id: str, node_ids: list[str] | None = None) -> dict[str, Any]:
        br = self.radius(event_id)
        unknown = [n for n in node_ids or [] if n not in br]
        if unknown:
            raise NotFound(f"not in the blast radius of {event_id}: {', '.join(unknown)}")
        q = AuditQueue(self.require_auditor(), emit=job.emit)
        self.queues.append(q)
        q.submit(br, node_ids)
        async with self._audit_lock:
            recs = await q.run()
        return self._store_records(recs, q)

    def _store_records(self, recs: list[AuditRecord], q: AuditQueue) -> dict[str, Any]:
        for r in recs:
            self.records[(r.event_id, r.node_id)] = r
        c = Counter(r.status for r in recs)
        return {"records": len(recs), "by_status": dict(c), "pending": len(q.pending)}

    def pending_count(self) -> int:
        return sum(len(q.pending) for q in self.queues)

    async def _resume_work(self, job: Job) -> dict[str, Any]:
        total: Counter[str] = Counter()
        n = 0
        async with self._audit_lock:
            for q in self.queues:
                if not q.pending:
                    continue
                q.emit = job.emit
                recs = await q.resume()
                res = self._store_records(recs, q)
                n += res["records"]
                total.update(res["by_status"])
        return {"records": n, "by_status": dict(total), "pending": self.pending_count()}

    def resume(self) -> Job:
        job = self.jobs.create("audit-resume")
        return self.jobs.start(job, self._resume_work)

    def queue_snapshot(self) -> dict[str, Any]:
        agg: dict[str, list[dict[str, str]]] = {k: [] for k in ("queued", "running", "done", "pending_ollama",
                                                                 "failed")}
        for q in self.queues:
            ev_of = {it.req.node_id: it.req.event_id for it in [*q._items, *q._pending]}
            ev_of.update({r.node_id: r.event_id for r in q.records.values()})
            for state, ids in q.snapshot().items():
                agg[state] += [{"event_id": ev_of.get(n, ""), "node_id": n} for n in ids]
        return {"ollama": self.ollama_status, "audit_model": self.auditor.audit_model if self.auditor else None,
                "counts": {k: len(v) for k, v in agg.items()}, **agg}

    def audit_records(self, event_id: str) -> list[dict[str, Any]]:
        self.event(event_id)
        return [r.model_dump(mode="json") for (e, _), r in sorted(self.records.items()) if e == event_id]

    # ------------------------------------------------------------------ health
    def health(self) -> dict[str, Any]:
        return {"api": "ok", "qdrant": self.qdrant_status, "ollama": self.ollama_status, "workspace": self.ws.name,
                "fake_services": self.fake, "batch1": self.ws.model is not None, "batch2": self.ws.b2 is not None,
                "audit_model": self.report.resolved_audit_model if self.report else None,
                "pending_audits": self.pending_count(),
                "pending_embeddings": (self.ws.index or {}).get("pending", 0)}

    def ollama_health(self) -> dict[str, Any]:
        rep = self.report.to_dict() if self.report else {"status": "unknown", "checks": []}
        rep["base_url"] = self.settings.ollama.url
        rep["settings"] = [{"key": k, "value": v, "source": s} for k, v, s in self.settings.describe()
                           if k.startswith("ollama.")]
        return rep


__all__ = ["AppState", "Conflict", "NotFound", "Workspace"]
