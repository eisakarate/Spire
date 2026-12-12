"""Qdrant hybrid store for Spire objects (PLAN.md §4.5, §9.6 dimension guard, §9.7 degraded mode).

One point per object chunk in collection ``spire_objects`` (768-dim, Cosine):

- **programs** (views, procs, functions, triggers): the §4.5 payload: reads/writes tables and columns, read
  functions and views, called / calling procs, params, flags, HITS scores;
- **tables** and **synonyms**, so exact identifier search can return them (a synonym carries its ``target``);
- **application code** (§10.5): ``CS_CLASS``, ``CS_METHOD``, ``PY_MODULE``, ``PY_CLASS``, ``PY_FUNC``, with
  ``reads_tables`` / ``writes_tables`` / ``reads_columns`` / ``calls_procs`` filled from the ``app_*`` edges,
  ``orm_framework`` (the data-access framework tags: ``ef_core``, ``dapper``, ``sqlalchemy`` …) and ``parent``.
  ``object_name`` is the qualified name as written (case kept). Every point carries ``language``
  (``sql`` | ``csharp`` | ``python``).

Point id = ``uuid5(node_id)`` for chunk 0 (``node_id#n`` for later chunks, prefixed ``<workspace>/`` outside
the default workspace), so re-ingesting is an idempotent upsert; points of objects or chunks that no longer
exist are removed.

Search modes:

- ``exact``: canonical identifier match on ``object_name`` (``[dbo].[syn_Orders]`` ≡ ``dbo.syn_orders``); a
  synonym is returned together with its target;
- ``semantic``: query embedding (``search_query:``) over ``embed_status = indexed`` points;
- ``lexical``: token match over names and definitions, ranked by match count, then HITS (the fallback when
  embeddings are unavailable);
- ``hybrid`` (default): exact hits first, then semantic, or lexical with a notice if semantic is unavailable.

When the embedder fails (Ollama offline / model missing) points are still written, with a placeholder vector
and ``embed_status = pending_embeddings``; ``backfill`` embeds them later.
"""

from __future__ import annotations

import logging
import uuid
import warnings
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any, Literal

from qdrant_client import QdrantClient, models

from spire.graph.model import SpireGraph
from spire.sql.identifiers import parse_object_name
from spire.vector.embedder import Embedder, chunk_definition
from spire.vector.fake import tokens

log = logging.getLogger(__name__)

NAMESPACE = uuid.UUID("5f1c9a52-3c51-4d0e-9a8e-6c1d2b7f0e11")
INDEXED = "indexed"
PENDING = "pending_embeddings"

APP_OBJECT_TYPES = {"cs_class": "CS_CLASS", "cs_method": "CS_METHOD", "py_module": "PY_MODULE",
                    "py_class": "PY_CLASS", "py_function": "PY_FUNC"}
OBJECT_TYPES = {"table": "TABLE", "view": "VIEW", "proc": "PROC", "trigger": "TRIGGER", "func": "FUNC",
                "synonym": "SYNONYM", **APP_OBJECT_TYPES}
PROGRAM_KINDS = ("view", "proc", "func", "trigger")
LANGUAGES = ("sql", "csharp", "python")
KEYWORD_FIELDS = ("object_type", "func_type", "reads_tables", "writes_tables", "reads_columns", "reads_functions",
                  "reads_views", "calls_procs", "called_by", "workspace", "node_id", "object_name", "embed_status",
                  "language", "orm_framework", "parent")
FLAG_FIELDS = ("has_select_star", "has_dynamic_sql", "uses_temp_tables", "uses_table_vars", "has_insert_exec",
               "has_positional_insert", "uses_synonyms", "has_try_catch", "is_schemabound")
# short names accepted by the API's ``flags=`` filter (§4.7)
FLAG_ALIASES = {"select_star": "has_select_star", "dynamic_sql": "has_dynamic_sql", "temp_tables": "uses_temp_tables",
                "table_vars": "uses_table_vars", "insert_exec": "has_insert_exec",
                "positional_insert": "has_positional_insert", "synonyms": "uses_synonyms",
                "try_catch": "has_try_catch", "schemabound": "is_schemabound"}
_ROW_MATCH = frozenset({"join", "where", "on", "from"})

SearchMode = Literal["hybrid", "exact", "semantic", "lexical"]


class DimensionMismatch(RuntimeError):
    """The collection exists with another vector size (§9.6). It is never recreated automatically."""


# ------------------------------------------------------------------------------------------ payloads
def _short(node_id: str) -> str:
    return node_id.split(":", 1)[1]


def _table_of_column(col_id: str) -> str:
    return _short(col_id).rsplit(".", 1)[0]


@dataclass
class ObjectDoc:
    """One object to index: its payload (without chunk fields) and its definition."""

    node_id: str
    payload: dict[str, Any]
    definition: str
    start_line: int

    def embed_header(self) -> str:
        p = self.payload
        head = [f"{p['object_type']} {p['object_name']}"]
        if p.get("language") not in (None, "sql"):
            head.append(f"language: {p['language']}")
            if p.get("orm_framework"):
                head.append(f"frameworks: {', '.join(p['orm_framework'])}")
            if p.get("parent"):
                head.append(f"in: {_short(p['parent'])}")
        if p.get("func_type"):
            head.append(f"function type: {p['func_type']}")
        for key, label in (("params", "parameters"), ("reads_tables", "reads"), ("writes_tables", "writes"),
                           ("reads_functions", "uses functions"), ("reads_views", "uses views"),
                           ("calls_procs", "calls"), ("called_by", "called by")):
            if p.get(key):
                head.append(f"{label}: {', '.join(p[key])}")
        if p.get("target_name"):
            head.append(f"synonym for: {p['target_name']}")
        return "\n".join(head)


def _program_payload(sg: SpireGraph, n: str, model: Any = None) -> dict[str, Any]:
    d = sg.node(n)
    reads_cols: set[str] = set()
    col_clauses: dict[str, set[str]] = {}
    obj_tables: set[str] = set()
    reads_funcs: set[str] = set()
    reads_views: set[str] = set()
    for u, _, k, e in sg.g.in_edges(n, keys=True, data=True):
        kind = u.split(":", 1)[0]
        if k == "reads":
            if kind == "column":
                reads_cols.add(_short(u))
                col_clauses.setdefault(_table_of_column(u), set()).update(e.get("clauses") or ())
            elif kind == "table":
                obj_tables.add(_short(u))
        elif k in ("references", "invokes"):
            if kind == "func":
                reads_funcs.add(_short(u))
            elif kind == "view":
                reads_views.add(_short(u))
    writes_cols: set[str] = set()
    writes_tables: set[str] = set()
    for _, v, k in sg.g.out_edges(n, keys=True):
        if k != "writes":
            continue
        kind = v.split(":", 1)[0]
        if kind == "column":
            writes_cols.add(_short(v))
            writes_tables.add(_table_of_column(v))
        elif kind == "table":
            writes_tables.add(_short(v))
    # A table counts as read when the program consumes its values. A DML target whose columns are only used
    # to match rows (JOIN / WHERE keys of an UPDATE ... FROM) is a write, not a read.
    reads_tables = set()
    for t in obj_tables | set(col_clauses):
        if t in writes_tables and col_clauses.get(t, set()) <= _ROW_MATCH:
            continue
        reads_tables.add(t)
    params = []
    for p in d.get("params") or ():
        s = f"{p['name']} {p.get('data_type') or ''}".strip()
        if p.get("direction") == "out":
            s += " output"
        if p.get("readonly"):
            s += " readonly"
        params.append(s)
    literal: list[str] = []
    prog = getattr(model, "programs", {}).get(n) if model is not None else None
    for dyn in getattr(prog, "dynamic", None) or ():
        literal += [m for m in getattr(dyn, "literal_mentions", ()) or () if m not in literal]
    payload: dict[str, Any] = {
        "reads_tables": sorted(reads_tables), "writes_tables": sorted(writes_tables),
        "reads_columns": sorted(reads_cols), "writes_columns": sorted(writes_cols),
        "reads_functions": sorted(reads_funcs), "reads_views": sorted(reads_views),
        "calls_procs": sorted(_short(c) for c in sg.providers(n, "exec_by")),
        "called_by": sorted(_short(c) for c in sg.consumers(n, "exec_by")),
        "params": params, "literal_mentions": sorted(literal),
    }
    for f in FLAG_FIELDS:
        payload[f] = bool(d.get("schemabound" if f == "is_schemabound" else f, False))
    return payload


def _app_payload(sg: SpireGraph, n: str) -> dict[str, Any]:
    """§4.5 lists of an application node, from its ``app_*`` edges (SQL → app)."""
    reads_tables: set[str] = set()
    reads_cols: set[str] = set()
    reads_views: set[str] = set()
    writes_tables: set[str] = set()
    writes_cols: set[str] = set()
    procs: set[str] = set()
    for u, _, k in sg.g.in_edges(n, keys=True):
        kind = u.split(":", 1)[0]
        if k in ("app_reads", "app_maps_entity"):
            if kind == "table":
                reads_tables.add(_short(u))
            elif kind == "column":
                reads_cols.add(_short(u))
                reads_tables.add(_table_of_column(u))
            elif kind == "view":
                reads_views.add(_short(u))
            elif kind == "ocol":
                reads_cols.add(_short(u))
        elif k == "app_writes":
            if kind == "column":
                writes_cols.add(_short(u))
                writes_tables.add(_table_of_column(u))
            elif kind == "table":
                writes_tables.add(_short(u))
        elif k == "app_calls_proc":
            procs.add(_short(u))
    d = sg.node(n)
    payload: dict[str, Any] = {
        "reads_tables": sorted(reads_tables), "writes_tables": sorted(writes_tables),
        "reads_columns": sorted(reads_cols), "writes_columns": sorted(writes_cols), "reads_functions": [],
        "reads_views": sorted(reads_views), "calls_procs": sorted(procs), "called_by": [],
        "params": [d["signature"]] if d.get("signature") else [], "literal_mentions": [],
        "orm_framework": sorted(d.get("framework_tags") or ()), "parent": d.get("parent"),
        "class_role": d.get("class_role"), "needs_review": bool(d.get("needs_review")),
    }
    payload.update({f: False for f in FLAG_FIELDS})
    return payload


def build_documents(sg: SpireGraph, model: Any = None, *, workspace: str = "default") -> list[ObjectDoc]:
    """Index documents for every program, table and synonym of a ranked graph (``model`` is optional and only
    adds dynamic-SQL ``literal_mentions``)."""
    docs: list[ObjectDoc] = []
    for n in sorted(sg.nodes_of(*OBJECT_TYPES)):
        d = sg.node(n)
        if d.get("external"):
            continue
        kind = d["kind"]
        app = kind in APP_OBJECT_TYPES
        base: dict[str, Any] = {
            "node_id": n, "object_name": _short(n) if app else d.get("name") or _short(n),
            "object_type": OBJECT_TYPES[kind], "language": d.get("language") or "sql",
            "orm_framework": [], "parent": None,
            "func_type": d.get("func_type"), "schema": d.get("schema"),
            "source_file": d.get("source_file"), "start_line": d.get("start_line"), "end_line": d.get("end_line"),
            "hits_authority": float(d.get("hits_authority") or 0.0), "hits_hub": float(d.get("hits_hub") or 0.0),
            "workspace": workspace,
        }
        if app:
            base.update(_app_payload(sg, n))
        elif kind in PROGRAM_KINDS:
            base.update(_program_payload(sg, n, model))
        else:
            base.update({k: [] for k in ("reads_tables", "writes_tables", "reads_columns", "writes_columns",
                                         "reads_functions", "reads_views", "calls_procs", "called_by", "params",
                                         "literal_mentions")})
            base.update({f: False for f in FLAG_FIELDS})
        if kind == "synonym":
            targets = sg.consumers(n, "resolves_to")
            base["target"] = targets[0] if targets else None
            base["target_name"] = d.get("target")
            base["resolved"] = bool(d.get("resolved"))
        definition = d.get("definition") or ""
        if kind == "synonym" and not definition:
            definition = f"CREATE SYNONYM {base['object_name']} FOR {d.get('target')}"
        docs.append(ObjectDoc(n, base, definition, int(d.get("start_line") or 1)))
    return docs


# ------------------------------------------------------------------------------------------ results
@dataclass
class SearchHit:
    node_id: str
    object_name: str
    object_type: str
    score: float
    match: Literal["exact", "synonym_target", "semantic", "lexical"]
    payload: dict[str, Any] = field(repr=False, default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        p = {k: v for k, v in self.payload.items() if k not in ("text", "chunk")}
        return {"node_id": self.node_id, "object_name": self.object_name, "object_type": self.object_type,
                "score": round(self.score, 6), "match": self.match, "payload": p}


@dataclass
class SearchResult:
    hits: list[SearchHit]
    mode: SearchMode                    # the mode that produced the non-exact hits
    notice: str | None = None

    def ids(self) -> list[str]:
        return [h.node_id for h in self.hits]


@dataclass
class IndexReport:
    objects: int = 0
    points: int = 0
    indexed: int = 0
    pending: int = 0
    removed: int = 0
    notice: str | None = None


@dataclass
class SearchFilters:
    """Payload filters. ``fields`` match keyword fields (a list value means "any of"); ``flags`` take
    field names or the §4.7 short names (``insert_exec``)."""

    types: Iterable[str] = ()
    languages: Iterable[str] = ()
    func_types: Iterable[str] = ()
    flags: Iterable[str] = ()
    fields: dict[str, str | list[str]] = field(default_factory=dict)
    min_hub: float | None = None

    def conditions(self) -> list[models.Condition]:
        must: list[models.Condition] = []
        if types := [t.upper() for t in self.types]:
            must.append(models.FieldCondition(key="object_type", match=models.MatchAny(any=types)))
        if languages := [x.lower() for x in self.languages]:
            if bad := set(languages) - set(LANGUAGES):
                raise ValueError(f"unknown language filter: {sorted(bad)}")
            must.append(models.FieldCondition(key="language", match=models.MatchAny(any=languages)))
        if func_types := list(self.func_types):
            must.append(models.FieldCondition(key="func_type", match=models.MatchAny(any=func_types)))
        for f in self.flags:
            key = FLAG_ALIASES.get(f, f)
            if key not in FLAG_FIELDS:
                raise ValueError(f"unknown flag filter: {f!r}")
            must.append(models.FieldCondition(key=key, match=models.MatchValue(value=True)))
        for key, val in self.fields.items():
            if isinstance(val, (list, tuple, set)):
                must.append(models.FieldCondition(key=key, match=models.MatchAny(any=list(val))))
            else:
                must.append(models.FieldCondition(key=key, match=models.MatchValue(value=val)))
        if self.min_hub is not None:
            must.append(models.FieldCondition(key="hits_hub", range=models.Range(gte=self.min_hub)))
        return must


# ------------------------------------------------------------------------------------------ store
def point_id(node_id: str, chunk: int = 0, workspace: str = "default") -> str:
    key = node_id if chunk == 0 else f"{node_id}#{chunk}"
    if workspace != "default":
        key = f"{workspace}/{key}"
    return str(uuid.uuid5(NAMESPACE, key))


class QdrantStore:
    def __init__(self, client: QdrantClient, collection: str = "spire_objects", dim: int = 768, *,
                 workspace: str = "default", chunk_tokens: int = 1500, chars_per_token: float = 3.0) -> None:
        self.client = client
        self.collection = collection
        self.dim = dim
        self.workspace = workspace
        self.chunk_tokens = chunk_tokens
        self.chars_per_token = chars_per_token

    @classmethod
    def in_memory(cls, **kw: Any) -> QdrantStore:
        return cls(QdrantClient(":memory:"), **kw)

    @classmethod
    def from_settings(cls, settings: Any, *, client: QdrantClient | None = None, workspace: str = "default",
                      fake: bool = False) -> QdrantStore:
        o = settings.ollama
        if client is None:
            client = QdrantClient(":memory:") if fake else QdrantClient(url=str(settings.qdrant.url), timeout=10)
        return cls(client, settings.qdrant.collection, o.models.embed_dim, workspace=workspace,
                   chunk_tokens=o.embed.chunk_tokens, chars_per_token=o.budget.chars_per_token)

    # -------------------------------------------------------------- collection
    def vector_size(self) -> int | None:
        if not self.client.collection_exists(self.collection):
            return None
        vectors = self.client.get_collection(self.collection).config.params.vectors
        if isinstance(vectors, dict):
            vectors = next(iter(vectors.values()))
        return int(vectors.size)

    def ensure_collection(self) -> bool:
        """Create the collection and its payload indexes if missing; True if it was created. Raises
        ``DimensionMismatch`` if it exists with another vector size (§9.6: never auto-recreated)."""
        size = self.vector_size()
        created = size is None
        if created:
            self.client.create_collection(
                self.collection, vectors_config=models.VectorParams(size=self.dim, distance=models.Distance.COSINE))
        elif size != self.dim:
            raise DimensionMismatch(
                f"collection {self.collection!r} has {size}-dim vectors but embed_dim={self.dim}; run "
                "`python -m scripts.setup_env --recreate-collection --yes` to rebuild it")
        schema = [(k, models.PayloadSchemaType.KEYWORD) for k in KEYWORD_FIELDS]
        schema += [(k, models.PayloadSchemaType.BOOL) for k in FLAG_FIELDS]
        schema += [("hits_hub", models.PayloadSchemaType.FLOAT), ("chunk", models.PayloadSchemaType.INTEGER)]
        with warnings.catch_warnings():          # local mode warns that payload indexes have no effect
            warnings.simplefilter("ignore")
            for key, typ in schema:
                self.client.create_payload_index(self.collection, key, field_schema=typ)
        return created

    def payload_indexes(self) -> dict[str, str]:
        info = self.client.get_collection(self.collection).payload_schema or {}
        return {k: str(getattr(v.data_type, "value", v.data_type)) for k, v in info.items()}

    # -------------------------------------------------------------- filters
    def _ws(self, extra: Iterable[models.Condition] = ()) -> models.Filter:
        return models.Filter(must=[models.FieldCondition(key="workspace", match=models.MatchValue(value=self.workspace)),
                                   *extra])

    def scroll(self, flt: models.Filter | None = None, *, with_vectors: bool = False) -> list[models.Record]:
        out: list[models.Record] = []
        offset = None
        while True:
            recs, offset = self.client.scroll(self.collection, scroll_filter=flt or self._ws(), limit=256,
                                              offset=offset, with_payload=True, with_vectors=with_vectors)
            out += recs
            if offset is None:
                return out

    def count(self, filters: SearchFilters | None = None) -> int:
        cond = filters.conditions() if filters else []
        return self.client.count(self.collection, count_filter=self._ws(cond), exact=True).count

    def find(self, filters: SearchFilters) -> list[str]:
        """Node ids (deduplicated over chunks, sorted) whose payload matches the filters."""
        return sorted({r.payload["node_id"] for r in self.scroll(self._ws(filters.conditions()))})

    def get(self, node_id: str) -> dict[str, Any] | None:
        recs = self.client.retrieve(self.collection, [point_id(node_id, 0, self.workspace)], with_payload=True)
        return recs[0].payload if recs else None

    # -------------------------------------------------------------- indexing
    def _placeholder(self) -> list[float]:
        v = [0.0] * self.dim
        v[0] = 1.0
        return v

    def _chunks(self, doc: ObjectDoc) -> list[tuple[int, int, int, str]]:
        chunks = chunk_definition(doc.definition, start_line=doc.start_line, chunk_tokens=self.chunk_tokens,
                                  chars_per_token=self.chars_per_token)
        return [(c.index, c.start_line, c.end_line, c.text) for c in chunks]

    async def index(self, docs: list[ObjectDoc], embedder: Embedder | None) -> IndexReport:
        """Upsert every document (chunked) and remove this workspace's stale points. ``embedder=None`` or an
        embedder failure writes the points as ``pending_embeddings``."""
        self.ensure_collection()
        rep = IndexReport(objects=len(docs))
        points: list[tuple[str, dict[str, Any], str]] = []      # (id, payload, embed text)
        for doc in docs:
            header = doc.embed_header()
            for idx, a, b, text in self._chunks(doc):
                payload = dict(doc.payload, chunk=idx, text=text)
                if idx:
                    payload.update(start_line=a, end_line=b)
                points.append((point_id(doc.node_id, idx, self.workspace), payload, f"{header}\n\n{text}"))
        vectors: list[list[float]] | None = None
        if embedder is not None and points:
            try:
                vectors = await embedder.embed_documents([t for _, _, t in points])
            except Exception as e:  # noqa: BLE001 - any embedder failure means degraded mode
                rep.notice = f"embeddings unavailable ({type(e).__name__}: {e}); points queued as {PENDING}"
                log.warning(rep.notice)
        elif embedder is None:
            rep.notice = f"no embedder; points queued as {PENDING}"
        structs = []
        for i, (pid, payload, _) in enumerate(points):
            payload["embed_status"] = INDEXED if vectors is not None else PENDING
            structs.append(models.PointStruct(id=pid, vector=vectors[i] if vectors is not None else self._placeholder(),
                                              payload=payload))
        for i in range(0, len(structs), 128):
            self.client.upsert(self.collection, structs[i:i + 128], wait=True)
        keep = {pid for pid, _, _ in points}
        stale = [r.id for r in self.scroll() if str(r.id) not in keep]
        if stale:
            self.client.delete(self.collection, points_selector=models.PointIdsList(points=stale), wait=True)
        rep.points = len(structs)
        rep.removed = len(stale)
        rep.indexed = rep.points if vectors is not None else 0
        rep.pending = rep.points - rep.indexed
        return rep

    async def index_graph(self, sg: SpireGraph, model: Any, embedder: Embedder | None) -> IndexReport:
        return await self.index(build_documents(sg, model, workspace=self.workspace), embedder)

    def pending(self) -> list[models.Record]:
        return self.scroll(self._ws([models.FieldCondition(key="embed_status", match=models.MatchValue(value=PENDING))]))

    async def backfill(self, embedder: Embedder, *, batch: int = 32) -> int:
        """Embed ``pending_embeddings`` points (§9.7 recovery). Returns how many were indexed."""
        recs = self.pending()
        done = 0
        for i in range(0, len(recs), batch):
            part = recs[i:i + batch]
            texts = [f"{ObjectDoc(r.payload['node_id'], r.payload, '', 0).embed_header()}\n\n{r.payload.get('text', '')}"
                     for r in part]
            vecs = await embedder.embed_documents(texts)
            self.client.update_vectors(self.collection, points=[models.PointVectors(id=r.id, vector=v)
                                                                for r, v in zip(part, vecs, strict=True)], wait=True)
            self.client.set_payload(self.collection, payload={"embed_status": INDEXED},
                                    points=[r.id for r in part], wait=True)
            done += len(part)
        return done

    def has_semantic(self) -> bool:
        if self.vector_size() is None:
            return False
        flt = self._ws([models.FieldCondition(key="embed_status", match=models.MatchValue(value=INDEXED))])
        return self.client.count(self.collection, count_filter=flt, exact=True).count > 0

    # -------------------------------------------------------------- search
    @staticmethod
    def _dedupe(hits: Iterable[SearchHit]) -> list[SearchHit]:
        seen: set[str] = set()
        out = []
        for h in hits:
            if h.node_id not in seen:
                seen.add(h.node_id)
                out.append(h)
        return out

    def _hit(self, payload: dict[str, Any], score: float, match: str) -> SearchHit:
        return SearchHit(payload["node_id"], payload["object_name"], payload["object_type"], score, match, payload)  # type: ignore[arg-type]

    def exact(self, query: str, filters: SearchFilters | None = None) -> list[SearchHit]:
        """Canonical identifier match. A synonym hit is followed by its target (``match='synonym_target'``)."""
        q = query.strip()
        prefix = q.split(":", 1)[0] if ":" in q else ""
        if prefix in OBJECT_TYPES:
            key, vals = "node_id", [q if prefix in APP_OBJECT_TYPES else q.lower()]   # app ids keep case
        else:
            key, vals = "object_name", [q]          # application names as written
            try:
                vals.append(parse_object_name(q).canonical)
            except ValueError:
                pass
        cond = [models.FieldCondition(key=key, match=models.MatchAny(any=sorted(set(vals)))),
                models.FieldCondition(key="chunk", match=models.MatchValue(value=0))]
        cond += filters.conditions() if filters else []
        hits: list[SearchHit] = []
        for r in sorted(self.scroll(self._ws(cond)), key=lambda r: r.payload["node_id"]):
            hits.append(self._hit(r.payload, 1.0, "exact"))
            target = r.payload.get("target")
            if r.payload["object_type"] == "SYNONYM" and target:
                tp = self.get(target)
                if tp is not None:
                    hits.append(self._hit(tp, 1.0, "synonym_target"))
        return self._dedupe(hits)

    def lexical(self, query: str, filters: SearchFilters | None = None, limit: int = 10) -> list[SearchHit]:
        """Token match over names and definitions; ranked by matched query tokens, then HITS
        (authority + hub)."""
        q = {t for t in tokens(query) if len(t) > 2}
        if not q:
            return []
        best: dict[str, tuple[float, dict[str, Any]]] = {}
        for r in self.scroll(self._ws(filters.conditions() if filters else [])):
            p = r.payload
            name_toks = set(tokens(p["object_name"]))
            body = set(tokens(p.get("text", ""))) | name_toks
            matched = len(q & body) + 0.5 * len(q & name_toks)
            if matched <= 0:
                continue
            score = matched / (1.5 * len(q))
            if p["node_id"] not in best or score > best[p["node_id"]][0]:
                best[p["node_id"]] = (score, p)
        ranked = sorted(best.values(), key=lambda sp: (-sp[0], -(sp[1]["hits_authority"] + sp[1]["hits_hub"]),
                                                       sp[1]["node_id"]))
        return [self._hit(p, s, "lexical") for s, p in ranked[:limit]]

    def semantic(self, vector: list[float], filters: SearchFilters | None = None, limit: int = 10) -> list[SearchHit]:
        cond = [models.FieldCondition(key="embed_status", match=models.MatchValue(value=INDEXED))]
        cond += filters.conditions() if filters else []
        res = self.client.query_points(self.collection, query=vector, query_filter=self._ws(cond),
                                       limit=limit * 3, with_payload=True)
        return self._dedupe(self._hit(p.payload, float(p.score), "semantic") for p in res.points)[:limit]

    # -------------------------------------------------------------- vectors (vector map, §11.2)
    def vectors(self, node_ids: Iterable[str]) -> tuple[dict[str, list[list[float]]], dict[str, dict[str, Any]], set[str]]:
        """(node id → chunk vectors of its *indexed* points, node id → chunk-0 payload, ids whose points are
        still ``pending_embeddings``). Ids without any point (columns, constraints) appear in neither."""
        ids = sorted(set(node_ids))
        vecs: dict[str, list[list[float]]] = {}
        payloads: dict[str, dict[str, Any]] = {}
        pending: set[str] = set()
        if not ids:
            return vecs, payloads, pending
        cond = [models.FieldCondition(key="node_id", match=models.MatchAny(any=ids))]
        for r in sorted(self.scroll(self._ws(cond), with_vectors=True),
                        key=lambda r: (r.payload["node_id"], r.payload.get("chunk", 0))):
            nid = r.payload["node_id"]
            if r.payload.get("chunk", 0) == 0:
                payloads[nid] = r.payload
            if r.payload.get("embed_status") != INDEXED:
                pending.add(nid)
                continue
            v = r.vector
            if isinstance(v, dict):                      # named vectors: take the default (only) one
                v = next(iter(v.values()), None)
            if v is not None:
                vecs.setdefault(nid, []).append(list(v))
        for nid in pending:
            vecs.pop(nid, None)
        return vecs, payloads, pending

    def neighbors(self, vector: list[float], *, limit: int, exclude: Iterable[str] = ()) -> list[tuple[str, float]]:
        """Nearest indexed objects to ``vector`` (cosine), deduplicated over chunks, skipping ``exclude``."""
        skip = set(exclude)
        cond = [models.FieldCondition(key="embed_status", match=models.MatchValue(value=INDEXED))]
        res = self.client.query_points(self.collection, query=vector, query_filter=self._ws(cond),
                                       limit=limit * 3 + len(skip), with_payload=["node_id"])
        out: list[tuple[str, float]] = []
        seen: set[str] = set()
        for pt in res.points:
            nid = pt.payload["node_id"]
            if nid in skip or nid in seen:
                continue
            seen.add(nid)
            out.append((nid, float(pt.score)))
            if len(out) >= limit:
                break
        return out

    async def search(self, query: str, *, mode: SearchMode = "hybrid", embedder: Embedder | None = None,
                     filters: SearchFilters | None = None, limit: int = 10) -> SearchResult:
        exact = self.exact(query, filters) if mode in ("hybrid", "exact") else []
        if mode == "exact":
            return SearchResult(exact[:limit], "exact")
        notice = None
        rest: list[SearchHit] = []
        used: SearchMode = "lexical"
        if mode in ("hybrid", "semantic"):
            if embedder is None or not self.has_semantic():
                notice = "semantic search unavailable (no embeddings yet or Ollama offline); using lexical search"
            else:
                try:
                    rest = self.semantic(await embedder.embed_query(query), filters, limit)
                    used = "semantic"
                except Exception as e:  # noqa: BLE001
                    notice = f"semantic search unavailable ({type(e).__name__}); using lexical search"
            if used != "semantic" and mode == "semantic":
                return SearchResult([], "semantic", notice)
        if used == "lexical":
            rest = self.lexical(query, filters, limit)
        return SearchResult(self._dedupe([*exact, *rest])[:limit], used if rest or not exact else "exact", notice)


__all__ = ["APP_OBJECT_TYPES", "LANGUAGES", "DimensionMismatch", "FLAG_ALIASES", "FLAG_FIELDS", "INDEXED", "IndexReport", "KEYWORD_FIELDS",
           "ObjectDoc", "PENDING", "QdrantStore", "SearchFilters", "SearchHit", "SearchResult", "build_documents",
           "point_id"]
