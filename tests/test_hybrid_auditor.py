"""Hybrid search + auditor tests (PLAN.md §8.3-C).

- **A** Qdrant unit: ``QdrantClient(":memory:")`` + the deterministic hash embedder.
- **B** Qdrant integration (``integration``): the ``qdrant-local`` container + real nomic-embed-text vectors.
- **C** Ollama mock (canned in-process Ollama): request bodies, prompt contents, the 6 ``audit_cases``, cache keys.
- **D** Ollama live (``live``): the 6 ``audit_cases`` against the real model, majority of 3 runs.
"""

from __future__ import annotations

import asyncio
import json
import uuid

import httpx
import pytest
import respx

from spire.config import load_settings
from spire.llm.ollama_client import OllamaClient, OllamaUnavailable
from spire.vector import HashEmbedder, OllamaEmbedder, QdrantStore, SearchFilters, build_documents
from spire.vector.embedder import EmbeddingDimensionError, chunk_definition, estimate_tokens
from spire.vector.fake import fake_services_enabled, tokens
from spire.vector.qdrant_store import INDEXED, NAMESPACE, PENDING, DimensionMismatch, point_id

PROGRAMS = {
    "FUNC": {"func:dbo.fn_getcustomertierdiscount", "func:dbo.fn_getactiveordersbycustomer",
             "func:dbo.fn_buildordersummary"},
    "VIEW": {"view:dbo.vw_orderfinancials", "view:dbo.vw_customerdirectory"},
    "TRIGGER": {"trigger:dbo.trg_orders_statusaudit"},
}
N_PROCS = 10


def settings():
    return load_settings(env={}, dotenv_path=None, yaml_path=None)


class DownEmbedder:
    """Embedder whose backend is offline (degraded mode)."""

    model = "nomic-embed-text"
    dim = 768

    async def embed_documents(self, texts):
        raise OllamaUnavailable("connection refused")

    async def embed_query(self, text):
        raise OllamaUnavailable("connection refused")


@pytest.fixture(scope="module")
def store(batch1_graph, batch1_model):
    st = QdrantStore.in_memory()
    asyncio.run(st.index_graph(batch1_graph, batch1_model, HashEmbedder()))
    return st


# ======================================================================================= A. Qdrant unit
class TestIndexing:
    def test_program_points(self, store):
        assert store.count(SearchFilters(types=["PROC"])) == N_PROCS
        for t, ids in PROGRAMS.items():
            assert set(store.find(SearchFilters(types=[t]))) == ids
        # 16 programs, no chunking needed at 1,500 tokens: one point each; plus 7 tables and 2 synonyms
        assert store.count(SearchFilters(types=["PROC", "VIEW", "FUNC", "TRIGGER"])) == 16
        assert store.count(SearchFilters(types=["TABLE"])) == 7
        assert store.count(SearchFilters(types=["SYNONYM"])) == 2
        assert store.count() == 25
        assert store.count(SearchFilters(fields={"embed_status": INDEXED})) == 25

    def test_point_id_is_uuid5_of_node_id(self, store):
        nid = "proc:dbo.usp_processorderbatch"
        assert point_id(nid) == str(uuid.uuid5(NAMESPACE, nid))
        recs = store.client.retrieve(store.collection, [point_id(nid)], with_payload=True)
        assert recs and recs[0].payload["node_id"] == nid

    def test_payload_matches_contract(self, store):
        p = store.get("proc:dbo.usp_processorderbatch")
        assert p["object_name"] == "dbo.usp_processorderbatch" and p["object_type"] == "PROC"
        assert p["schema"] == "dbo" and p["source_file"] == "06_procedure_chains.sql"
        assert p["reads_tables"] == ["dbo.orders", "dbo.shipments"]
        assert p["writes_tables"] == ["dbo.orders", "dbo.ordersummary"]
        assert {"dbo.orders.status", "dbo.shipments.shippedat"} <= set(p["reads_columns"])
        assert {"dbo.orders.status", "dbo.ordersummary.currentstatus"} <= set(p["writes_columns"])
        assert p["calls_procs"] == ["dbo.usp_getordersbystatus", "dbo.usp_writeauditentry"]
        assert p["called_by"] == ["dbo.usp_runnightlybatch"]
        assert p["params"] == ["@status varchar(20)", "@laststatus varchar(20) output", "@processedcount int output"]
        assert p["uses_temp_tables"] and p["has_insert_exec"] and not p["has_dynamic_sql"]
        assert p["hits_hub"] == pytest.approx(1.0) and p["chunk"] == 0 and p["workspace"] == "default"
        assert p["embed_status"] == INDEXED and "usp_WriteAuditEntry" in p["text"]
        f = store.get("func:dbo.fn_getcustomertierdiscount")
        assert f["object_type"] == "FUNC" and f["func_type"] == "scalar" and f["is_schemabound"]
        assert store.get("view:dbo.vw_orderfinancials")["reads_functions"] == ["dbo.fn_getcustomertierdiscount"]

    async def test_reingest_is_idempotent(self, batch1_graph, batch1_model):
        st = QdrantStore.in_memory()
        first = await st.index_graph(batch1_graph, batch1_model, HashEmbedder())
        before = {r.id: r.payload for r in st.scroll()}
        again = await st.index_graph(batch1_graph, batch1_model, HashEmbedder())
        after = {r.id: r.payload for r in st.scroll()}
        assert (first.points, again.points, again.removed) == (25, 25, 0)
        assert before == after

    async def test_stale_points_removed(self, batch1_graph, batch1_model):
        st = QdrantStore.in_memory()
        docs = build_documents(batch1_graph, batch1_model)
        await st.index(docs, HashEmbedder())
        rep = await st.index([d for d in docs if d.node_id != "proc:dbo.usp_searchcustomers"], HashEmbedder())
        assert rep.removed == 1 and st.get("proc:dbo.usp_searchcustomers") is None and st.count() == 24

    async def test_workspaces_are_isolated(self, batch1_graph, batch1_model):
        client = QdrantStore.in_memory().client
        a = QdrantStore(client, workspace="default")
        b = QdrantStore(client, workspace="other")
        await a.index_graph(batch1_graph, batch1_model, HashEmbedder())
        docs = [d for d in build_documents(batch1_graph, batch1_model, workspace="other") if d.payload["object_type"] == "TABLE"]
        await b.index(docs, HashEmbedder())
        assert (a.count(), b.count()) == (25, 7)

    async def test_dimension_guard_never_recreates(self, batch1_graph, batch1_model):
        st = QdrantStore.in_memory()
        from qdrant_client import models

        st.client.create_collection(st.collection, vectors_config=models.VectorParams(size=1024, distance=models.Distance.COSINE))
        with pytest.raises(DimensionMismatch, match="recreate-collection"):
            await st.index_graph(batch1_graph, batch1_model, HashEmbedder())
        assert st.vector_size() == 1024


@pytest.mark.parametrize(("filters", "expected"), [
    ({"fields": {"reads_functions": "dbo.fn_getcustomertierdiscount"}}, {"view:dbo.vw_orderfinancials"}),
    ({"fields": {"reads_tables": "dbo.ordersummary"}}, {"proc:dbo.usp_getcustomerstatusreport"}),
    ({"fields": {"writes_tables": "dbo.ordersummary"}},
     {"proc:dbo.usp_processorderbatch", "proc:dbo.usp_refreshstatusranking"}),
    ({"fields": {"calls_procs": "dbo.usp_writeauditentry"}},
     {"proc:dbo.usp_processorderbatch", "proc:dbo.usp_runnightlybatch", "proc:dbo.usp_archiveclosedorders"}),
    ({"flags": ["has_insert_exec"]}, {"proc:dbo.usp_processorderbatch", "proc:dbo.usp_archiveclosedorders"}),
    ({"flags": ["uses_synonyms"]}, {"proc:dbo.usp_refreshstatusranking"}),
    ({"flags": ["dynamic_sql"]}, {"proc:dbo.usp_searchcustomers"}),
    ({"flags": ["schemabound"]}, {"view:dbo.vw_orderfinancials", "func:dbo.fn_getcustomertierdiscount"}),
    ({"fields": {"called_by": "dbo.usp_runnightlybatch"}},
     {"proc:dbo.usp_processorderbatch", "proc:dbo.usp_refreshstatusranking", "proc:dbo.usp_writeauditentry"}),
    ({"types": ["FUNC"], "func_types": ["inline_tvf", "multi_tvf"]},
     {"func:dbo.fn_getactiveordersbycustomer", "func:dbo.fn_buildordersummary"}),
    ({"types": ["PROC"], "min_hub": 0.99}, {"proc:dbo.usp_processorderbatch"}),
])
def test_payload_filters(store, filters, expected):
    assert set(store.find(SearchFilters(**filters))) == expected


def test_unknown_flag_rejected(store):
    with pytest.raises(ValueError, match="unknown flag"):
        store.find(SearchFilters(flags=["is_fast"]))


class TestExactSearch:
    @pytest.mark.parametrize("q", ["dbo.syn_Orders", "[dbo].[syn_Orders]", "syn_orders", "synonym:dbo.syn_orders"])
    def test_synonym_returns_its_target(self, store, q):
        hits = store.exact(q)
        assert [(h.node_id, h.match) for h in hits] == [("synonym:dbo.syn_orders", "exact"),
                                                        ("table:dbo.orders", "synonym_target")]

    def test_external_synonym_has_no_target(self, store):
        hits = store.exact("dbo.syn_RemoteOrders")
        assert [h.node_id for h in hits] == ["synonym:dbo.syn_remoteorders"]
        assert hits[0].payload["resolved"] is False and hits[0].payload["target"] is None

    def test_program_and_filters(self, store):
        assert [h.node_id for h in store.exact("[dbo].[usp_RunNightlyBatch]")] == ["proc:dbo.usp_runnightlybatch"]
        assert store.exact("dbo.syn_Orders", SearchFilters(types=["PROC"])) == []
        assert store.exact("dbo.nothing_here") == []

    async def test_hybrid_puts_exact_first(self, store):
        res = await store.search("dbo.syn_Orders", embedder=HashEmbedder())
        assert res.ids()[:2] == ["synonym:dbo.syn_orders", "table:dbo.orders"]
        assert len(res.ids()) == len(set(res.ids()))


class TestSemanticAndLexical:
    async def test_hash_semantic_finds_udf(self, store):
        res = await store.search("customer loyalty discount", mode="semantic", embedder=HashEmbedder())
        assert res.mode == "semantic" and res.notice is None
        assert "func:dbo.fn_getcustomertierdiscount" in res.ids()[:3]

    def test_lexical_ranked_by_match_then_hits(self, store):
        hits = store.lexical("loyalty tier discount")
        assert hits[0].node_id == "func:dbo.fn_getcustomertierdiscount"
        assert all(h.match == "lexical" for h in hits)
        scores = [h.score for h in hits]
        assert scores == sorted(scores, reverse=True)

    def test_lexical_respects_filters(self, store):
        hits = store.lexical("status", SearchFilters(types=["TRIGGER"]))
        assert [h.node_id for h in hits] == ["trigger:dbo.trg_orders_statusaudit"]

    async def test_no_embedder_falls_back_to_lexical(self, store):
        res = await store.search("loyalty discount")
        assert res.mode == "lexical" and "unavailable" in res.notice
        assert res.ids()[0] == "func:dbo.fn_getcustomertierdiscount"
        sem = await store.search("loyalty discount", mode="semantic")
        assert sem.hits == [] and sem.notice


class TestDegradedMode:
    async def test_pending_then_backfill(self, batch1_graph, batch1_model):
        st = QdrantStore.in_memory()
        rep = await st.index_graph(batch1_graph, batch1_model, DownEmbedder())
        assert (rep.points, rep.indexed, rep.pending) == (25, 0, 25) and PENDING in rep.notice
        assert st.count(SearchFilters(fields={"embed_status": PENDING})) == 25 and not st.has_semantic()
        # exact + lexical keep working; semantic is disabled with a notice
        assert st.exact("dbo.syn_orders")[1].node_id == "table:dbo.orders"
        res = await st.search("loyalty discount", embedder=HashEmbedder())
        assert res.mode == "lexical" and res.notice
        assert await st.backfill(HashEmbedder()) == 25
        assert st.pending() == [] and st.has_semantic()
        res = await st.search("customer loyalty discount", mode="semantic", embedder=HashEmbedder())
        assert "func:dbo.fn_getcustomertierdiscount" in res.ids()[:3]

    async def test_query_embed_failure_falls_back(self, store):
        res = await store.search("loyalty discount", embedder=DownEmbedder())
        assert res.mode == "lexical" and "OllamaUnavailable" in res.notice

    def test_fake_services_env(self, monkeypatch):
        monkeypatch.setenv("SPIRE_FAKE_SERVICES", "1")
        assert fake_services_enabled()
        st = QdrantStore.from_settings(settings(), fake=True)
        assert st.dim == 768 and st.collection == "spire_objects" and st.chunk_tokens == 1500
        monkeypatch.setenv("SPIRE_FAKE_SERVICES", "0")
        assert not fake_services_enabled()


class TestChunking:
    def test_short_definition_is_one_chunk(self):
        (c,) = chunk_definition("SELECT 1;", start_line=10)
        assert (c.index, c.start_line, c.end_line, c.text) == (0, 10, 10, "SELECT 1;")

    def test_splits_on_statement_boundaries(self, batch1_graph):
        d = batch1_graph.node("proc:dbo.usp_processorderbatch")
        chunks = chunk_definition(d["definition"], start_line=d["start_line"], chunk_tokens=120, chars_per_token=3.0)
        assert len(chunks) > 1
        assert [c.index for c in chunks] == list(range(len(chunks)))
        assert all(estimate_tokens(c.text, 3.0) <= 120 for c in chunks)
        assert "\n".join(c.text for c in chunks).split() == d["definition"].split()   # nothing lost
        lines = d["definition"].split("\n")
        for c in chunks[:-1]:      # each chunk ends at a statement boundary
            last = lines[c.end_line - d["start_line"]].strip()
            assert last == "" or last.split("--")[0].rstrip().endswith(";") or last.upper() in ("BEGIN", "END", "END;")
        assert chunks[0].start_line == d["start_line"] and chunks[-1].end_line == d["end_line"]

    def test_overlong_line_is_split(self):
        chunks = chunk_definition("x" * 1000, chunk_tokens=100, chars_per_token=3.0)
        assert len(chunks) == 4 and all(len(c.text) <= 300 for c in chunks)

    async def test_chunked_points(self, batch1_graph, batch1_model):
        st = QdrantStore.in_memory(chunk_tokens=150)
        rep = await st.index_graph(batch1_graph, batch1_model, HashEmbedder())
        assert rep.points > 25
        nid = "proc:dbo.usp_runnightlyorderetl"
        parts = st.scroll(st._ws(SearchFilters(fields={"node_id": nid}).conditions()))
        assert len(parts) > 1 and sorted(r.payload["chunk"] for r in parts) == list(range(len(parts)))
        assert {r.payload["reads_tables"] == parts[0].payload["reads_tables"] for r in parts} == {True}
        assert st.find(SearchFilters(fields={"calls_procs": "dbo.usp_writeauditentry"})) == [
            "proc:dbo.usp_archiveclosedorders", "proc:dbo.usp_processorderbatch", "proc:dbo.usp_runnightlybatch"]
        assert [h.node_id for h in st.exact("dbo.usp_RunNightlyOrderEtl")] == [nid]
        res = await st.search("nightly order etl", mode="semantic", embedder=HashEmbedder())
        assert len(res.ids()) == len(set(res.ids()))
        # re-chunking with a larger budget removes the extra chunk points
        st.chunk_tokens = 1500
        rep2 = await st.index_graph(batch1_graph, batch1_model, HashEmbedder())
        assert rep2.points == 25 and rep2.removed == rep.points - 25 and st.count() == 25


class TestEmbedders:
    def test_hash_embedder_deterministic_unit(self):
        e = HashEmbedder()
        v = e.vector("dbo.usp_GetOrdersByStatus")
        assert len(v) == 768 and v == HashEmbedder().vector("dbo.usp_GetOrdersByStatus")
        assert sum(x * x for x in v) == pytest.approx(1.0)
        assert {"usp_getordersbystatus", "get", "orders", "status"} <= set(tokens("usp_GetOrdersByStatus"))

    async def test_ollama_embedder_prefixes_and_batches(self):
        s = settings().ollama
        seen = []

        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content)
            seen.append(body)
            return httpx.Response(200, json={"embeddings": [[0.1] * 768 for _ in body["input"]]})

        with respx.mock(base_url="http://localhost:11434") as router:
            router.post("/api/embed").mock(side_effect=handler)
            async with OllamaClient(s) as client:
                emb = OllamaEmbedder(client, s, batch_size=2)
                docs = await emb.embed_documents(["a", "b", "c"])
                q = await emb.embed_query("loyalty")
        assert len(docs) == 3 and len(q) == 768
        assert [b["input"] for b in seen] == [["search_document: a", "search_document: b"], ["search_document: c"],
                                              ["search_query: loyalty"]]
        assert all(b["model"] == "nomic-embed-text" and b["truncate"] and b["options"]["num_ctx"] == 2048 for b in seen)

    async def test_ollama_embedder_dimension_check(self):
        s = settings().ollama
        with respx.mock(base_url="http://localhost:11434") as router:
            router.post("/api/embed").mock(return_value=httpx.Response(200, json={"embeddings": [[0.1] * 1024]}))
            async with OllamaClient(s) as client:
                with pytest.raises(EmbeddingDimensionError, match="1024"):
                    await OllamaEmbedder(client, s).embed_query("x")

    async def test_ollama_offline_degrades_store(self, batch1_graph, batch1_model):
        s = settings().ollama
        with respx.mock(base_url="http://localhost:11434") as router:
            router.post("/api/embed").mock(side_effect=httpx.ConnectError("refused"))
            async with OllamaClient(s) as client:
                st = QdrantStore.in_memory()
                rep = await st.index_graph(batch1_graph, batch1_model, OllamaEmbedder(client, s))
        assert rep.pending == 25 and rep.indexed == 0


# ======================================================================================= B. Qdrant integration
def _services_up(s) -> bool:
    try:
        with httpx.Client(timeout=3) as c:
            q = c.get(f"{str(s.qdrant.url).rstrip('/')}/collections")
            o = c.get(f"{s.ollama.url}/api/version")
        return q.status_code == 200 and o.status_code == 200
    except httpx.HTTPError:
        return False


async def _live_index(st, s, sg, model):
    async with OllamaClient(s.ollama) as oc:
        return await st.index_graph(sg, model, OllamaEmbedder(oc, s.ollama))


@pytest.fixture(scope="module")
def live_store(batch1_graph, batch1_model):
    s = load_settings()
    if not _services_up(s):
        pytest.skip("qdrant-local or Ollama not reachable")
    from qdrant_client import QdrantClient

    client = QdrantClient(url=str(s.qdrant.url), timeout=10)
    st = QdrantStore(client, f"spire_objects_it_{uuid.uuid4().hex[:8]}", s.ollama.models.embed_dim,
                     chunk_tokens=s.ollama.embed.chunk_tokens, chars_per_token=s.ollama.budget.chars_per_token)
    try:
        rep = asyncio.run(_live_index(st, s, batch1_graph, batch1_model))
        assert rep.indexed == rep.points == 25, rep
        yield st, s
    finally:
        client.delete_collection(st.collection)


@pytest.mark.integration
class TestQdrantIntegration:
    async def test_collection_and_indexes(self, live_store):
        st, _ = live_store
        assert st.vector_size() == 768
        idx = st.payload_indexes()
        for key in ("object_type", "reads_tables", "calls_procs", "workspace"):
            assert idx[key] == "keyword"
        assert idx["has_dynamic_sql"] == "bool" and idx["is_schemabound"] == "bool" and idx["hits_hub"] == "float"

    async def test_filters_on_server(self, live_store):
        st, _ = live_store
        assert st.find(SearchFilters(flags=["insert_exec"])) == ["proc:dbo.usp_archiveclosedorders",
                                                                 "proc:dbo.usp_processorderbatch"]
        assert [h.node_id for h in st.exact("[dbo].[syn_Orders]")] == ["synonym:dbo.syn_orders", "table:dbo.orders"]

    @pytest.mark.parametrize(("query", "any_of"), [
        ("customer loyalty discount", {"func:dbo.fn_getcustomertierdiscount"}),
        ("nightly batch that ranks order status", {"proc:dbo.usp_refreshstatusranking", "proc:dbo.usp_runnightlybatch"}),
    ])
    async def test_semantic_top3(self, live_store, query, any_of):
        st, s = live_store
        async with OllamaClient(s.ollama) as oc:
            res = await st.search(query, mode="semantic", embedder=OllamaEmbedder(oc, s.ollama))
        assert res.mode == "semantic"
        assert any_of & set(res.ids()[:3]), res.ids()[:5]


# ======================================================================================= C. Ollama mock
from spire.llm.auditor import Auditor  # noqa: E402
from spire.llm.fake import FakeOllama  # noqa: E402
from spire.llm.schema import audit_format  # noqa: E402

FIXTURES_B1 = {p.name: p.read_text(encoding="utf-8").split("\n")
               for p in (__import__("pathlib").Path(__file__).parent / "fixtures" / "batch1").glob("*.sql")}


def _case_br(blast, case):
    return blast(case["event_file"], case["event_index"])


class TestAuditPromptMock:
    async def test_request_body(self, batch1_graph, batch1_model, blast):
        fake = FakeOllama()
        s = settings().ollama
        async with OllamaClient(s, transport=fake.transport) as client:
            await Auditor(s, client, batch1_graph, batch1_model).audit(blast("06_status_to_int.sql"),
                                                                       "proc:dbo.usp_refreshstatusranking")
        (body,) = fake.requests
        assert body["model"] == "qwen3:8b" and body["stream"] is True and body["think"] is False
        assert body["keep_alive"] == "10m" and body["format"] == audit_format()
        assert body["options"] == {"num_ctx": 8192, "num_predict": 1024, "temperature": 0.1, "top_p": 0.9, "seed": 42}
        assert [m["role"] for m in body["messages"]] == ["system", "user"]

    def test_prompt_has_only_three_sql_parts_and_call_facts(self, batch1_graph, batch1_model, blast):
        req = Auditor(settings().ollama, None, batch1_graph, batch1_model).prepare(
            blast("06_status_to_int.sql"), "proc:dbo.usp_runnightlybatch")
        user = req.messages[1]["content"]
        assert user.count("```sql") == 3
        assert "ALTER TABLE dbo.Orders ALTER COLUMN Status INT;" in user          # Batch 2 statement
        assert "CREATE TABLE dbo.orders (" in user                                # effective DDL
        assert "CREATE PROCEDURE dbo.usp_RunNightlyBatch" in user                 # candidate
        # callee SQL is absent: only facts about the call
        assert "INSERT INTO #Batch EXEC" not in user and "CREATE PROCEDURE dbo.usp_ProcessOrderBatch" not in user
        assert "WITH RankedOrders" not in user
        facts = "\n".join(req.prompt.facts)
        assert "Static heuristic: soft (caught_by_try)" in facts
        assert ("Calls dbo.usp_processorderbatch (predicted hard after the migration) at line 101; inside TRY/CATCH: yes; "
                "OUTPUT bindings @laststatus → @last, @processedcount → @cnt.") in facts
        assert "Call path: dbo.orders.status → dbo.usp_processorderbatch → dbo.usp_runnightlybatch." in facts
        assert "Calls dbo.usp_refreshstatusranking (predicted hard after the migration) at line 102" in facts

    def test_alias_binding_facts(self, batch1_graph, batch1_model, blast):
        req = Auditor(settings().ollama, None, batch1_graph, batch1_model).prepare(
            blast("06_status_to_int.sql"), "proc:dbo.usp_refreshstatusranking")
        facts = req.prompt.facts
        assert "line 72: ls.CurrentStatus → dbo.orders.status (where)" in facts
        assert ("Alias chain for dbo.orders.status: o.Status (line 58) → r.CurrentStatus (line 63) → "
                "ls.CurrentStatus (lines 68, 72).") in facts
        assert any(f.startswith("Literal conflict at line 72: `WHERE ls.CurrentStatus <> 'Closed';`") for f in facts)
        assert not req.candidate.sliced

    def test_data_path_facts(self, batch1_graph, batch1_model, blast):
        req = Auditor(settings().ollama, None, batch1_graph, batch1_model).prepare(
            blast("06_status_to_int.sql"), "proc:dbo.usp_getcustomerstatusreport")
        assert ("Data path: dbo.orders.status → dbo.usp_processorderbatch → dbo.ordersummary.currentstatus → "
                "dbo.usp_getcustomerstatusreport (values written by an upstream program, read here).") in req.prompt.facts

    def test_computed_column_candidate(self, batch1_graph, batch1_model, blast):
        br = blast("01_drop_loyaltytier.sql")
        req = Auditor(settings().ollama, None, batch1_graph, batch1_model).prepare(br, "column:dbo.orders.netamount")
        assert req.messages[1]["content"].count("```sql") == 3     # computed column candidate still renders
        assert "Candidate COMPUTED COLUMN dbo.orders.netamount" in req.messages[1]["content"]

    @pytest.mark.parametrize("name", ["hard_trigger_rename", "soft_itvf_type_change", "fp_dynamic_search",
                                      "hard_cte_alias_type_change", "soft_caller_try_catch", "soft_data_path_report"])
    async def test_audit_cases_canned(self, batch1_graph, batch1_model, blast, audit_cases, name):
        case = audit_cases[name]
        br = _case_br(blast, case)
        assert case["candidate_node"] in br.nodes
        fake = FakeOllama(responses={case["candidate_node"]: case["canned_response"]}, chunk_size=5)
        s = settings().ollama
        events = []
        async with OllamaClient(s, transport=fake.transport) as client:
            rec = await Auditor(s, client, batch1_graph, batch1_model).audit(br, case["candidate_node"],
                                                                             lambda n, d: events.append(n))
        assert rec.status == "done" and rec.verdict.severity == case["expected_severity"]
        assert events.index("severity") < events.index("reason_delta")
        assert rec.verdict.affected_lines == case["canned_response"]["affected_lines"]    # all inside the candidate
        src = FIXTURES_B1[case["source_file"]]
        assert case["expected_line_contains"] in src[rec.verdict.affected_lines[0] - 1]

    def test_cache_key_changes(self, batch1_graph, batch1_model, blast, monkeypatch):
        import spire.llm.auditor as auditor_mod

        br = blast("06_status_to_int.sql")
        node = "proc:dbo.usp_refreshstatusranking"
        base = Auditor(settings().ollama, None, batch1_graph, batch1_model, model_digest="aaa").prepare(br, node).cache_key
        same = Auditor(settings().ollama, None, batch1_graph, batch1_model, model_digest="aaa").prepare(br, node).cache_key
        digest = Auditor(settings().ollama, None, batch1_graph, batch1_model, model_digest="bbb").prepare(br, node).cache_key
        opts = Auditor(load_settings(env={}, dotenv_path=None, yaml_path=None, ollama__chat__temperature=0.3).ollama,
                       None, batch1_graph, batch1_model, model_digest="aaa").prepare(br, node).cache_key
        monkeypatch.setattr(auditor_mod, "PROMPT_VERSION", "audit-v999")
        version = Auditor(settings().ollama, None, batch1_graph, batch1_model, model_digest="aaa").prepare(br, node).cache_key
        assert base == same and len({base, digest, opts, version}) == 4

    async def test_offline_client_is_pending(self, batch1_graph, batch1_model, blast):
        rec = await Auditor(settings().ollama, None, batch1_graph, batch1_model).audit(
            blast("06_status_to_int.sql"), "proc:dbo.usp_refreshstatusranking")
        assert rec.status == "pending_ollama" and rec.severity == "HARD_BREAK" and rec.source == "heuristic"


# ======================================================================================= D. Ollama live
def _ollama_up(s) -> bool:
    try:
        with httpx.Client(timeout=3) as c:
            return c.get(f"{s.ollama.url}/api/version").status_code == 200
    except httpx.HTTPError:
        return False


async def _live_audit(s, sg, model, br, node):
    async with OllamaClient(s.ollama) as client:
        tags = {t["name"]: t.get("digest", "") for t in await client.tags()}
        auditor = Auditor(s.ollama, client, sg, model, model_digest=tags.get(s.ollama.models.audit, ""))
        return await auditor.audit(br, node)


FP_XFAIL = pytest.mark.xfail(strict=False, reason=(
    "qwen3:8b (audit-v1) answers SOFT_IMPACT although its own reason says the dynamic SQL never references "
    "LoyaltyTier; see claud_processing_notes.md, M7"))


@pytest.mark.live
@pytest.mark.parametrize("name", ["hard_trigger_rename", "soft_itvf_type_change",
                                  pytest.param("fp_dynamic_search", marks=FP_XFAIL),
                                  "hard_cte_alias_type_change", "soft_caller_try_catch", "soft_data_path_report"])
async def test_live_audit_cases(batch1_graph, batch1_model, blast, audit_cases, name):
    s = load_settings()
    if not _ollama_up(s):
        pytest.skip("Ollama not reachable")
    case = audit_cases[name]
    br = _case_br(blast, case)
    runs = [await _live_audit(s, batch1_graph, batch1_model, br, case["candidate_node"]) for _ in range(3)]
    limit = s.ollama.chat.num_ctx - s.ollama.chat.num_predict
    for rec in runs:
        assert rec.status == "done", rec.error
        assert rec.prompt_eval_count is not None and rec.prompt_eval_count <= limit
    sevs = [r.verdict.severity for r in runs]
    assert sevs.count(case["expected_severity"]) >= 2, [(r.verdict.severity, r.verdict.reason) for r in runs]
    if case["expected_severity"] != "FALSE_POSITIVE":
        src = FIXTURES_B1[case["source_file"]]
        needle = case["expected_line_contains"].lower()
        assert any(needle in r.verdict.reason.lower()
                   or any(needle in src[n - 1].lower() for n in r.verdict.affected_lines if 0 < n <= len(src))
                   for r in runs)
