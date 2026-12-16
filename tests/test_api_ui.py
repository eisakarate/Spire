"""API (and, from M9, UI) tests — PLAN.md §8.3-D.

Group A runs the FastAPI app in-process (``TestClient``) over fake services: in-memory Qdrant, the hash
embedder (via ``FakeOllama``'s ``/api/embed``) and the canned ``FakeOllama`` chat. Group B checks the static UI
files (landmark ids, light/dark CSS, no external URLs, API paths the script calls exist). Group C (``e2e``
marker) drives the UI in headless Chromium with Playwright against a uvicorn server over the same fakes:

    pip install -e ".[e2e]" && python -m playwright install --only-shell chromium
    pytest -m e2e
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from spire.llm.fake import DIGESTS

from conftest import FIXTURES, sse_events, upload

BATCH1 = sorted((FIXTURES / "batch1").glob("*.sql"))
FULL = FIXTURES / "batch2" / "00_full_migration.sql"
EXPECTED = sorted((FIXTURES / "expected").glob("b2_*.json"))
FULL_IDS = ["00_full_migration:3", "00_full_migration:6", "00_full_migration:9", "00_full_migration:12",
            "00_full_migration:14", "00_full_migration:17", "00_full_migration:19", "00_full_migration:21",
            "00_full_migration:25"]
B2_06 = "00_full_migration:25"
REFRESH = "proc:dbo.usp_refreshstatusranking"
PROCESS = "proc:dbo.usp_processorderbatch"
NIGHTLY = "proc:dbo.usp_runnightlybatch"
WRITE_AUDIT = "proc:dbo.usp_writeauditentry"


def _expected_events():
    """The hand-authored expectations in full-migration order (01, 02, 03, 04a, 04b, 05a–c, 06)."""
    out = []
    for f in EXPECTED:
        out += json.loads(f.read_text(encoding="utf-8"))["events"]
    return out


def _hop_sets(doc: dict) -> dict[str, list[str]]:
    got: dict[str, list[str]] = {}
    for nodes in doc["hops"].values():
        for n in nodes:
            got.setdefault(str(n["hop"]), []).append(n["node_id"])
    return {h: sorted(ids) for h, ids in got.items()}


def _nodes(doc: dict) -> dict[str, dict]:
    return {n["node_id"]: n for bucket in doc["hops"].values() for n in bucket}


def _line_of(path: Path, needle: str) -> int:
    return next(i for i, ln in enumerate(path.read_text(encoding="utf-8").splitlines(), 1) if needle in ln)


# --- A: API over fake services -----------------------------------------------------------------------------
class TestIngestion:
    def test_batch1_stages_and_counts(self, make_api, fixtures_dir):
        client, _ = make_api()
        ev = upload(client, 1, BATCH1)
        stages = [d["stage"] for n, d in ev if n == "stage"]
        assert stages == ["split", "catalog", "resolve", "lineage", "scan_code", "graph", "hits", "embed", "index"]
        assert ev[-1][0] == "complete"
        scan = next(d for n, d in ev if n == "stage" and d["stage"] == "scan_code")
        assert scan["status"] == "skipped" and scan["reason"] == "no application files"
        counts = next(d for n, d in ev if n == "counts")
        golden = json.loads((fixtures_dir / "expected" / "batch1_catalog.json").read_text(encoding="utf-8"))
        assert counts["tables"] == len(golden["tables"]) == 7
        assert (counts["procs"], counts["funcs"], counts["views"], counts["triggers"]) == (10, 3, 2, 1)
        assert (counts["synonyms"], counts["constraints"], counts["columns"]) == (2, 20, 37)
        assert counts["call_edges"] == 7 and counts["result_set_columns"] == 14
        index = next(d for n, d in ev if n == "stage" and d["stage"] == "index")
        assert index["status"] == "indexed" and index["pending"] == 0 and index["objects"] == 25
        assert next(d for n, d in ev if n == "stage" and d["stage"] == "embed")["status"] == "running"
        h = client.get("/api/health").json()
        assert h["batch1"] and not h["batch2"] and h["ollama"] == "ready" and h["qdrant"] == "memory"

    def test_full_migration_nine_events(self, make_api):
        client, _ = make_api()
        upload(client, 1, BATCH1)
        ev = upload(client, 2, [FULL])
        assert ev[-1] == ("complete", {"events": FULL_IDS, "warnings": 0})
        assert next(d for n, d in ev if n == "counts")["events"] == 9
        listed = client.get("/api/events").json()["events"]
        assert [e["id"] for e in listed] == FULL_IDS
        assert [e["blockers"] for e in listed] == [2, 0, 0, 3, 3, 0, 0, 0, 2]

    def test_job_replay_and_status(self, make_api):
        client, _ = make_api()
        r = client.post("/api/batches/1", files=[("files", (p.name, p.read_bytes())) for p in BATCH1])
        jid = r.json()["job_id"]
        first = sse_events(client, f"/api/jobs/{jid}/events")
        assert sse_events(client, f"/api/jobs/{jid}/events") == first        # replayable after the fact
        assert client.get(f"/api/jobs/{jid}").json()["status"] == "complete"
        assert client.get("/api/jobs/nope").status_code == 404

    def test_reupload_batch1_resets_migration(self, loaded_api):
        client, _ = loaded_api
        upload(client, 1, BATCH1)
        assert client.get("/api/events").status_code == 409

    def test_warnings_are_streamed(self, make_api, tmp_path):
        client, _ = make_api()
        extra = tmp_path / "07_extra.sql"
        extra.write_text("CREATE PROCEDURE dbo.usp_X AS SELECT a FROM dbo.NoSuchTable;\nGO\n", encoding="utf-8")
        ev = upload(client, 1, [*BATCH1, extra])
        warnings = [d["message"] for n, d in ev if n == "warning"]
        assert any("dbo.nosuchtable" in w for w in warnings)
        assert ev[-1][0] == "complete" and ev[-1][1]["warnings"] == len(warnings)

    @pytest.mark.parametrize("case", ["batch2_first", "not_sql", "empty", "parse_error_job"])
    def test_errors(self, make_api, tmp_path, case):
        client, _ = make_api()
        if case == "batch2_first":
            r = upload(client, 2, [FULL], expect=409)
            assert "Batch 1" in r.json()["detail"]
            assert client.get("/api/events").status_code == 409
            assert client.get("/api/summary").status_code == 409
        elif case == "not_sql":
            bad = tmp_path / "notes.txt"
            bad.write_text("hello", encoding="utf-8")
            assert "notes.txt" in upload(client, 1, [bad], expect=415).json()["detail"]
        elif case == "empty":
            assert client.post("/api/batches/1").status_code in (400, 422)
        else:   # an unreadable file still completes, with warnings rather than a crash
            junk = tmp_path / "junk.sql"
            junk.write_text("CREATE TABLE ((( nonsense\nGO\n", encoding="utf-8")
            ev = upload(client, 1, [junk])
            assert ev[-1][0] in ("complete", "error")
            assert client.get("/api/health").status_code == 200


class TestImpact:
    @pytest.mark.parametrize("index", range(9), ids=FULL_IDS)
    def test_blast_radius_matches_expected(self, loaded_api, index):
        client, _ = loaded_api
        want = _expected_events()[index]
        doc = client.get(f"/api/events/{FULL_IDS[index]}/blast-radius").json()
        assert (doc["event"]["type"], doc["event"]["target"]) == (want["type"], want["target"])
        assert set(want["flags"]) <= set(doc["event"]["flags"])
        assert {b["node_id"]: b["reason"] for b in doc["blockers"]} == want["blockers"]
        assert sorted(i["node_id"] for i in doc["info"]) == sorted(want["info"])
        assert _hop_sets(doc) == {h: sorted(ids) for h, ids in want["hops"].items()}
        nodes = _nodes(doc)
        assert {n: nodes[n]["severity"] for n in want["severity"]} == want["severity"]
        assert {n: nodes[n]["path_kind"] for n in want["path_kind"]} == want["path_kind"]
        for n, flags in want["flags_required"].items():
            assert set(flags) <= set(nodes[n]["flags"]), n
        for n in want["forbidden"]:
            assert n not in nodes

    def test_b2_06_alias_refs_and_paths(self, loaded_api):
        client, _ = loaded_api
        doc = client.get(f"/api/events/{B2_06}/blast-radius").json()
        nodes = _nodes(doc)
        refs = nodes[PROCESS]["resolved_refs"]
        assert any(r["alias"] == "o" and r["binds_to"] == ["column:dbo.orders.status"] for r in refs)
        assert nodes[NIGHTLY]["path_kind"] == "call" and nodes[NIGHTLY]["hop"] == 2
        assert nodes["proc:dbo.usp_getcustomerstatusreport"]["path_kind"] == "data"
        assert all(n["audit"] is None for n in nodes.values())        # nothing audited yet
        assert [e for e in doc["edges"] if e[1] == NIGHTLY]

    def test_data_paths_param(self, loaded_api):
        client, _ = loaded_api
        want = _expected_events()[2]["with_data_paths"]
        doc = client.get(f"/api/events/{FULL_IDS[2]}/blast-radius", params={"data_paths": "true"}).json()
        assert _hop_sets(doc) == {h: sorted(ids) for h, ids in want["hops"].items()}
        assert doc["params"]["data_paths"] is True

    def test_unknown_event_and_bad_params(self, loaded_api):
        client, _ = loaded_api
        assert client.get("/api/events/nope/blast-radius").status_code == 404
        assert client.get(f"/api/events/{B2_06}/blast-radius", params={"max_hops": 0}).status_code == 422
        assert client.get("/api/events/00_full_migration%3A25").json()["type"] == "TYPE_CHANGE"

    def test_call_graph(self, loaded_api):
        client, _ = loaded_api
        cg = client.get(f"/api/nodes/{NIGHTLY}/call-graph").json()
        callees = {c["node_id"]: c for c in cg["callees"]}
        assert set(callees) == {PROCESS, REFRESH, WRITE_AUDIT}
        site = callees[PROCESS]["sites"][0]
        assert site["output_bindings"] == {"@laststatus": "@last", "@processedcount": "@cnt"}
        assert site["arg_bindings"]["@status"]["kind"] == "literal" and site["in_try"] and site["return_var"] == "@rc"
        assert len(callees[WRITE_AUDIT]["sites"]) == 2
        grand = {c["node_id"] for c in callees[PROCESS]["children"]}
        assert grand == {"proc:dbo.usp_getordersbystatus", WRITE_AUDIT}
        assert cg["callers"] == []
        up = client.get(f"/api/nodes/{WRITE_AUDIT}/call-graph", params={"depth": 1}).json()
        assert {c["node_id"] for c in up["callers"]} == {PROCESS, NIGHTLY, "proc:dbo.usp_archiveclosedorders"}
        assert all(c["children"] == [] for c in up["callers"])

    def test_node_card_and_source(self, loaded_api):
        client, _ = loaded_api
        card = client.get(f"/api/nodes/{REFRESH}").json()
        assert card["kind"] == "proc" and card["uses_synonyms"] and card["payload"]["uses_synonyms"]
        assert "definition" not in card and card["has_definition"]
        assert any(r["node_id"] == PROCESS for r in card["related"])      # both write dbo.ordersummary
        src = client.get(f"/api/nodes/{REFRESH}/source", params={"event_id": B2_06}).json()
        closed = _line_of(FIXTURES / "batch1" / "06_procedure_chains.sql", "WHERE ls.CurrentStatus <> 'Closed'")
        assert src["lines"][0]["n"] == src["start_line"]
        lines = {h["line"]: h["bindings"] for h in src["highlights"]}
        assert closed in lines
        assert any(b["binds_to"] == ["column:dbo.orders.status"] for b in lines[closed])
        assert "ALTER TABLE dbo.Orders ALTER COLUMN Status INT" in src["event"]["statement"]
        assert client.get("/api/nodes/proc:dbo.nope").status_code == 404

    def test_summary(self, loaded_api):
        client, _ = loaded_api
        s = client.get("/api/summary").json()
        assert s["counts"]["procs"] == 10 and len(s["events"]) == 9
        assert s["top_authority"][0]["node_id"] == "table:dbo.orders"
        assert s["flags"]["has_dynamic_sql"] == 1 and s["flags"]["schemabound"] == 2
        assert s["index"]["status"] == "indexed"


class TestSearch:
    def test_filters(self, loaded_api):
        client, _ = loaded_api
        ids = {h["node_id"] for h in client.get("/api/search", params={"flags": "insert_exec"}).json()["hits"]}
        assert ids == {PROCESS, "proc:dbo.usp_archiveclosedorders"}
        r = client.get("/api/search", params={"q": "orders", "types": "SYNONYM", "mode": "lexical"}).json()
        assert {h["object_type"] for h in r["hits"]} == {"SYNONYM"}
        dyn = client.get("/api/search", params={"flags": "dynamic_sql"}).json()["hits"]
        assert [h["node_id"] for h in dyn] == ["proc:dbo.usp_searchcustomers"]
        assert "text" not in dyn[0]["payload"]

    def test_exact_synonym_returns_target(self, loaded_api):
        client, _ = loaded_api
        r = client.get("/api/search", params={"q": "dbo.syn_Orders", "mode": "exact"}).json()
        assert [h["node_id"] for h in r["hits"]][:2] == ["synonym:dbo.syn_orders", "table:dbo.orders"]

    def test_semantic_and_hybrid_online(self, loaded_api):
        client, _ = loaded_api
        r = client.get("/api/search", params={"q": "customer loyalty discount", "mode": "semantic"})
        assert r.status_code == 200 and r.json()["mode"] == "semantic" and r.json()["hits"]
        h = client.get("/api/search", params={"q": "nightly batch status ranking"}).json()
        assert h["mode"] == "semantic" and h["notice"] is None

    def test_bad_requests(self, loaded_api):
        client, _ = loaded_api
        assert client.get("/api/search", params={"q": "x", "flags": "nope"}).status_code == 422
        assert client.get("/api/search", params={"q": "x", "mode": "fuzzy"}).status_code == 422


class TestAudit:
    def test_audit_sse_sequence_cache_and_refresh(self, loaded_api):
        client, fake = loaded_api
        url = f"/api/events/{B2_06}/audit/{REFRESH}"
        ev = sse_events(client, url)
        names = [n for n, _ in ev]
        assert names[0] == "audit_started" and names[1] == "severity" and names[-1] == "verdict"
        assert set(names[2:-1]) == {"reason_delta"} and len(names) > 4
        rec = ev[-1][1]
        assert rec["status"] == "done" and rec["source"] == "llm" and not rec["cached"]
        assert rec["verdict"]["severity"] == ev[1][1]["severity"] == "HARD_BREAK"
        assert "".join(d["text"] for n, d in ev if n == "reason_delta") == rec["verdict"]["reason"]
        assert rec["model"] == "qwen3:8b" and rec["model_digest"] == DIGESTS["qwen3:8b"]
        calls = len(fake.requests)
        again = sse_events(client, url)
        assert [n for n, _ in again] == ["verdict"] and again[0][1]["cached"] and len(fake.requests) == calls
        fresh = sse_events(client, url, params={"refresh": "true"})
        assert fresh[-1][1]["cached"] is False and len(fake.requests) == calls + 1
        badge = _nodes(client.get(f"/api/events/{B2_06}/blast-radius").json())[REFRESH]["audit"]
        assert badge["status"] == "done" and badge["severity"] == "HARD_BREAK"
        assert [r["node_id"] for r in client.get(f"/api/events/{B2_06}/audits").json()["records"]] == [REFRESH]

    def test_audit_unknown_targets(self, loaded_api):
        client, _ = loaded_api
        assert client.get(f"/api/events/{B2_06}/audit/{WRITE_AUDIT}").status_code == 404     # not in the radius
        assert client.get(f"/api/events/nope/audit/{REFRESH}").status_code == 404
        assert client.post(f"/api/events/{B2_06}/audit-all", json={"node_ids": [WRITE_AUDIT]}).status_code == 404

    def test_audit_all_priority_order(self, loaded_api, blast, batch1_graph):
        from spire.llm.queue import order_nodes

        client, fake = loaded_api
        r = client.post(f"/api/events/{B2_06}/audit-all")
        assert r.status_code == 202 and r.json()["total"] == 10
        ev = sse_events(client, f"/api/jobs/{r.json()['job_id']}/events")
        want = order_nodes(blast("06_status_to_int.sql"), batch1_graph)
        assert ev[0] == ("queued", {"order": want})
        assert [d["node_id"] for n, d in ev if n == "verdict"] == want
        assert [d for n, d in ev if n == "progress"][-1] == {"done": 10, "total": 10}
        assert ev[-1] == ("complete", {"records": 10, "by_status": {"done": 10}, "pending": 0})
        assert fake.max_in_flight == 1
        q = client.get("/api/audit/queue").json()
        assert q["counts"]["done"] == 10 and q["ollama"] == "ready"
        assert {x["event_id"] for x in q["done"]} == {B2_06}
        perf = client.get("/api/summary").json()["performance"]
        assert perf[q["audit_model"]]["audits"] == 10 and "p95" in perf[q["audit_model"]]["prompt_eval_count"]

    def test_audit_subset(self, loaded_api):
        client, _ = loaded_api
        r = client.post(f"/api/events/{B2_06}/audit-all", json={"node_ids": [NIGHTLY, REFRESH]})
        ev = sse_events(client, f"/api/jobs/{r.json()['job_id']}/events")
        assert ev[0][0] == "queued" and set(ev[0][1]["order"]) == {NIGHTLY, REFRESH}
        assert ev[-1][1]["by_status"] == {"done": 2}


class TestHealth:
    def test_health_ready(self, make_api):
        client, _ = make_api()
        h = client.get("/api/health").json()
        assert h == {**h, "api": "ok", "ollama": "ready", "qdrant": "memory", "workspace": "default"}
        o = client.get("/api/health/ollama").json()
        assert o["status"] == "ready" and o["resolved_audit_model"].startswith("qwen3:8b")
        assert any(s["key"] == "ollama.chat.num_ctx" for s in o["settings"])

    def test_services_down(self, make_api):
        client, _ = make_api(online=False)
        h = client.get("/api/health").json()
        assert h["ollama"] == "offline" and h["api"] == "ok"
        o = client.get("/api/health/ollama").json()
        reach = next(c for c in o["checks"] if c["name"] == "reachability")
        assert reach["status"] == "fail" and "install" in reach["message"]

    def test_unknown_before_preflight(self, make_api):
        client, _ = make_api(preflight=False)
        assert client.get("/api/health").json()["ollama"] == "unknown"

    def test_index_page(self, make_api):
        client, _ = make_api(preflight=False)
        r = client.get("/")
        assert r.status_code == 200 and "Spire" in r.text

    async def test_poller_rechecks(self):
        from spire.api.app import _poller

        calls = []

        class S:
            async def refresh_ollama(self):
                calls.append(1)
                if len(calls) == 2:
                    raise RuntimeError("boom")        # a failing poll does not stop the loop

        ticks = []

        async def sleep(s):
            ticks.append(s)
            if len(ticks) > 3:
                raise _Stop

        class _Stop(Exception):
            pass

        with pytest.raises(_Stop):
            await _poller(S(), 15.0, sleep)
        assert ticks == [15.0] * 4 and len(calls) == 3


# --- A (M14): application code through the API ------------------------------------------------------------
APP_DIR = FIXTURES / "app"
APP_FILES = [(p.relative_to(FIXTURES).as_posix(), p) for p in sorted(APP_DIR.rglob("*")) if p.suffix in (".cs", ".py")]
COUNT_SHIPPED = "cs_method:SpireSales.Data.OrderRepository.CountShipped"
MARK_SHIPPED = "py_function:order_service.mark_shipped"
CS_ORDER = "cs_class:SpireSales.Data.Order"


@pytest.fixture
def app_api(make_api, tmp_path):
    """Batch 1 = the SQL fixtures + ``tests/fixtures/app/**`` (relative names, plus an excluded EF migration),
    Batch 2 = the full migration. Returns ``(client, fake, batch 1 events, upload response)``."""
    client, fake = make_api()
    mig = tmp_path / "Init.cs"
    mig.write_text("public class Init { void Up() { var s = \"DROP TABLE dbo.Orders\"; } }", encoding="utf-8")
    files = [*BATCH1, *APP_FILES, ("app/csharp/Migrations/Init.cs", mig)]
    r = client.post("/api/batches/1", files=[("files", (n, p.read_bytes(), "text/plain"))
                                              for n, p in [x if isinstance(x, tuple) else (x.name, x) for x in files]])
    assert r.status_code == 202, r.text
    ev = sse_events(client, f"/api/jobs/{r.json()['job_id']}/events")
    assert ev[-1][0] == "complete", ev[-1]
    assert upload(client, 2, [FULL])[-1][0] == "complete"
    return client, fake, ev, r.json()


class TestAppApi:
    def test_mixed_upload_stages_counts_and_skips(self, app_api):
        _, _, ev, resp = app_api
        assert resp["skipped"] == [{"file": "app/csharp/Migrations/Init.cs", "reason": "excluded"}]
        assert "app/csharp/OrderRepository.cs" in resp["files"] and "app/python/order_service.py" in resp["files"]
        stages = [d["stage"] for n, d in ev if n == "stage"]
        assert stages == ["split", "catalog", "resolve", "lineage", "scan_code", "graph", "hits", "embed", "index"]
        scan = next(d for n, d in ev if n == "stage" and d["stage"] == "scan_code")
        assert (scan["files"], scan["objects"], scan["refs"]) == (2, 21, 62)
        assert any("Migrations/Init.cs" in d.get("message", "") for n, d in ev if n == "warning")
        counts = ev[-1][1]["counts"]
        assert counts["code_files"] == 2
        assert (counts["cs_classes"], counts["cs_methods"]) == (4, 7)
        assert (counts["py_modules"], counts["py_classes"], counts["py_functions"]) == (1, 2, 7)
        assert counts["app_edges"] == 62
        assert counts["tables"] == 7 and counts["procs"] == 10              # the SQL side is unchanged
        index = next(d for n, d in ev if n == "stage" and d["stage"] == "index")
        assert index["objects"] == 25 + 21

    def test_sql_only_counts_have_zero_app(self, loaded_api):
        client, _ = loaded_api
        counts = client.get("/api/summary").json()["counts"]
        assert counts["tables"] == 7
        assert counts["code_files"] == counts["cs_methods"] == counts["py_functions"] == counts["app_edges"] == 0

    @pytest.mark.parametrize("case", ["js", "app_only", "batch2_cs"])
    def test_rejections(self, make_api, tmp_path, case):
        client, _ = make_api()
        if case == "js":
            js = tmp_path / "util.js"
            js.write_text("export {}", encoding="utf-8")
            r = upload(client, 1, [*BATCH1, js], expect=415)
            assert "util.js" in r.json()["detail"] and ".cs" in r.json()["detail"]
        elif case == "app_only":
            r = upload(client, 1, APP_FILES, expect=400)
            assert ".sql" in r.json()["detail"]
        else:
            upload(client, 1, BATCH1)
            r = upload(client, 2, [APP_FILES[0]], expect=415)
            assert "only .sql" in r.json()["detail"]

    def test_search_languages_and_app_types(self, app_api):
        client, *_ = app_api
        py = client.get("/api/search", params={"languages": "python"}).json()["hits"]
        assert py and {h["payload"]["language"] for h in py} == {"python"}
        cs = client.get("/api/search", params={"languages": "csharp", "types": "CS_METHOD"}).json()["hits"]
        assert COUNT_SHIPPED in {h["node_id"] for h in cs}
        assert {h["payload"]["object_type"] for h in cs} == {"CS_METHOD"}
        sql = client.get("/api/search", params={"languages": "sql", "types": "PROC"}).json()["hits"]
        assert sql and all(h["node_id"].startswith("proc:") for h in sql)
        funcs = client.get("/api/search", params={"types": "PY_FUNC"}).json()["hits"]
        assert MARK_SHIPPED in {h["node_id"] for h in funcs}
        assert client.get("/api/search", params={"languages": "java"}).status_code == 422
        assert client.get("/api/search", params={"types": "NOPE"}).status_code == 422

    def test_app_node_card(self, app_api):
        client, *_ = app_api
        card = client.get(f"/api/nodes/{COUNT_SHIPPED}").json()
        assert card["kind"] == "cs_method" and card["language"] == "csharp"
        assert card["file_path"] == "app/csharp/OrderRepository.cs"
        assert card["parent"] == "cs_class:SpireSales.Data.OrderRepository"
        assert set(card["framework_tags"]) == {"ado_net"}
        assert card["payload"]["object_type"] == "CS_METHOD" and card["payload"]["language"] == "csharp"
        py = client.get(f"/api/nodes/{MARK_SHIPPED}").json()
        assert py["language"] == "python" and py["parent"] == "py_module:order_service"

    def test_blast_radius_languages_and_app_source(self, app_api):
        client, *_ = app_api
        nodes = _nodes(client.get(f"/api/events/{B2_06}/blast-radius").json())
        assert nodes[COUNT_SHIPPED]["language"] == "csharp" and nodes[COUNT_SHIPPED]["hop"] == 1
        assert nodes[MARK_SHIPPED]["language"] == "python" and nodes[MARK_SHIPPED]["path_kind"] == "app"
        assert nodes[CS_ORDER]["severity"] == "hard"
        assert nodes[REFRESH]["language"] == "sql"
        src = client.get(f"/api/nodes/{COUNT_SHIPPED}/source", params={"event_id": B2_06}).json()
        where = _line_of(APP_DIR / "csharp" / "OrderRepository.cs", "WHERE o.Status = 'Shipped'")
        assert src["language"] == "csharp" and where == 70
        assert where in {h["line"] for h in src["highlights"]}
        assert {ln["n"] for ln in src["lines"]} >= {where}

    def test_sql_radius_unchanged_by_app_code(self, app_api, loaded_api):
        app_client, *_ = app_api
        sql_client, _ = loaded_api
        for ev_id in FULL_IDS:
            with_app = _nodes(app_client.get(f"/api/events/{ev_id}/blast-radius").json())
            sql_only = _nodes(sql_client.get(f"/api/events/{ev_id}/blast-radius").json())
            sql_part = {k: (v["hop"], v["severity"]) for k, v in with_app.items() if v["language"] == "sql"}
            assert sql_part == {k: (v["hop"], v["severity"]) for k, v in sql_only.items()}, ev_id


# --- D (M15): graph view + Mermaid (PLAN.md §11.1) ----------------------------------------------------------
import re  # noqa: E402

CURRENT_STATUS = "column:dbo.ordersummary.currentstatus"
STATUS_REPORT = "proc:dbo.usp_getcustomerstatusreport"
_M_NODE = re.compile(r'^(n\d+)(\[\(|\{\{|\{|>|\(\(|\(\[|\[)"([^"]*)"(\)\]|\}\}|\}|\]|\)\)|\]\))$')
_M_LINK = re.compile(r'^(n\d+) (?:(?:--|-\.|==) "([^"]*)" )?(-->|\.->|==>|--x) (n\d+)$')


def check_mermaid(text: str) -> dict:
    """Structural check of the emitted Mermaid subset; returns the declared nodes and links."""
    lines = [ln.strip() for ln in text.strip().split("\n")]
    assert lines[0] == "flowchart LR"
    depth, nodes, links, classdefs, styles, classes = 0, set(), [], set(), [], []
    for ln in lines[1:]:
        if not ln or ln.startswith("%%"):
            continue
        if ln.startswith("subgraph "):
            assert re.fullmatch(r'subgraph lane\d\["[^"]+"\]', ln), ln
            depth += 1
        elif ln == "end":
            depth -= 1
            assert depth >= 0
        elif ln.startswith("linkStyle "):
            styles.append([int(i) for i in ln.split()[1].split(",")])
        elif ln.startswith("classDef "):
            classdefs.add(ln.split()[1])
        elif ln.startswith("class "):
            _, nid, cls = ln.split()
            classes.append((nid, cls))
        elif m := _M_LINK.match(ln):
            links.append((m.group(1), m.group(4)))
        else:
            m = _M_NODE.match(ln)
            assert m, f"unrecognized Mermaid line: {ln!r}"
            nodes.add(m.group(1))
    assert depth == 0
    assert all(a in nodes and b in nodes for a, b in links), "link endpoint not declared"
    assert all(0 <= i < len(links) for idx in styles for i in idx)
    assert all(n in nodes and c in classdefs for n, c in classes)
    return {"nodes": nodes, "links": links}


def _gv(client, event=B2_06, **params):
    r = client.get(f"/api/events/{event}/graph-view", params=params)
    assert r.status_code == 200, r.text
    return r.json()


def _edge(view, source, target):
    found = [e for e in view["edges"] if e["source"] == source and e["target"] == target]
    assert found, f"no edge {source} → {target}"
    return found[0]


class TestGraphView:
    NODE_FIELDS = {"id", "label", "layer", "asset_kind", "hop", "severity", "severity_source", "is_seed",
                   "is_blocker", "is_via", "impact_score", "hits_authority", "hits_hub", "size", "file_path",
                   "start_line", "path_kind", "upstream_kind", "best_path"}

    def test_b2_06_payload(self, app_api):
        client, *_ = app_api
        v = _gv(client)
        ids = {n["id"] for n in v["nodes"]}
        assert {n["layer"] for n in v["nodes"]} >= {"mutation", "tsql", "csharp", "python"}
        assert all(e["source"] in ids and e["target"] in ids for e in v["edges"])
        assert all(self.NODE_FIELDS <= set(n) for n in v["nodes"])
        assert all(0.0 <= n["size"] <= 1.0 for n in v["nodes"])
        seed = [n for n in v["nodes"] if n["is_seed"]]
        assert [n["id"] for n in seed] == ["column:dbo.orders.status"] and seed[0]["hop"] == 0
        blk = [e for e in v["edges"] if e["is_blocker"]]
        assert len(blk) == 2 and {e["edge_kind"] for e in blk} == {"blocks"}
        assert {e["target"] for e in blk} == {n["id"] for n in v["nodes"] if n["is_blocker"]}
        radius = _nodes(client.get(f"/api/events/{B2_06}/blast-radius").json())
        mine = {n["id"]: n["hop"] for n in v["nodes"] if not (n["is_seed"] or n["is_blocker"] or n["is_via"])}
        assert mine == {k: r["hop"] for k, r in radius.items()}
        assert v["counts"]["nodes"] == len(v["nodes"]) and v["counts"]["edges"] == len(v["edges"])
        assert len({e["id"] for e in v["edges"]}) == len(v["edges"])

    def test_path_kinds_and_labels(self, app_api):
        client, *_ = app_api
        v = _gv(client)
        assert _edge(v, PROCESS, NIGHTLY)["path_kind"] == "call"
        assert _edge(v, PROCESS, NIGHTLY)["label"] == "EXEC line 101 · in TRY"
        assert "o.Status → dbo.orders.status" in _edge(v, "column:dbo.orders.status", REFRESH)["label"]
        cs = _edge(v, "column:dbo.orders.status", COUNT_SHIPPED)
        assert cs["path_kind"] == "app" and "OrderRepository.cs:70" in cs["label"]
        assert _edge(v, "column:dbo.orders.status", MARK_SHIPPED)["path_kind"] == "app"
        assert _edge(v, PROCESS, STATUS_REPORT)["path_kind"] == "data"      # collapsed through the column
        via = _gv(client, via=True)
        assert _edge(via, CURRENT_STATUS, STATUS_REPORT)["path_kind"] == "data"
        assert _edge(via, PROCESS, CURRENT_STATUS)["path_kind"] == "data"
        vn = next(n for n in via["nodes"] if n["id"] == CURRENT_STATUS)
        assert vn["is_via"] and vn["hop"] == 2 and vn["severity"] == "none"
        assert not any(n["is_via"] for n in v["nodes"])

    def test_filters(self, app_api):
        client, *_ = app_api
        full = _gv(client)
        cs = _gv(client, layers="csharp")
        assert all(n["layer"] == "csharp" or n["is_seed"] or n["is_blocker"] for n in cs["nodes"])
        assert any(n["layer"] == "csharp" for n in cs["nodes"])
        assert all(e["source"] in {n["id"] for n in cs["nodes"]} for e in cs["edges"])
        hard = _gv(client, severities="hard")
        assert all(n["severity"] == "hard" or n["is_seed"] or n["is_blocker"] for n in hard["nodes"])
        app = _gv(client, path_kinds="app")
        assert app["edges"] and all(e["path_kind"] == "app" for e in app["edges"] if not e["is_blocker"])
        for small in (cs, hard, app):
            assert len(small["mermaid"]) < len(full["mermaid"])
            assert small["counts"]["nodes"] < full["counts"]["nodes"]
        assert cs["params"]["layers"] == ["csharp"]
        r = client.get(f"/api/events/{B2_06}/graph-view", params={"layers": "java"})
        assert r.status_code == 422 and "java" in r.json()["detail"]
        assert client.get(f"/api/events/{B2_06}/graph-view", params={"severities": "fatal"}).status_code == 422
        assert client.get("/api/events/nope:1/graph-view").status_code == 404

    @pytest.mark.parametrize("params", [{}, {"via": True}, {"layers": "python"}, {"path_kinds": "call,data"}])
    def test_best_paths(self, app_api, params):
        client, *_ = app_api
        v = _gv(client, **params)
        seed = next(n["id"] for n in v["nodes"] if n["is_seed"])
        pairs = {(e["source"], e["target"]) for e in v["edges"]}
        for n in v["nodes"]:
            bp = n["best_path"]
            assert bp[0] == seed and bp[-1] == n["id"], n["id"]
            if not params.get("path_kinds"):
                assert all(step in pairs for step in zip(bp, bp[1:])), (n["id"], bp)

    @pytest.mark.parametrize("params", [{}, {"via": True}, {"layers": "csharp"}, {"severities": "soft"},
                                        {"path_kinds": "app"}])
    def test_mermaid_valid(self, app_api, params):
        client, *_ = app_api
        v = _gv(client, **params)
        m = check_mermaid(v["mermaid"])
        assert len(m["nodes"]) == len(v["nodes"]) and len(m["links"]) == len(v["edges"])
        assert "--x" in v["mermaid"] and "classDef hard" in v["mermaid"]

    def test_mermaid_escaping_and_truncation(self):
        from spire.api.graph_view import mermaid_text, to_mermaid

        assert mermaid_text('say "hi" <b>#x;') == "say #quot;hi#quot; #lt;b#gt;#35;x;"
        assert mermaid_text("C# Order") == "C# Order"
        assert len(mermaid_text("x" * 100)) == 60
        nodes = [{"id": "s", "label": "s", "layer": "mutation", "asset_kind": "column", "hop": 0, "severity": "none",
                  "is_seed": True, "is_blocker": False, "impact_score": 0.0}]
        nodes += [{"id": f"p{i}", "label": f"p{i}", "layer": "tsql", "asset_kind": "proc", "hop": 1,
                   "severity": "soft", "is_seed": False, "is_blocker": False, "impact_score": i / 300}
                  for i in range(250)]
        text = to_mermaid({"nodes": nodes, "edges": [{"source": "s", "target": f"p{i}", "path_kind": "schema",
                                                       "is_blocker": False, "label": ""} for i in range(250)]})
        assert "%% truncated: 51 more nodes" in text
        m = check_mermaid(text)
        assert len(m["nodes"]) == 200 and len(m["links"]) == 199

    def test_llm_verdict_wins(self, app_api):
        client, *_ = app_api
        assert _gv(client)["nodes"][3]["severity_source"] == "heuristic"
        ev = sse_events(client, f"/api/events/{B2_06}/audit/{REFRESH}")
        rec = next(d for n, d in ev if n == "verdict")
        node = next(n for n in _gv(client)["nodes"] if n["id"] == REFRESH)
        want = {"HARD_BREAK": "hard", "SOFT_IMPACT": "soft", "FALSE_POSITIVE": "false_positive"}
        assert node["severity_source"] == "llm" and node["severity"] == want[rec["verdict"]["severity"]]

    @pytest.mark.mermaid
    def test_mmdc_renders(self, app_api, tmp_path):
        import shutil
        import subprocess

        mmdc = shutil.which("mmdc")
        if mmdc is None:
            pytest.skip("Mermaid CLI (mmdc) not on PATH")
        client, *_ = app_api
        src = tmp_path / "radius.mmd"
        src.write_bytes(_gv(client, via=True)["mermaid"].encode())
        out = tmp_path / "radius.svg"
        r = subprocess.run([mmdc, "-i", str(src), "-o", str(out)], capture_output=True, text=True, timeout=120)
        assert r.returncode == 0, r.stderr
        assert out.read_text(encoding="utf-8").lstrip().startswith("<svg")

    def test_sql_only_workspace(self, loaded_api):
        client, _ = loaded_api
        v = _gv(client)
        assert {n["layer"] for n in v["nodes"]} == {"mutation", "tsql"}
        check_mermaid(v["mermaid"])


# --- E (M15): vector map (PLAN.md §11.2) -----------------------------------------------------------------------
def _vm(client, event=B2_06, **params):
    r = client.get(f"/api/events/{event}/vector-map", params=params)
    assert r.status_code == 200, r.text
    return r.json()


class TestVectorMap:
    def test_payload(self, app_api):
        client, *_ = app_api
        m = _vm(client)
        assert set(m) >= {"event_id", "points", "clusters", "explained_variance", "missing", "notice"}
        assert m["notice"] is None and m["missing"] == []
        radius = _nodes(client.get(f"/api/events/{B2_06}/blast-radius").json())
        pts = {p["node_id"]: p for p in m["points"]}
        assert set(radius) <= set(pts)
        assert all(pts[n]["in_radius"] and pts[n]["hop"] == radius[n]["hop"] for n in radius)
        assert {p["node_id"] for p in m["points"] if p["in_radius"]} == set(radius)
        assert pts["table:dbo.orders"]["role"] == "seed"
        assert any(p["role"] == "neighbor" for p in m["points"])
        assert {p["layer"] for p in m["points"]} >= {"tsql", "csharp", "python"}
        for p in m["points"]:
            assert -1.0 <= p["x"] <= 1.0 and -1.0 <= p["y"] <= 1.0
            assert p["nearest_in_radius"] in radius and p["nearest_in_radius"] != p["node_id"]
            assert p["semantic_only"] == (p["role"] == "neighbor" and p["similarity"] >= 0.75)
        assert len(m["clusters"]) >= 2 and all(c["label"] for c in m["clusters"])
        assert sum(c["size"] for c in m["clusters"]) == len(m["points"])
        assert len(m["explained_variance"]) == 2 and m["explained_variance"][0] >= m["explained_variance"][1]

    def test_deterministic_and_params(self, app_api):
        client, *_ = app_api
        a = _vm(client)
        client.app.state.spire.ws.vector_maps.clear()
        b = _vm(client)
        assert [(p["node_id"], p["x"], p["y"], p["cluster"]) for p in a["points"]] == \
               [(p["node_id"], p["x"], p["y"], p["cluster"]) for p in b["points"]]
        none = _vm(client, related=0)
        assert not any(p["role"] == "neighbor" for p in none["points"])
        assert len(_vm(client, limit=10)["points"]) == 10
        assert client.get(f"/api/events/{B2_06}/vector-map", params={"limit": 1}).status_code == 422
        assert client.get("/api/events/nope:1/vector-map").status_code == 404

    def test_coupling_threshold_setting(self, make_api):
        from spire.config import load_settings

        assert load_settings(env={"SPIRE_VECTOR_COUPLING": "0.5"}, dotenv_path=None).vector_map.coupling_threshold \
            == 0.5

    def test_offline_ingest_has_notice(self, make_api):
        client, _ = make_api(online=False)
        upload(client, 1, [*BATCH1, *APP_FILES])
        upload(client, 2, [FULL])
        m = _vm(client)
        assert m["points"] == [] and "no embedding yet" in m["notice"] and m["missing"]

    def test_empty_index_has_notice(self, app_api):
        client, *_ = app_api
        st = client.app.state.spire
        st.ws.index = {"status": "skipped", "reason": "qdrant indexing disabled (dimension mismatch)"}
        st.ws.vector_maps.clear()
        m = _vm(client)
        assert m["points"] == [] and "dimension mismatch" in m["notice"]

    def test_small_radius_has_notice(self, app_api):
        client, *_ = app_api
        m = _vm(client, FULL_IDS[6])                        # DROP_CONSTRAINT: nothing indexed in the radius
        assert m["points"] == [] and m["notice"]


class TestProjection:
    @staticmethod
    def _blobs(n=20, dim=16, seed=0):
        import numpy as np

        rng = np.random.default_rng(seed)
        a, b = np.zeros(dim), np.zeros(dim)
        a[0], b[1] = 1.0, 1.0
        return np.vstack([a + 0.05 * rng.standard_normal((n, dim)), b + 0.05 * rng.standard_normal((n, dim))])

    def test_pca_separates_blobs_on_pc1(self):
        import numpy as np

        from spire.vector.projection import normalize, pca_2d

        x = normalize(self._blobs())
        coords, ratios = pca_2d(x)
        assert coords.shape == (40, 2) and ratios[0] > 0.5 and ratios[0] >= ratios[1]
        assert np.all(np.sign(coords[:20, 0]) == -np.sign(coords[20:, 0]))
        # sign convention: each component's largest-absolute loading is positive → same picture after negation
        coords2, _ = pca_2d(-x)
        assert np.allclose(np.abs(coords2), np.abs(coords))
        _, vt = np.linalg.svd(x - x.mean(0), full_matrices=False)[1:]
        pc1 = vt[0] if vt[0][np.argmax(np.abs(vt[0]))] > 0 else -vt[0]
        assert np.allclose(coords[:, 0], (x - x.mean(0)) @ pc1)

    def test_kmeans_two_clusters_deterministic(self):
        from spire.vector.projection import choose_k, kmeans, normalize

        x = normalize(self._blobs())
        l1, c1 = kmeans(x, 2, seed=42)
        l2, _ = kmeans(x, 2, seed=42)
        assert (l1 == l2).all() and c1.shape == (2, 16)
        assert len(set(l1[:20])) == 1 and len(set(l1[20:])) == 1 and l1[0] != l1[20]
        assert [choose_k(n) for n in (1, 2, 8, 50, 1000)] == [1, 2, 2, 5, 6]
        assert kmeans(x[:1], 3)[0].tolist() == [0]

    def test_mean_vector_normalized(self):
        import numpy as np

        from spire.vector.projection import mean_vector

        v = mean_vector([[3.0, 0.0], [0.0, 4.0]])
        assert np.isclose(np.linalg.norm(v), 1.0) and v[1] > v[0]


# --- B: static UI ------------------------------------------------------------------------------------------
STATIC = Path(__file__).resolve().parents[1] / "src" / "spire" / "static"
LANDMARKS = [
    "app-header", "main-nav", "status-bar", "ollama-pill", "qdrant-pill", "resume-audits", "theme-toggle",
    "view-ingest", "drop-batch1", "drop-batch2", "file-batch1", "file-batch2", "stages-batch1", "stages-batch2",
    "count-chips", "view-explore", "search-form", "search-q", "search-mode", "search-types", "search-flags",
    "search-results", "node-card", "call-tree", "related", "view-cascade", "event-list", "event-header",
    "audit-all", "blocker-strip", "info-strip", "hop-1", "hop-2", "hop-3", "inspector", "audit-badge",
    "confidence", "reason", "slice-notice", "fix", "copy-fix", "stmt-pane", "source-pane", "toast",
    # M14: application code
    "folder-batch1", "pick-folder-batch1", "search-languages", "app-fix-box", "app-fix-title", "app-fix",
    "copy-app-fix", "app-fix-caution",
    # M16: graph and vector map
    "cascade-tabs", "cards-view", "graph-view", "graph-toolbar", "graph-canvas", "graph-summary", "vector-map",
    "vector-canvas", "vector-legend", "vector-notice", "export-png", "copy-mermaid", "graph-layers", "graph-kinds",
    "graph-sevs", "graph-hops", "graph-via", "layout-swimlane", "layout-radial",
]


class TestStaticUI:
    def test_served_files(self, make_api):
        client, _ = make_api(preflight=False)
        r = client.get("/")
        assert r.status_code == 200 and r.headers["content-type"].startswith("text/html")
        assert '<html lang="en">' in r.text and "/static/app.js" in r.text and "/static/styles.css" in r.text
        for name, ctype in (("app.js", "javascript"), ("styles.css", "text/css")):
            res = client.get(f"/static/{name}")
            assert res.status_code == 200 and ctype in res.headers["content-type"]
            assert res.content == (STATIC / name).read_bytes()

    def test_landmark_ids_unique(self):
        import re

        html = (STATIC / "index.html").read_text(encoding="utf-8")
        ids = re.findall(r'\bid="([^"]+)"', html)
        assert len(ids) == len(set(ids)), "duplicate ids"
        missing = [i for i in LANDMARKS if i not in ids]
        assert not missing
        js = (STATIC / "app.js").read_text(encoding="utf-8")
        used = set(re.findall(r'\$\("#([\w-]+)', js))
        assert used <= set(ids), f"app.js selects unknown ids: {sorted(used - set(ids))}"

    def test_css_light_and_dark(self):
        css = (STATIC / "styles.css").read_text(encoding="utf-8")
        assert "@media (prefers-color-scheme: dark)" in css
        assert ':root[data-theme="dark"]' in css and ':root:not([data-theme="light"])' in css
        for var in ("--bg", "--text", "--hard", "--soft", "--fp", "--pending", "--hl-ref", "--hl-affected"):
            assert css.count(f"{var}:") >= 3, var          # light, dark (media), dark (toggle)
        assert ":focus-visible" in css and "prefers-reduced-motion" in css

    def test_no_external_urls(self):
        import re

        for name in ("index.html", "styles.css", "app.js"):
            text = (STATIC / name).read_text(encoding="utf-8")
            assert not re.search(r"https?://|//cdn|@import|url\(", text), name
        html = (STATIC / "index.html").read_text(encoding="utf-8")
        assert re.findall(r'<script[^>]*src="([^"]+)"', html) == ["/static/vendor/cytoscape.min.js", "/static/app.js"]
        assert re.findall(r'<link[^>]*href="([^"]+)"', html) == ["/static/styles.css"]

    NETWORK = re.compile(r"""//cdn|src=["']https?:|href=["']https?:|fetch\(\s*["'`]https?:|import[^;\n]*from\s*["']https?:|"""
                         r"""url\(\s*["']?https?:|XMLHttpRequest|WebSocket\(|sendBeacon""")

    def test_vendor_manifest_and_offline(self):
        """Every file under static/vendor is listed in MANIFEST.json with a matching sha256 and an existing license
        file, nothing in static/ or vendor/ reaches the network (XML namespace strings and license text excepted),
        and the vendored files are stored byte-for-byte (.gitattributes ``-text``)."""
        import hashlib

        vendor = STATIC / "vendor"
        man = json.loads((vendor / "MANIFEST.json").read_text(encoding="utf-8"))
        listed = {f["file"]: f for f in man["files"]}
        licenses = {f["license_file"] for f in man["files"]}
        on_disk = {p.name for p in vendor.iterdir()} - {"MANIFEST.json"} - licenses
        assert on_disk == set(listed), "unlisted or missing vendor files"
        for name, f in listed.items():
            assert hashlib.sha256((vendor / name).read_bytes()).hexdigest() == f["sha256"], name
            assert (vendor / f["license_file"]).is_file() and f["license"] and f["version"]
            assert not f["license"].upper().startswith(("GPL", "AGPL", "GNU")), f"{name}: copyleft license"
        for path in [*STATIC.glob("*.*"), *(vendor / n for n in listed)]:
            text = path.read_text(encoding="utf-8")
            assert not self.NETWORK.search(text), path.name
        attrs = (STATIC.parents[2] / ".gitattributes").read_text(encoding="utf-8")
        assert "src/spire/static/vendor/** -text" in attrs

    def test_vendor_files_served(self, make_api):
        client, _ = make_api(preflight=False)
        r = client.get("/static/vendor/cytoscape.min.js")
        assert r.status_code == 200 and "javascript" in r.headers["content-type"]
        assert r.content == (STATIC / "vendor" / "cytoscape.min.js").read_bytes()

    def test_script_calls_existing_routes(self, make_api):
        """Every ``/api/...`` path literal in app.js matches a route of the app (template parts as wildcards)."""
        import re

        client, _ = make_api(preflight=False)
        routes = [re.compile("^" + re.sub(r"\{[^}]+\}", "[^/]+", p) + "$")
                  for p in client.get("/openapi.json").json()["paths"] if p.startswith("/api/")]
        js = (STATIC / "app.js").read_text(encoding="utf-8")
        paths = set(re.findall(r'[`"](/api/[^`"?]*)', js))
        assert len(paths) >= 12
        for p in paths:
            probe = re.sub(r"\$\{[^}]+\}", "1", p)        # "1" also fits the literal /api/batches/1
            assert any(r.match(probe) for r in routes), p

    def test_no_html_injection(self):
        js = (STATIC / "app.js").read_text(encoding="utf-8")
        for sink in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval("):
            assert sink not in js, sink


# --- C: browser E2E (Playwright, fake services) ------------------------------------------------------------
@pytest.fixture(scope="module")
def ui_server():
    """uvicorn on a free port over fake services; the FakeOllama answers the CTE alias case with its canned
    verdict (which carries a suggested fix) and can be switched offline by the test."""
    pytest.importorskip("playwright.sync_api")
    import socket
    import threading
    import time

    import uvicorn

    from spire.api.app import create_app
    from spire.config import load_settings
    from spire.llm.fake import FakeOllama

    case = json.loads((FIXTURES / "audit_cases" / "hard_cte_alias_type_change.json").read_text(encoding="utf-8"))
    fake = FakeOllama(responses={case["candidate_node"]: case["canned_response"]}, delay_s=0.005)
    app = create_app(poll=False, preflight=True, settings=load_settings(env={}, dotenv_path=None), fake=True,
                     fake_ollama=fake)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 20
    while not server.started:
        assert time.monotonic() < deadline, "uvicorn did not start"
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}", fake, case
    server.should_exit = True
    thread.join(10)


@pytest.fixture(scope="module")
def ui(ui_server):
    from playwright.sync_api import sync_playwright

    url, fake, case = ui_server
    with sync_playwright() as p:
        try:
            browser = p.chromium.launch()
        except Exception as e:  # noqa: BLE001
            pytest.skip(f"chromium not installed ({e}); run: python -m playwright install --only-shell chromium")
        ctx = browser.new_context(permissions=["clipboard-read", "clipboard-write"], base_url=url)
        page = ctx.new_page()
        errors: list[str] = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.goto("/")
        page.wait_for_selector("body[data-ready=true]")
        yield page, fake, case, errors
        browser.close()


def _click_cy_node(page, canvas: str, which: str, node_id: str) -> None:
    """A real mouse click on a Cytoscape node: wait for in-flight graph requests (a late re-render would move
    it), scroll the canvas into view, centre the node, and let Cytoscape render twice (its hit-testing uses the
    element caches of the last rendered frame), then click."""
    page.wait_for_function("!window.__spire.graphBusy")
    page.locator(canvas).scroll_into_view_if_needed()
    page.evaluate(f"(() => {{ const cy = window.__spire.{which}; cy.center(cy.$id({json.dumps(node_id)})); }})()")
    page.evaluate("new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))")
    box = page.locator(canvas).bounding_box()
    rp = page.evaluate(f"window.__spire.{which}.$id({json.dumps(node_id)}).renderedPosition()")
    assert 0 <= rp["x"] <= box["width"] and 0 <= rp["y"] <= box["height"], (rp, box)
    page.mouse.click(box["x"] + rp["x"], box["y"] + rp["y"])


def _card(page, hop: int, node: str):
    return page.locator(f'#hop-{hop} .impact-card[data-node="{node}"]')


@pytest.mark.e2e
class TestBrowserE2E:
    """PLAN.md §8.3-D group C, steps 1–8, in order on one page."""

    def test_1_upload_batch1_chips(self, ui):
        from playwright.sync_api import expect

        page, *_ = ui
        expect(page.locator("#ollama-pill")).to_have_attribute("data-status", "ready", timeout=10_000)
        expect(page.locator("#drop-batch2")).to_have_attribute("aria-disabled", "true")
        page.set_input_files("#file-batch1", [str(p) for p in BATCH1])
        expect(page.locator("#stages-batch1 .stage", has_text="complete")).to_be_visible(timeout=20_000)
        expect(page.locator('#count-chips [data-key="tables"]')).to_have_text("7 tables")
        expect(page.locator('#count-chips [data-key="procs"]')).to_have_text("10 procs")
        expect(page.locator('#count-chips [data-key="synonyms"]')).to_have_text("2 synonyms")
        stages = page.locator("#stages-batch1 .stage").all_inner_texts()
        assert [s.split(" ")[0] for s in stages[:9]] == ["split", "catalog", "resolve", "lineage", "scan_code",
                                                         "graph", "hits", "embed", "index"]
        expect(page.locator("#drop-batch2")).to_have_attribute("aria-disabled", "false")
        expect(page.locator("#ingest-summary")).to_contain_text("orders")

    def test_2_full_migration_nine_events(self, ui):
        from playwright.sync_api import expect

        page, *_ = ui
        page.set_input_files("#file-batch2", str(FULL))
        expect(page.locator("#view-cascade")).to_be_visible(timeout=20_000)
        expect(page.locator(".event-item")).to_have_count(9)
        assert page.locator(".event-item").evaluate_all("els => els.map(e => e.dataset.event)") == FULL_IDS

    def test_3_drop_loyaltytier(self, ui):
        from playwright.sync_api import expect

        page, *_ = ui
        page.click(f'.event-item[data-event="{FULL_IDS[0]}"]')
        expect(page.locator("#blocker-strip .chip")).to_have_count(2)
        expect(page.locator("#blocker-strip")).to_contain_text("fn_getcustomertierdiscount")
        expect(_card(page, 3, "proc:dbo.usp_runnightlyorderetl")).to_be_visible()
        expect(_card(page, 3, "proc:dbo.usp_archiveclosedorders")).to_be_visible()
        expect(page.locator('.impact-card[data-node="proc:dbo.usp_getcustomerstatusreport"]')).to_have_count(0)

    def test_4_status_to_int_paths(self, ui):
        from playwright.sync_api import expect

        page, *_ = ui
        page.click(f'.event-item[data-event="{B2_06}"]')
        expect(page.locator("#blocker-strip .chip")).to_have_count(2)
        nightly = _card(page, 2, NIGHTLY)
        report = _card(page, 2, "proc:dbo.usp_getcustomerstatusreport")
        expect(nightly.locator(".pk-call")).to_be_visible()
        expect(report.locator(".pk-data")).to_be_visible()
        expect(page.locator(f'.impact-card[data-node="{WRITE_AUDIT}"]')).to_have_count(0)
        tip = _card(page, 1, REFRESH).locator(".breadcrumb").get_attribute("title")
        assert "CurrentStatus ← o.Status" in tip and "o → dbo.orders" in tip

    def test_5_inspector_streams_audit(self, ui):
        from playwright.sync_api import expect

        page, _, case, _ = ui
        src = FIXTURES / "batch1" / case["source_file"]
        cte_line = _line_of(src, "o.Status AS CurrentStatus")
        closed_line = _line_of(src, "<> 'Closed'")
        _card(page, 1, REFRESH).click()
        expect(page.locator("#inspector")).to_be_visible()
        for line in (cte_line, closed_line):
            expect(page.locator(f'#source-pane .code-line.hl-ref[data-line="{line}"]')).to_be_visible()
        assert "o.Status → dbo.orders.status" in page.locator(
            f'#source-pane .code-line[data-line="{cte_line}"]').get_attribute("title")
        expect(page.locator("#stmt-pane")).to_contain_text("ALTER COLUMN Status INT")
        expect(page.locator("#audit-badge")).to_have_text("Hard break", timeout=15_000)
        expect(page.locator("#reason")).to_have_text(case["canned_response"]["reason"])
        expect(page.locator("#confidence-value")).to_have_text("85%")
        expect(page.locator(f'#source-pane .code-line.hl-affected[data-line="{closed_line}"]')).to_be_visible()
        expect(_card(page, 1, REFRESH).locator(".audit-badge")).to_contain_text("Hard break")
        page.click("#copy-fix")
        expect(page.locator("#copy-fix")).to_have_text("Copied")
        assert page.evaluate("navigator.clipboard.readText()") == case["canned_response"]["suggested_tsql_fix"]
        page.keyboard.press("Escape")
        expect(page.locator("#inspector")).to_be_hidden()

    def test_6_explorer_call_tree(self, ui):
        from playwright.sync_api import expect

        page, *_ = ui
        page.click('.nav-tab[data-view="explore"]')
        page.select_option("#search-mode", "exact")
        page.fill("#search-q", "dbo.usp_RunNightlyBatch")
        page.press("#search-q", "Enter")
        page.click(f'.result[data-node="{NIGHTLY}"]')
        tree = page.locator("#call-tree")
        expect(tree).to_contain_text("usp_processorderbatch")
        expect(tree).to_contain_text("usp_getordersbystatus")      # nested callee
        expect(tree).to_contain_text("@laststatus→@last")
        expect(tree).to_contain_text("in TRY")

    def test_7_dynamic_sql_filter(self, ui):
        from playwright.sync_api import expect

        page, *_ = ui
        page.fill("#search-q", "")
        page.check('#search-flags input[value="dynamic_sql"]')
        expect(page.locator(".result")).to_have_count(1)
        expect(page.locator(".result")).to_have_attribute("data-node", "proc:dbo.usp_searchcustomers")
        page.uncheck('#search-flags input[value="dynamic_sql"]')

    def test_8_offline_pending_then_resume(self, ui):
        from playwright.sync_api import expect

        page, fake, _, errors = ui
        fake.online = False
        page.click("#ollama-pill")
        expect(page.locator("#ollama-pill")).to_have_attribute("data-status", "offline")
        page.click('.nav-tab[data-view="ingest"]')
        page.set_input_files("#file-batch1", [str(p) for p in BATCH1])
        expect(page.locator("#stages-batch1 .stage", has_text="complete")).to_be_visible(timeout=20_000)
        expect(page.locator('#stages-batch1 [data-stage="embed"]')).to_contain_text("skipped")
        page.set_input_files("#file-batch2", str(FULL))
        expect(page.locator(".event-item")).to_have_count(9, timeout=20_000)
        page.click(f'.event-item[data-event="{B2_06}"]')
        expect(_card(page, 1, REFRESH)).to_be_visible()
        n_cards = page.locator(".impact-card").count()
        assert n_cards == 10
        page.click("#audit-all")
        expect(page.locator('.audit-badge[data-sev="pending_ollama"]')).to_have_count(n_cards, timeout=15_000)
        expect(page.locator(".audit-badge").first).to_have_text("Pending Ollama")
        expect(page.locator(".heuristic")).to_have_count(n_cards)          # the heuristic badge stays
        expect(page.locator("#resume-audits")).to_be_visible(timeout=10_000)
        order = [x["node_id"] for x in page.evaluate("fetch('/api/audit/queue').then(r => r.json())")[
            "pending_ollama"]]
        assert len(order) == n_cards

        fake.online = True
        page.click("#resume-audits")
        expect(page.locator(".impact-card[data-audit-seq]")).to_have_count(n_cards, timeout=20_000)
        expect(page.locator('.audit-badge[data-sev="pending_ollama"]')).to_have_count(0)
        expect(page.locator("#ollama-pill")).to_have_attribute("data-status", "ready")
        seq = page.locator(".impact-card").evaluate_all(
            "els => els.map(e => [e.dataset.node, Number(e.dataset.auditSeq)])")
        assert [n for n, _ in sorted(seq, key=lambda x: x[1])] == order    # highest priority first
        expect(page.locator("#resume-audits")).to_be_hidden(timeout=10_000)
        assert errors == []

    def test_9_app_code_badges_and_highlighting(self, ui, tmp_path_factory):
        """Folder upload of Batch 1 with ``tests/fixtures/app/**``; b2_06 Hop 1 shows C# and Py badges and the
        inspector on CountShipped shows highlighted C# with the WHERE line marked."""
        import shutil

        from playwright.sync_api import expect

        page, _, _, errors = ui
        root = tmp_path_factory.mktemp("upload") / "spire-sales"
        shutil.copytree(FIXTURES / "batch1", root / "db")
        shutil.copytree(APP_DIR, root / "app")
        (root / "README.txt").write_text("not uploaded: filtered on the client", encoding="utf-8")
        page.click('.nav-tab[data-view="ingest"]')
        page.set_input_files("#folder-batch1", str(root))
        expect(page.locator("#stages-batch1 .stage", has_text="complete")).to_be_visible(timeout=20_000)
        expect(page.locator('#stages-batch1 [data-stage="scan_code"]')).to_contain_text("21 objects")
        expect(page.locator('#count-chips [data-key="cs_methods"]')).to_have_text("7 C# methods")
        expect(page.locator('#count-chips [data-key="py_functions"]')).to_have_text("7 Py functions")
        expect(page.locator('#count-chips [data-key="tables"]')).to_have_text("7 tables")
        page.set_input_files("#file-batch2", str(FULL))
        expect(page.locator(".event-item")).to_have_count(9, timeout=20_000)
        page.click(f'.event-item[data-event="{B2_06}"]')
        hop1 = page.locator("#hop-1")
        expect(hop1.locator('.lang-badge[data-lang="csharp"]').first).to_have_text("C#")
        expect(hop1.locator('.lang-badge[data-lang="python"]').first).to_have_text("Py")
        expect(_card(page, 1, COUNT_SHIPPED).locator(".pk-app")).to_be_visible()
        expect(_card(page, 1, REFRESH).locator(".lang-badge")).to_have_count(0)     # SQL cards carry no badge
        _card(page, 1, COUNT_SHIPPED).click()
        expect(page.locator("#inspector")).to_be_visible()
        where = page.locator('#source-pane .code-line.hl-ref[data-line="70"]')
        expect(where).to_be_visible()
        expect(where).to_contain_text("WHERE o.Status = 'Shipped'")
        expect(page.locator("#source-pane")).to_have_attribute("data-lang", "csharp")
        line_66 = page.locator('#source-pane .code-line[data-line="66"] .code-text').inner_text()
        assert line_66.strip() == "using var conn = new SqlConnection(_connectionString);"   # spaces between tokens
        kws = page.locator("#source-pane .tok-kw").all_inner_texts()
        assert {"public", "int", "using", "new", "return"} <= set(kws)
        expect(page.locator("#source-pane .tok-str").first).to_be_visible()
        page.keyboard.press("Escape")
        page.click('.nav-tab[data-view="explore"]')
        page.fill("#search-q", "")
        page.check('#search-languages input[value="python"]')
        expect(page.locator(f'.result[data-node="{MARK_SHIPPED}"]')).to_be_visible()
        n = page.locator(".result").count()
        expect(page.locator('.result .lang-badge[data-lang="python"]')).to_have_count(n)
        page.click(f'.result[data-node="{MARK_SHIPPED}"]')
        expect(page.locator("#node-card .facts")).to_contain_text("app/python/order_service.py")
        expect(page.locator("#node-card .facts")).to_contain_text("order_service")
        page.uncheck('#search-languages input[value="python"]')
        assert errors == []

    def test_10_graph_tab(self, ui):
        """Graph tab on b2_06 with the app fixtures: layers, filters, inspector sync, radial, PNG and Mermaid."""
        from playwright.sync_api import expect

        page, _, _, errors = ui
        page.click('.nav-tab[data-view="cascade"]')
        page.click(f'.event-item[data-event="{B2_06}"]')
        page.click("#tab-graph")
        expect(page.locator("#graph-view")).to_be_visible()
        expect(page.locator("#cards-view")).to_be_hidden()
        expect(page.locator("#graph-summary")).to_contain_text("nodes", timeout=10_000)
        layers = lambda: set(page.evaluate("window.__spire.graph.nodes('[layer]').map(n => n.data('layer'))"))  # noqa: E731
        assert layers() >= {"mutation", "tsql", "csharp", "python"}
        assert page.evaluate("window.__spire.graph.nodes('.lane').length") >= 3      # lane headers
        summary = page.locator("#graph-summary").inner_text()
        assert "2 blockers" in summary and "C#" in summary and "Python" in summary

        page.uncheck('#graph-layers input[value="csharp"]')
        page.wait_for_function("!window.__spire.graph.nodes().some(n => n.id().startsWith('cs_'))")
        assert "csharp" not in layers() and "python" in layers()
        page.check('#graph-layers input[value="csharp"]')
        page.wait_for_function("window.__spire.graph.nodes().some(n => n.id().startsWith('cs_'))")

        for v in ("soft", "false_positive,pending"):
            page.uncheck(f'#graph-sevs input[value="{v}"]')
        page.wait_for_function("window.__spire.graph.nodes('[severity=\"soft\"]').length === 0")
        sevs = page.evaluate("window.__spire.graph.nodes('[layer]').map(n => [n.data('severity'), "
                             "n.data('is_seed'), n.data('is_blocker')])")
        assert all(sev == "hard" or seed or blk for sev, seed, blk in sevs)
        assert sum(1 for _, _, blk in sevs if blk) == 2
        for v in ("soft", "false_positive,pending"):
            page.check(f'#graph-sevs input[value="{v}"]')
        page.wait_for_function("window.__spire.graph.nodes('[severity=\"soft\"]').length > 0")

        # click CountShipped on the canvas: the inspector opens on it and its best path is highlighted
        _click_cy_node(page, "#graph-canvas", "graph", COUNT_SHIPPED)
        expect(page.locator("#inspector")).to_be_visible()
        expect(page.locator("#inspector-title")).to_contain_text("CountShipped")
        on_path = page.evaluate("window.__spire.graph.elements('.on-path').map(e => e.id())")
        best = page.evaluate(f"window.__spire.graph.$id('{COUNT_SHIPPED}').data('best_path')")
        assert best[0] == "column:dbo.orders.status" and best[-1] == COUNT_SHIPPED
        assert set(best) <= set(on_path) and any(i.startswith("e") for i in on_path)
        assert page.evaluate("window.__spire.graph.nodes('.dimmed').length") > 0
        page.keyboard.press("Escape")                       # closes the inspector; the path stays highlighted
        expect(page.locator("#inspector")).to_be_hidden()
        assert page.evaluate("window.__spire.graph.elements('.on-path').length") == len(on_path)
        page.keyboard.press("Escape")                       # a second Esc clears the highlight
        assert page.evaluate("window.__spire.graph.elements('.on-path, .dimmed').length") == 0

        page.click("#layout-radial")
        expect(page.locator("#layout-radial")).to_have_attribute("aria-pressed", "true")
        seed = page.evaluate("window.__spire.graph.$id('column:dbo.orders.status').position()")
        assert abs(seed["x"]) < 1e-6 and abs(seed["y"]) < 1e-6
        assert page.evaluate("window.__spire.graph.nodes('.lane').length") == 0
        page.click("#layout-swimlane")

        with page.expect_download() as dl:
            page.click("#export-png")
        path = dl.value.path()
        assert dl.value.suggested_filename == "spire-00_full_migration-25-blast-radius.png"
        assert Path(path).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
        page.click("#copy-mermaid")
        expect(page.locator("#copy-mermaid")).to_have_text("Copied")
        assert page.evaluate("navigator.clipboard.readText()").startswith("flowchart LR")
        expect(page.locator("#copy-mermaid")).to_have_text("Copy Mermaid", timeout=5_000)

        page.check("#graph-via")
        page.wait_for_function("window.__spire.graph.nodes('.via').length > 0")
        page.uncheck("#graph-via")
        assert errors == []

    def test_11_vector_map_tab(self, ui):
        from playwright.sync_api import expect

        page, _, _, errors = ui
        page.click("#tab-vector")
        expect(page.locator("#vector-map")).to_be_visible()
        expect(page.locator("#vector-legend button").first).to_be_visible(timeout=10_000)
        m = page.evaluate("window.__spire.vectorView")
        assert m["points"] and m["notice"] is None
        n_points = page.evaluate("window.__spire.vectorMap.nodes().length")
        halos = page.evaluate("window.__spire.vectorMap.nodes('.in-radius').length")
        assert n_points == len(m["points"]) and halos == sum(p["in_radius"] for p in m["points"]) > 0
        expect(page.locator("#vector-summary")).to_contain_text("in the blast radius")
        first = page.locator("#vector-legend button").first
        first.click()
        expect(first).to_have_attribute("aria-pressed", "true")
        assert page.evaluate("window.__spire.vectorMap.nodes('.dimmed').length") > 0
        first.click()
        assert page.evaluate("window.__spire.vectorMap.nodes('.dimmed').length") == 0
        target = next(p for p in m["points"] if p["in_radius"])
        _click_cy_node(page, "#vector-canvas", "vectorMap", target["node_id"])
        expect(page.locator("#inspector")).to_be_visible()
        page.keyboard.press("Escape")
        page.click("#tab-cards")
        expect(page.locator("#cards-view")).to_be_visible()
        assert errors == []
