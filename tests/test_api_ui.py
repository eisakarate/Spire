"""API (and, from M9, UI) tests — PLAN.md §8.3-D.

Group A runs the FastAPI app in-process (``TestClient``) over fake services: in-memory Qdrant, the hash
embedder (via ``FakeOllama``'s ``/api/embed``) and the canned ``FakeOllama`` chat. Groups B (static UI) and C
(Playwright E2E) land with M9.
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
        assert stages == ["split", "catalog", "resolve", "lineage", "graph", "hits", "embed", "index"]
        assert ev[-1][0] == "complete"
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
