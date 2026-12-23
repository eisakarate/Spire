"""Cascade engine tests (PLAN.md §8.3-B).

M4: ``TestGraphBuild`` (A) and ``TestRanking`` (B) — graph model, builder, HITS / Co-HITS, projection,
snapshots. M5: ``TestScenarioCascade`` (C, data-driven from ``expected/b2_*.json``), ``TestAliasCascade`` (D),
``TestCallChain`` (E), ``TestDataFlow`` (F), ``TestPositionalContracts`` (G), ``TestDecayScoring`` /
``TestBlockers`` (H), plus the CLI.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import networkx as nx
import numpy as np
import pytest

from spire.graph.model import SpireGraph
from spire.graph.projection import program_entity_weights, project_programs
from spire.graph.ranking import adjacency, cohits, cohits_propagate, dependency_edges, hits, rank_graph
from spire.graph.snapshot import graph_from_dict, graph_to_dict, hits_snapshot

ORDERS_STATUS = "column:dbo.orders.status"
PROCESS = "proc:dbo.usp_processorderbatch"
REFRESH = "proc:dbo.usp_refreshstatusranking"
NIGHTLY = "proc:dbo.usp_runnightlybatch"
ETL = "proc:dbo.usp_runnightlyorderetl"
ARCHIVE = "proc:dbo.usp_archiveclosedorders"
WRITE_AUDIT = "proc:dbo.usp_writeauditentry"
TIER_FN = "func:dbo.fn_getcustomertierdiscount"
PROTOTYPE = Path(__file__).resolve().parents[1] / "archive" / "prototype" / "co_hits.py"

PHANTOMS = {"o", "o2", "s", "b", "t", "os", "ls", "r", "sub", "ship", "rankedorders", "lateststatus",
            "#temporders", "#batch", "#dir", "#staging", "@processed", "@result"}


# --- A: graph build ---------------------------------------------------------------------------------------
class TestGraphBuild:
    def test_node_counts(self, batch1_graph):
        assert dict(batch1_graph.node_counts()) == {
            "table": 7, "column": 37, "constraint": 20, "synonym": 2, "func": 3, "view": 2, "trigger": 1,
            "proc": 10, "ocol": 36}

    def test_edge_counts(self, batch1_graph):
        assert dict(batch1_graph.edge_counts()) == {
            "has_column": 37, "has_constraint": 45, "fk": 3, "fk_rev": 3, "produces": 36, "derives": 53,
            "reads": 102, "references": 4, "writes": 23, "exec_by": 7, "invokes": 3, "computes": 2,
            "schema_bound": 9, "fires": 1, "resolves_to": 1}

    def test_no_build_warnings_or_unresolved(self, batch1_graph):
        assert batch1_graph.g.graph["warnings"] == []
        for n in batch1_graph.nodes_of("view", "proc", "func", "trigger"):
            assert batch1_graph.node(n)["unresolved_refs"] == [], n

    def test_partitions(self, batch1_graph):
        parts = {d["kind"]: d["partition"] for _, d in batch1_graph.g.nodes(data=True)}
        assert parts == {"table": "entity", "column": "entity", "ocol": "entity", "constraint": "program",
                         "view": "program", "proc": "program", "func": "program", "trigger": "program",
                         "synonym": "alias"}

    def test_bipartite_core(self, batch1_graph):
        core = nx.Graph()
        for u, v, _ in batch1_graph.edges_of("reads", "writes"):
            assert {batch1_graph.node(u)["partition"], batch1_graph.node(v)["partition"]} == {"entity", "program"}
            core.add_edge(u, v)
        assert nx.is_bipartite(core)

    def test_no_phantom_nodes(self, batch1_graph, batch1_model):
        known = batch1_model.catalog.node_ids() | set(batch1_model.ocols())
        assert set(batch1_graph.g.nodes) == known
        for n in batch1_graph.g.nodes:
            parts = n.split(":", 1)[1].split(".")
            assert not set(parts) & PHANTOMS, n

    def test_edges_carry_lines(self, batch1_graph):
        for u, v, d in batch1_graph.edges_of("reads", "writes", "exec_by", "invokes"):
            assert d["lines"], (u, v, d["kind"])

    def test_alias_resolved_reads(self, batch1_graph):
        e = batch1_graph.edge(ORDERS_STATUS, PROCESS, "reads")
        assert {"select", "where"} <= e["clauses"] and e["weight"] == 1.0
        w = batch1_graph.edge(PROCESS, ORDERS_STATUS, "writes")
        assert w["op"] == {"update"}
        e = batch1_graph.edge(ORDERS_STATUS, REFRESH, "reads")
        assert e["via_synonym"]

    def test_wildcard_and_dynamic_weights(self, batch1_graph):
        e = batch1_graph.edge("column:dbo.customers.email", "view:dbo.vw_customerdirectory", "reads")
        assert e["via_wildcard"] and e["weight"] == 0.6
        e = batch1_graph.edge("column:dbo.customers.email", "proc:dbo.usp_searchcustomers", "reads")
        assert e["via_dynamic"] and e["weight"] == 0.3
        e = batch1_graph.edge("table:dbo.customers", "proc:dbo.usp_searchcustomers", "reads")
        assert e["object_level"] and e["dynamic_unresolved"]
        assert batch1_graph.node("proc:dbo.usp_searchcustomers")["needs_review"]

    def test_data_flow_derives(self, batch1_graph):
        e = batch1_graph.edge(ORDERS_STATUS, "column:dbo.ordersummary.currentstatus", "derives")
        assert e["by"] == {PROCESS, REFRESH}
        for c in ("orderid", "customerid", "orderdate", "status", "subtotal", "netamount"):
            e = batch1_graph.edge(f"column:dbo.orders.{c}", f"column:dbo.orderarchive.{c}", "derives")
            assert e["positional"] and e["by"] == {ARCHIVE}

    def test_ocol_derivations(self, batch1_graph):
        g = batch1_graph
        assert g.edge("column:dbo.orders.subtotal", "ocol:dbo.fn_getactiveordersbycustomer.ordertotal", "derives")
        assert g.edge("ocol:dbo.vw_customerdirectory.email", "ocol:dbo.usp_listcustomerdirectory.rs1.email",
                      "derives")   # result set over a view: ocol → ocol
        assert g.edge(ORDERS_STATUS, "ocol:dbo.usp_processorderbatch.@laststatus", "derives")
        assert g.node("ocol:dbo.usp_processorderbatch.@laststatus")["ocol_kind"] == "output_param"
        assert g.node("ocol:dbo.usp_getordersbystatus.rs1.status")["rs_index"] == 1
        assert g.edge(PROCESS, "ocol:dbo.usp_processorderbatch.@laststatus", "produces")

    def test_exec_by(self, batch1_graph):
        g = batch1_graph
        pairs = {(u, v) for u, v, _ in g.edges_of("exec_by")}
        assert len(pairs) == 7 and (NIGHTLY, WRITE_AUDIT) not in pairs   # callee → caller only
        e = g.edge(WRITE_AUDIT, NIGHTLY, "exec_by")
        assert e["in_try_catch"] and e["lines"] == {104, 108} and len(e["sites"]) == 2
        e = g.edge("proc:dbo.usp_getordersbystatus", PROCESS, "exec_by")
        assert e["insert_exec_target"] == "#batch" and not e["in_try_catch"]
        e = g.edge(PROCESS, NIGHTLY, "exec_by")
        assert e["output_bindings"] == {"@laststatus": "@last", "@processedcount": "@cnt"}
        assert e["return_var"] == "@rc"
        assert e["sites"][0]["arg_bindings"]["@status"]["kind"] == "literal"

    def test_udf_and_computed_edges(self, batch1_graph):
        g = batch1_graph
        assert g.consumers(TIER_FN, "invokes") == ["column:dbo.orders.netamount", "constraint:dbo.ck_orders_discountcap",
                                                   "view:dbo.vw_orderfinancials"]
        assert g.edge(TIER_FN, "view:dbo.vw_orderfinancials", "invokes")["lines"] == {5, 6}
        assert g.providers("column:dbo.orders.netamount", "computes") == ["column:dbo.orders.customerid",
                                                                          "column:dbo.orders.subtotal"]

    def test_schema_bound_edges(self, batch1_graph):
        g = batch1_graph
        assert g.consumers("column:dbo.customers.loyaltytier", "schema_bound") == [TIER_FN]
        assert g.edge("table:dbo.orders", "view:dbo.vw_orderfinancials", "schema_bound")["columns"] == {
            "orderid", "customerid", "orderdate", "subtotal"}
        assert g.edge(TIER_FN, "view:dbo.vw_orderfinancials", "schema_bound") is not None
        assert g.providers("view:dbo.vw_customerdirectory", "schema_bound") == []

    def test_constraint_edges(self, batch1_graph):
        g = batch1_graph
        assert g.edge(ORDERS_STATUS, "constraint:dbo.orders.ix_orders_customerid_orderdate", "has_constraint")["role"] == "include"
        assert g.edge(ORDERS_STATUS, "constraint:dbo.df_orders_status", "has_constraint")["role"] == "key"
        assert g.edge("table:dbo.customers", "table:dbo.orders", "fk")["constraints"] == {"constraint:dbo.fk_orders_customers"}
        assert g.edge("column:dbo.customers.customerid", "constraint:dbo.fk_orders_customers", "has_constraint")["role"] == "ref"
        fires = g.edge("table:dbo.orders", "trigger:dbo.trg_orders_statusaudit", "fires")
        assert (fires["timing"], fires["events"], fires["update_columns"]) == ("AFTER", ["UPDATE"], ["status"])

    def test_synonyms(self, batch1_graph):
        g = batch1_graph
        assert g.consumers("synonym:dbo.syn_orders", "resolves_to") == ["table:dbo.orders"]
        remote = g.node("synonym:dbo.syn_remoteorders")
        assert not remote["resolved"] and remote["target"] == "remotedb.dbo.orders"
        assert g.consumers("synonym:dbo.syn_remoteorders") == []

    def test_program_attrs(self, batch1_graph):
        g = batch1_graph
        lst = g.node("proc:dbo.usp_listcustomerdirectory")
        assert lst["result_sets"] == 1 and lst["rs_wildcard"] and lst["has_select_star"]
        arch = g.node(ARCHIVE)
        assert arch["has_insert_exec"] and arch["has_positional_insert"] and arch["uses_temp_tables"]
        assert g.node(TIER_FN)["func_type"] == "scalar" and g.node(TIER_FN)["schemabound"]
        p = g.node(PROCESS)["params"]
        assert [(x["name"], x["direction"]) for x in p] == [("@status", "in"), ("@laststatus", "out"),
                                                            ("@processedcount", "out")]

    def test_edge_merge_and_no_phantom_edges(self):
        sg = SpireGraph()
        sg.add_node("column:dbo.t.c", "column")
        sg.add_node("proc:dbo.p", "proc")
        sg.add_edge("column:dbo.t.c", "proc:dbo.p", "reads", clauses={"select"}, lines={3}, weight=0.6)
        sg.add_edge("column:dbo.t.c", "proc:dbo.p", "reads", clauses={"where"}, lines={5}, weight=1.0)
        e = sg.edge("column:dbo.t.c", "proc:dbo.p", "reads")
        assert e["clauses"] == {"select", "where"} and e["lines"] == {3, 5} and e["weight"] == 1.0
        with pytest.raises(KeyError):
            sg.add_edge("column:dbo.t.o", "proc:dbo.p", "reads")
        with pytest.raises(ValueError):
            sg.add_edge("column:dbo.t.c", "proc:dbo.p", "uses")

    def test_snapshot_round_trip(self, batch1_graph, tmp_path):
        from spire.graph.snapshot import load_graph, save_graph

        save_graph(batch1_graph, tmp_path / "g.json")
        back = load_graph(tmp_path / "g.json")
        assert graph_to_dict(back) == graph_to_dict(batch1_graph)
        assert back.edge(ORDERS_STATUS, PROCESS, "reads")["lines"] == batch1_graph.edge(ORDERS_STATUS, PROCESS, "reads")["lines"]
        with pytest.raises(ValueError):
            graph_from_dict({"format": "other"})

    def test_projection(self, batch1_graph):
        pg = project_programs(batch1_graph)
        e = pg.edges[PROCESS, REFRESH]
        assert "column:dbo.ordersummary.currentstatus" in e["shared"] and ORDERS_STATUS in e["shared"]
        assert e["weight"] == pytest.approx(len(e["shared"]))   # all weights 1.0 → count of shared columns
        assert not pg.has_edge(WRITE_AUDIT, "view:dbo.vw_customerdirectory")
        tables = project_programs(batch1_graph, level="table")
        assert "table:dbo.auditlog" in tables.edges[WRITE_AUDIT, "trigger:dbo.trg_orders_statusaudit"]["shared"]

    def test_projection_weights_use_edge_weights(self, batch1_graph):
        rows = program_entity_weights(batch1_graph, programs=["view:dbo.vw_customerdirectory"])
        assert set(rows["view:dbo.vw_customerdirectory"].values()) == {0.6}


# --- B: ranking -------------------------------------------------------------------------------------------
def _load_prototype():
    spec = importlib.util.spec_from_file_location("prototype_co_hits", PROTOTYPE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


CORPUS = [
    SimpleNamespace(file_id="d1", token_info={"order": 3, "status": 2, "ship": 1}),
    SimpleNamespace(file_id="d2", token_info={"customer": 4, "tier": 2, "discount": 2}),
    SimpleNamespace(file_id="d3", token_info={"order": 1, "customer": 1, "archive": 2}),
    SimpleNamespace(file_id="d4", token_info={"status": 1, "rank": 3, "summary": 2}),
    SimpleNamespace(file_id="d5", token_info={"audit": 5}),
]


class TestRanking:
    def test_hits_matches_networkx(self):
        rng = np.random.default_rng(7)
        g = nx.gnp_random_graph(40, 0.12, seed=7, directed=True)
        for u, v in g.edges:
            g[u][v]["weight"] = float(rng.uniform(0.1, 1.0))
        nx_h, nx_a = nx.hits(g, max_iter=1000, tol=1e-12)
        A = nx.to_scipy_sparse_array(g, nodelist=sorted(g), weight="weight")
        h, a = hits(A, tol=1e-12, max_iter=1000)
        ref_h = np.array([nx_h[n] for n in sorted(g)])
        ref_a = np.array([nx_a[n] for n in sorted(g)])
        np.testing.assert_allclose(h, ref_h / ref_h.max(), atol=1e-6)
        np.testing.assert_allclose(a, ref_a / ref_a.max(), atol=1e-6)

    def test_dependency_view_hits_matches_networkx(self, batch1_graph):
        dg = nx.DiGraph()
        dg.add_nodes_from(batch1_graph.g.nodes)
        for (u, v), w in dependency_edges(batch1_graph).items():
            dg.add_edge(u, v, weight=w)
        nx_h, _ = nx.hits(dg, max_iter=1000, tol=1e-12)
        m = max(nx_h.values())
        for n in (PROCESS, NIGHTLY, ETL, WRITE_AUDIT):
            assert batch1_graph.node(n)["hits_hub"] == pytest.approx(nx_h[n] / m, abs=1e-5)

    def test_dependency_direction(self, batch1_graph):
        dep = dependency_edges(batch1_graph)
        assert (PROCESS, ORDERS_STATUS) in dep                    # reads reversed
        assert (PROCESS, "column:dbo.ordersummary.currentstatus") in dep   # writes kept
        assert (NIGHTLY, PROCESS) in dep and (PROCESS, NIGHTLY) not in dep  # exec_by reversed
        assert dep[(NIGHTLY, ORDERS_STATUS)] == pytest.approx(0.5)      # call closure, one level
        assert ("constraint:dbo.ck_orders_discountcap", "column:dbo.orders.customerid") in dep
        assert ("constraint:dbo.df_orders_status", "table:dbo.orders") not in dep

    def test_cohits_matches_prototype(self, tmp_path, monkeypatch):
        proto = _load_prototype()
        monkeypatch.chdir(tmp_path)   # the prototype writes new_keywords_<query>.json to the CWD
        for query, lam in ((["order"], 0.8), (["customer", "tier"], 0.5), (["audit"], 0.9)):
            docs_p, kws_p, _ = proto.calculate_cohits(CORPUS, query, lambda_scale=lam, cnt_iteration=10)
            docs, kws = cohits({d.file_id: d.token_info for d in CORPUS}, query, lam=lam, iterations=10)
            assert docs == pytest.approx(docs_p, abs=1e-12) and kws == pytest.approx(kws_p, abs=1e-12)
            expansions = json.loads((tmp_path / f"new_keywords_{'_'.join(query)}.json").read_text())
            W, _, cols = adjacency({d.file_id: d.token_info for d in CORPUS})
            y0 = np.array([1.0 if c in query else 0.0 for c in cols])
            _, _, exp_ = cohits_propagate(W, np.zeros(len(CORPUS)), y0, lam=lam, iterations=10)
            assert [sorted(cols[j] for j in e) for e in exp_] == [sorted(v) for v in expansions.values()]

    def test_normalized(self, batch1_graph):
        auths = [d["hits_authority"] for _, d in batch1_graph.g.nodes(data=True)]
        hubs = [d["hits_hub"] for _, d in batch1_graph.g.nodes(data=True)]
        assert max(auths) == pytest.approx(1.0) and max(hubs) == pytest.approx(1.0)
        assert min(auths) >= 0 and min(hubs) >= 0

    def test_top_authorities(self, batch1_graph):
        def top(kind, attr="hits_authority"):
            return max(batch1_graph.nodes_of(kind), key=lambda n: batch1_graph.node(n)[attr])

        assert top("table") == "table:dbo.orders"
        assert top("func") == TIER_FN

    def test_table_authority_includes_columns(self, batch1_graph):
        g = batch1_graph
        cols = g.consumers("table:dbo.orders", "has_column")
        assert g.node("table:dbo.orders")["hits_authority"] > max(g.node(c)["hits_authority"] for c in cols)

    def test_hub_order(self, batch1_graph):
        hub = {n: batch1_graph.node(n)["hits_hub"] for n in batch1_graph.g.nodes}
        for big in (PROCESS, ETL):
            for small in (WRITE_AUDIT, "view:dbo.vw_customerdirectory"):
                assert hub[big] > hub[small], (big, small)
        assert hub[NIGHTLY] > hub[WRITE_AUDIT]   # exec_by: orchestrating procs are hubs

    def test_call_closure_is_what_lifts_orchestrators(self, batch1_graph):
        from spire.graph.ranking import dependency_view

        A, ids = dependency_view(batch1_graph, call_closure=False)
        h, _ = hits(A)
        i = {n: k for k, n in enumerate(ids)}
        assert h[i[NIGHTLY]] < h[i[WRITE_AUDIT]]

    def test_rank_graph_returns_scores(self, batch1_model):
        from spire.graph.builder import build_graph

        sg = build_graph(batch1_model)
        scores = rank_graph(sg)
        assert set(scores) == set(sg.g.nodes)
        assert scores[PROCESS] == (sg.node(PROCESS)["hits_authority"], sg.node(PROCESS)["hits_hub"])

    def test_hits_golden(self, batch1_graph, fixtures_dir, update_golden):
        path = fixtures_dir / "expected" / "hits_scores.json"
        snap = hits_snapshot(batch1_graph)
        if update_golden:
            path.write_text(json.dumps(snap, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        if not path.exists():
            pytest.fail("hits_scores.json missing: run pytest --update-golden and review the diff")
        golden = json.loads(path.read_text(encoding="utf-8"))
        assert set(snap) == set(golden)
        for n, s in golden.items():
            assert snap[n] == pytest.approx(s, abs=1e-5), n


# ============================================================================================================
# M5 — Batch 2 events, blockers, cascade (groups C–H)
# ============================================================================================================

from functools import lru_cache  # noqa: E402

from spire.graph.blockers import find_blockers  # noqa: E402
from spire.graph.cascade import DATA_FACTOR, DECAY, blast_radius  # noqa: E402
from spire.sql.batch2_extractor import MutationEvent  # noqa: E402
from spire.sql.batch2_extractor import extract_events  # noqa: E402
from spire.sql.batching import SqlSourceFile  # noqa: E402

FIXTURES = Path(__file__).parent / "fixtures"
EXPECTED = sorted((FIXTURES / "expected").glob("b2_*.json"))
GET_REPORT = "proc:dbo.usp_getcustomerstatusreport"
GET_BY_STATUS = "proc:dbo.usp_getordersbystatus"
LIST_DIR = "proc:dbo.usp_listcustomerdirectory"
CHAINS = FIXTURES / "batch1" / "06_procedure_chains.sql"


def _line_of(path: Path, needle: str) -> int:
    return next(i for i, ln in enumerate(path.read_text(encoding="utf-8").splitlines(), 1) if needle in ln)


@pytest.fixture(scope="session")
def radius(batch1_model, batch1_graph):
    """``radius(file, index=0, **kw)`` → BlastRadius of the index-th event of a Batch 2 fixture."""
    @lru_cache(maxsize=None)
    def run(file: str, index: int = 0, data_paths: bool = False, max_hops: int = 4):
        ev = extract_events(batch1_model, [FIXTURES / "batch2" / file]).events[index]
        return blast_radius(batch1_graph, batch1_model, ev, data_paths=data_paths, max_hops=max_hops)
    return run


@pytest.fixture(scope="session")
def inline_radius(batch1_model, batch1_graph):
    def run(sql: str, index: int = 0, **kw):
        ev = extract_events(batch1_model, [SqlSourceFile.from_text("inline.sql", sql)]).events[index]
        return blast_radius(batch1_graph, batch1_model, ev, **kw)
    return run


def _scenarios():
    for f in EXPECTED:
        data = json.loads(f.read_text(encoding="utf-8"))
        for i, exp_ev in enumerate(data["events"]):
            yield pytest.param(data["file"], i, exp_ev, id=f"{f.stem}[{i}]")


def _has_subsequence(nodes, seq) -> bool:
    it = iter(nodes)
    return all(any(n == s for n in it) for s in seq)


# --- C: scenario cascades (data-driven) -------------------------------------------------------------------
class TestScenarioCascade:
    def test_nine_events_in_fixtures(self):
        assert sum(len(json.loads(f.read_text(encoding="utf-8"))["events"]) for f in EXPECTED) == 9

    @pytest.mark.parametrize("file,index,want", list(_scenarios()))
    def test_event(self, radius, file, index, want):
        ev = radius(file, index).event
        assert (ev.type, ev.target, sorted(ev.flags), ev.resolved) == (want["type"], want["target"],
                                                                       sorted(want["flags"]), True)

    @pytest.mark.parametrize("file,index,want", list(_scenarios()))
    def test_blockers_and_info(self, radius, file, index, want):
        br = radius(file, index)
        assert {b.node_id: b.reason for b in br.blockers} == want["blockers"]
        assert all(b.remediation_hint for b in br.blockers)
        assert sorted(i.node_id for i in br.info) == sorted(want["info"])

    @pytest.mark.parametrize("file,index,want", list(_scenarios()))
    def test_hops(self, radius, file, index, want):
        got = {str(h): sorted(ids) for h, ids in radius(file, index).hop_sets().items()}
        assert got == {h: sorted(ids) for h, ids in want["hops"].items()}

    @pytest.mark.parametrize("file,index,want", list(_scenarios()))
    def test_severity_flags_review(self, radius, file, index, want):
        br = radius(file, index)
        assert {n: br.node(n).severity for n in want["severity"]} == want["severity"]
        for n, flags in want["flags_required"].items():
            assert set(flags) <= br.node(n).flags, (n, br.node(n).flags)
        assert sorted(n for n, x in br.nodes.items() if x.needs_review) == sorted(want["needs_review"])
        assert {n: br.node(n).path_kind for n in want["path_kind"]} == want["path_kind"]

    @pytest.mark.parametrize("file,index,want", list(_scenarios()))
    def test_paths(self, radius, file, index, want):
        br = radius(file, index)
        for rp in want["required_paths"]:
            last = rp["nodes"][-1]
            assert any(list(p.nodes) == rp["nodes"] and p.kind == rp["kind"] for p in br.node(last).paths), rp
        for n in want["forbidden"]:
            assert n not in br
        all_paths = [p.nodes for x in br.nodes.values() for p in x.paths]
        for fp in want["forbidden_paths"]:
            assert not any(_has_subsequence(p, fp) for p in all_paths), fp
        for prefix in want.get("forbidden_via_prefix", []):
            assert not any(n.startswith(prefix) for p in all_paths for n in p), prefix
        for x in br.nodes.values():   # every path starts at the target and ends at its node
            assert all(p.nodes[0] == br.event.target and p.nodes[-1] == x.node_id for p in x.paths)

    @pytest.mark.parametrize("file,index,want", [p for p in _scenarios() if "with_data_paths" in p.values[2]])
    def test_data_paths_variant(self, radius, file, index, want):
        br = radius(file, index, data_paths=True)
        alt = want["with_data_paths"]
        got = {str(h): sorted(ids) for h, ids in br.hop_sets().items()}
        assert got == {h: sorted(ids) for h, ids in alt["hops"].items()}
        assert {n: br.node(n).path_kind for n in alt["path_kind"]} == alt["path_kind"]

    @pytest.mark.parametrize("file,index,want", [p for p in _scenarios() if "diff" in p.values[2]])
    def test_redefinition_diff(self, radius, file, index, want):
        diff = radius(file, index).event.diff
        for key, sub in want["diff"].items():
            assert diff[key] == {**diff[key], **sub}, key

    def test_no_phantom_nodes_in_any_radius(self, radius, batch1_catalog):
        known = batch1_catalog.node_ids()
        for f in EXPECTED:
            data = json.loads(f.read_text(encoding="utf-8"))
            for i in range(len(data["events"])):
                br = radius(data["file"], i)
                for x in br.nodes.values():
                    assert x.node_id in known
                    for p in x.paths:
                        assert not any(n.split(":", 1)[1].split(".")[-1] in PHANTOMS for n in p.nodes)

    def test_to_dict_shape(self, radius, batch1_graph):
        d = radius("06_status_to_int.sql").to_dict(batch1_graph)
        assert set(d) >= {"event", "target_authority", "blockers", "info", "hops", "edges"}
        assert set(d["hops"]) == {"1", "2", "3+"}
        assert [n["node_id"] for n in d["hops"]["2"]] == sorted(
            (n["node_id"] for n in d["hops"]["2"]), key=lambda i: -next(x["impact"] for x in d["hops"]["2"]
                                                                       if x["node_id"] == i))
        node = next(n for n in d["hops"]["1"] if n["node_id"] == PROCESS)
        assert {"o.Status"} <= {r["text"] for r in node["resolved_refs"]}
        assert any(r["alias"] == "o" and r["binds_to"] == [ORDERS_STATUS] for r in node["resolved_refs"])
        json.dumps(d)


# --- D: alias cascade (b2_06) -----------------------------------------------------------------------------
class TestAliasCascade:
    def test_process_reached_through_alias_at_hop1(self, radius):
        x = radius("06_status_to_int.sql").node(PROCESS)
        assert x.hop == 1 and any(list(p.nodes) == [ORDERS_STATUS, PROCESS] for p in x.paths)
        refs = {(r["alias"], r["text"]) for r in x.resolved_refs}
        assert ("o", "o.Status") in refs                       # SELECT INTO / WHERE through alias o
        assert any(r["clause"] == "set_target" for r in x.resolved_refs)   # UPDATE o SET o.Status

    def test_refresh_through_synonym_and_cte_chain(self, radius):
        x = radius("06_status_to_int.sql").node(REFRESH)
        assert x.hop == 1 and x.severity == "hard"
        line = _line_of(CHAINS, "WHERE ls.CurrentStatus <> 'Closed'")
        assert x.evidence["literal_type_conflict"] == {line}
        assert any(r["text"] == "ls.CurrentStatus" and r["line"] == line for r in x.resolved_refs)

    def test_refresh_depends_on_the_synonym_rewrite(self, monkeypatch, fixtures_dir):
        from spire.graph.builder import build_graph
        from spire.sql.batch1_loader import load_batch1
        from spire.sql.catalog import Catalog, Resolution

        real = Catalog.resolve

        def no_synonyms(self, name, _depth=0, _via=None):
            if name.canonical in self.synonyms and not self.is_external(name):
                return Resolution("unknown", name)
            return real(self, name, _depth, _via)

        monkeypatch.setattr(Catalog, "resolve", no_synonyms)
        model = load_batch1(sorted((fixtures_dir / "batch1").glob("*.sql")))
        sg = build_graph(model)
        ev = extract_events(model, [fixtures_dir / "batch2" / "06_status_to_int.sql"]).events[0]
        br = blast_radius(sg, model, ev)
        assert REFRESH not in br and PROCESS in br


# --- E: call chain ----------------------------------------------------------------------------------------
class TestCallChain:
    def test_callee_never_affected_by_callers(self, radius):
        for f in EXPECTED:
            data = json.loads(f.read_text(encoding="utf-8"))
            for i in range(len(data["events"])):
                assert WRITE_AUDIT not in radius(data["file"], i)

    def test_hard_callee_caught_by_try_is_soft(self, radius):
        x = radius("03_rename_status.sql").node(NIGHTLY)
        assert (x.severity, x.path_kind) == ("soft", "call") and "caught_by_try" in x.flags
        assert x.causes == {"call_caught"}

    def test_uncaught_hard_callee_is_hard(self, radius):
        x = radius("01_drop_loyaltytier.sql").node(ARCHIVE)   # EXEC usp_ListCustomerDirectory outside TRY
        assert x.severity == "hard" and "call" in x.causes

    def test_soft_callee_only_through_contract_surfaces(self, radius):
        assert NIGHTLY not in radius("04_schemabound_lock.sql", 0)       # nothing of processorderbatch derives
        x = radius("06_status_to_int.sql").node(NIGHTLY)                  # from SubTotal; @LastStatus from Status
        assert any("ocol:dbo.usp_processorderbatch.@laststatus" in p.nodes for p in x.paths)

    @pytest.mark.parametrize("file,index", [("03_rename_status.sql", 0), ("04_schemabound_lock.sql", 1),
                                            ("06_status_to_int.sql", 0)])
    def test_nightly_batch_at_hop2(self, radius, file, index):
        assert radius(file, index).node(NIGHTLY).hop == 2


# --- F: data flow -----------------------------------------------------------------------------------------
class TestDataFlow:
    def test_temp_to_staging_to_reader(self, radius):
        x = radius("06_status_to_int.sql").node(GET_REPORT)
        p = next(p for p in x.paths if p.kind == "data")
        assert p.nodes == (ORDERS_STATUS, PROCESS, "column:dbo.ordersummary.currentstatus", GET_REPORT)
        assert x.hop == p.hop == 2          # the persisted column adds no hop

    def test_data_decay(self, radius, batch1_graph):
        x = radius("06_status_to_int.sql").node(GET_REPORT)
        hub = batch1_graph.node(GET_REPORT)["hits_hub"]
        assert x.impact == pytest.approx(DECAY * DATA_FACTOR * (0.5 + 0.5 * hub))

    def test_hard_event_has_no_value_data_path(self, radius):
        assert GET_REPORT not in radius("03_rename_status.sql")

    def test_data_paths_add_only_stale_readers(self, radius):
        base, wide = radius("03_rename_status.sql"), radius("03_rename_status.sql", data_paths=True)
        assert set(wide.nodes) - set(base.nodes) == {GET_REPORT}
        x = wide.node(GET_REPORT)
        assert x.causes == {"stale_data"} and x.severity == "soft" and "data_path" in x.flags


# --- G: positional contracts ------------------------------------------------------------------------------
class TestPositionalContracts:
    def test_drop_column_breaks_positional_insert(self, radius):
        x = radius("04_schemabound_lock.sql", 1).node(ARCHIVE)
        assert x.hop == 1 and x.severity == "hard"
        assert x.evidence["positional_count_mismatch"] == {_line_of(CHAINS, "INSERT INTO dbo.OrderArchive")}

    def test_wildcard_result_set_shape_change(self, radius):
        br = radius("01_drop_loyaltytier.sql")
        assert "result_set_shape_change" in br.node(LIST_DIR).flags
        x = br.node(ARCHIVE)
        assert x.hop == 3 and "insert_exec_count_mismatch" in x.flags
        assert any(list(p.nodes[-3:]) == [LIST_DIR, "ocol:dbo.usp_listcustomerdirectory.rs1.loyaltytier", ARCHIVE]
                   for p in x.paths)

    def test_type_change_through_insert_exec_is_soft(self, radius):
        x = radius("02_customercode_to_int.sql").node(ARCHIVE)
        assert x.severity == "soft" and "implicit_conversion" in x.flags and x.path_kind == "call"

    def test_add_column_breaks_positional_insert(self, inline_radius):
        br = inline_radius("ALTER TABLE dbo.Orders ADD Region VARCHAR(10) NULL;")
        assert br.event.type == "ADD_COLUMN" and br.event.target == "table:dbo.orders"
        x = br.node(ARCHIVE)
        assert x.severity == "hard" and "positional_count_mismatch" in x.flags
        br = inline_radius("ALTER TABLE dbo.OrderArchive ADD Region VARCHAR(10) NULL;")
        assert br.node(ARCHIVE).severity == "hard"

    def test_add_column_wildcard_result_set(self, inline_radius):
        sql = ("ALTER TABLE dbo.Customers ADD Region VARCHAR(10) NULL;")
        br = inline_radius(sql)
        assert "view:dbo.vw_customerdirectory" in br and br.node("view:dbo.vw_customerdirectory").severity == "soft"


# --- H: decay scoring and blockers ------------------------------------------------------------------------
def _chain_graph(n: int, hubs: list[float]) -> SpireGraph:
    sg = SpireGraph()
    sg.add_node("table:dbo.t", "table", name="dbo.t")
    sg.add_node("column:dbo.t.c", "column", name="dbo.t.c", table="table:dbo.t", data_type="int")
    sg.add_edge("table:dbo.t", "column:dbo.t.c", "has_column")
    for i in range(1, n + 1):
        sg.add_node(f"proc:dbo.p{i}", "proc", name=f"dbo.p{i}", hits_hub=hubs[i - 1])
    sg.add_edge("column:dbo.t.c", "proc:dbo.p1", "reads", weight=0.6)
    for i in range(1, n):
        sg.add_edge(f"proc:dbo.p{i}", f"proc:dbo.p{i + 1}", "exec_by", in_try_catch=False)
    return sg


def _event(target: str, type_: str = "DROP_COLUMN") -> MutationEvent:
    return MutationEvent("e", type_, target, "ALTER …", "x.sql", 1, 1)


class TestDecayScoring:
    def test_impact_formula_on_a_chain(self):
        hubs = [0.0, 1.0, 0.5, 0.2, 0.9, 0.3]
        sg = _chain_graph(6, hubs)
        br = blast_radius(sg, SimpleNamespace(programs={}), _event("column:dbo.t.c"))
        assert {f"proc:dbo.p{i}" for i in range(1, 5)} == set(br.nodes)        # max_hops = 4
        for i in range(1, 5):
            x = br.node(f"proc:dbo.p{i}")
            assert x.hop == i and x.severity == "hard"
            assert x.impact == pytest.approx(0.6 * DECAY ** (i - 1) * (0.5 + 0.5 * hubs[i - 1]))

    def test_monotone_decay_and_max_hops(self):
        sg = _chain_graph(6, [0.5] * 6)
        br = blast_radius(sg, SimpleNamespace(programs={}), _event("column:dbo.t.c"), max_hops=6, decay=0.5)
        impacts = [br.node(f"proc:dbo.p{i}").impact for i in range(1, 7)]
        assert impacts == sorted(impacts, reverse=True) and len(set(impacts)) == 6
        assert set(blast_radius(sg, SimpleNamespace(programs={}), _event("column:dbo.t.c"), max_hops=2).nodes) == {
            "proc:dbo.p1", "proc:dbo.p2"}

    def test_soft_event_stops_at_soft_nodes(self):
        sg = _chain_graph(3, [0.0] * 3)
        ev = _event("column:dbo.t.c", "TYPE_CHANGE")
        ev.after = {"data_type": "bigint"}
        br = blast_radius(sg, SimpleNamespace(programs={}), ev)
        assert set(br.nodes) == {"proc:dbo.p1"} and br.node("proc:dbo.p1").severity == "soft"


class TestBlockers:
    def _blockers(self, batch1_model, batch1_graph, sql):
        ev = extract_events(batch1_model, [SqlSourceFile.from_text("b.sql", sql)]).events[0]
        bl, info = find_blockers(batch1_graph, ev)
        return {(b.node_id, b.reason) for b in bl}, {i.node_id for i in info}

    def test_drop_column_blocked_by_everything_on_it(self, batch1_model, batch1_graph):
        bl, _ = self._blockers(batch1_model, batch1_graph, "ALTER TABLE dbo.Orders DROP COLUMN CustomerId")
        assert bl == {("view:dbo.vw_orderfinancials", "SCHEMABINDING"),
                      ("constraint:dbo.fk_orders_customers", "FOREIGN_KEY"),
                      ("constraint:dbo.orders.ix_orders_customerid_orderdate", "INDEX"),
                      ("constraint:dbo.ck_orders_discountcap", "CHECK_CONSTRAINT"),
                      ("column:dbo.orders.netamount", "COMPUTED_COLUMN")}

    def test_parent_side_of_fk_blocks(self, batch1_model, batch1_graph):
        bl, _ = self._blockers(batch1_model, batch1_graph, "ALTER TABLE dbo.Customers ALTER COLUMN CustomerId BIGINT NOT NULL")
        assert ("constraint:dbo.fk_orders_customers", "FOREIGN_KEY") in bl
        assert ("constraint:dbo.pk_customers", "PRIMARY_KEY") in bl
        assert ("func:dbo.fn_getcustomertierdiscount", "SCHEMABINDING") in bl

    def test_index_include_blocks_alter_column(self, batch1_model, batch1_graph):
        bl, _ = self._blockers(batch1_model, batch1_graph, "ALTER TABLE dbo.Orders ALTER COLUMN Status VARCHAR(40) NOT NULL")
        assert ("constraint:dbo.orders.ix_orders_customerid_orderdate", "INDEX") in bl

    def test_rename_only_blocked_by_schemabinding(self, batch1_model, batch1_graph):
        bl, info = self._blockers(batch1_model, batch1_graph,
                                  "EXEC sp_rename 'dbo.Orders.SubTotal', 'SubTotalAmount', 'COLUMN'")
        assert bl == {("view:dbo.vw_orderfinancials", "SCHEMABINDING")}
        assert info == {"constraint:dbo.df_orders_subtotal", "column:dbo.orders.netamount"}

    def test_drop_table_blocked_by_fk_children_and_schemabinding(self, batch1_model, batch1_graph):
        bl, _ = self._blockers(batch1_model, batch1_graph, "DROP TABLE dbo.Customers")
        assert bl == {("constraint:dbo.fk_orders_customers", "FOREIGN_KEY"),
                      ("func:dbo.fn_getcustomertierdiscount", "SCHEMABINDING")}

    def test_drop_referenced_primary_key(self, batch1_model, batch1_graph):
        bl, _ = self._blockers(batch1_model, batch1_graph, "ALTER TABLE dbo.Customers DROP CONSTRAINT PK_Customers")
        assert bl == {("constraint:dbo.fk_orders_customers", "FOREIGN_KEY")}

    def test_synonyms_never_block(self, radius):
        for f in EXPECTED:
            data = json.loads(f.read_text(encoding="utf-8"))
            for i in range(len(data["events"])):
                assert not any(b.node_id.startswith("synonym:") for b in radius(data["file"], i).blockers)

    def test_unresolved_target_has_no_radius(self, inline_radius):
        br = inline_radius("ALTER TABLE dbo.Nope DROP COLUMN X")
        assert not br.event.resolved and not br.nodes and not br.blockers and br.warnings


# --- CLI --------------------------------------------------------------------------------------------------
class TestCli:
    def test_text_report(self, capsys, fixtures_dir):
        from spire.__main__ import main

        rc = main(["analyze", str(fixtures_dir / "batch1"), "--migration",
                   str(fixtures_dir / "batch2" / "06_status_to_int.sql")])
        out = capsys.readouterr().out
        assert rc == 1   # blockers
        assert "BLOCKERS" in out and "dbo.df_orders_status" in out and "Hop 2:" in out
        assert "dbo.usp_runnightlybatch" in out and "caught_by_try" in out

    def test_json_report(self, capsys, fixtures_dir):
        from spire.__main__ import main

        rc = main(["analyze", str(fixtures_dir / "batch1"), "-m", str(fixtures_dir / "batch2" / "00_full_migration.sql"),
                   "--json"])
        data = json.loads(capsys.readouterr().out)
        assert rc == 1 and len(data["events"]) == 9
        assert [e["event"]["type"] for e in data["events"]][:3] == ["DROP_COLUMN", "TYPE_CHANGE", "RENAME_COLUMN"]

    def test_missing_file(self, capsys):
        from spire.__main__ import main

        assert main(["analyze", "nope_dir", "-m", "nope.sql"]) == 2
