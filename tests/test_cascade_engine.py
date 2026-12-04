"""Cascade engine tests (PLAN.md §8.3-B).

M4: ``TestGraphBuild`` (A) and ``TestRanking`` (B) — graph model, builder, HITS / Co-HITS, projection,
snapshots. Groups C–H (scenario cascades, blockers) arrive with M5.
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
PROTOTYPE = Path(__file__).resolve().parents[1] / "src" / "prototype" / "co_hits.py"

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
        assert g.edge("table:dbo.orders", "trigger:dbo.trg_orders_statusaudit", "fires")["events"] == {"UPDATE"}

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
