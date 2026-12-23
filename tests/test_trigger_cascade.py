"""Trigger timing, trigger graph and (from M18) trigger cascades — PLAN.md §3.5, §4.2, §5.3, §8.3-I, §8.5.

Fixtures: ``tests/fixtures/triggers/batch1`` (a schema of its own). Groups:

- **A TestTriggerTiming**: timing / events / parent table, ``FOR`` → AFTER, lenient ``BEFORE``, update guard.
- **B TestTriggerGraph**: ``fires`` attributes, the forward ``trigger_exec`` edge, HITS ignores it.
- **C TestCrossEventChains**: the hand-authored ``expected/trg_b2_*.json`` (t01–t05), op matching, update guard.
- **D TestTriggerProcChain**: trigger → proc → trigger (t02); callee → caller invariant kept.
- **E TestTimingSemantics**: INSTEAD OF / BEFORE interception (t03), ``rolls_back_writer`` writers, no blockers.
- **F TestTriggerCycles**: the Ping ↔ Pong cycle (t05), termination, no direct recursion.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import networkx as nx
import pytest

from spire.graph.builder import build_graph
from spire.graph.cascade import NESTING_LIMIT, TRIGGER_CAUSES, blast_radius
from spire.graph.model import SpireGraph
from spire.graph.ranking import dependency_edges, rank_graph
from spire.sql.batch1_loader import load_batch1
from spire.sql.batch2_extractor import extract_events
from spire.sql.batching import SqlSourceFile
from spire.sql.catalog import build_catalog
from spire.sql.segments import segment

TRIGGERS = Path(__file__).parent / "fixtures" / "triggers"

# §8.5: (timing, events, parent table) for every fixture trigger
EXPECTED_TRIGGERS = {
    "trg_a_afterupdate": ("AFTER", ["UPDATE"], "tablea"),
    "trg_a_afterdelete": ("AFTER", ["DELETE"], "tablea"),
    "trg_tracking_afterinsert": ("AFTER", ["INSERT"], "trackingtable"),
    "trg_tracking_afterdelete": ("AFTER", ["DELETE"], "trackingtable"),
    "trg_summary_afterupdate": ("AFTER", ["UPDATE"], "summarytable"),       # FOR UPDATE
    "trg_audit_afterinsert": ("AFTER", ["INSERT"], "audittable"),
    "trg_root": ("AFTER", ["UPDATE"], "tableroot"),
    "trg_stage_afterinsert": ("AFTER", ["INSERT"], "tablestage"),
    "trg_leaf_afterupdate": ("AFTER", ["UPDATE"], "tableleaf"),
    "trg_inbox_insteadofinsert": ("INSTEAD_OF", ["INSERT"], "inbox"),
    "trg_inbox_afterinsert": ("AFTER", ["INSERT"], "inbox"),
    "trg_outbox_beforeinsert": ("BEFORE", ["INSERT"], "outbox"),
    "trg_ping_afterupdate": ("AFTER", ["UPDATE"], "ping"),
    "trg_pong_afterupdate": ("AFTER", ["UPDATE"], "pong"),
}


@pytest.fixture(scope="module")
def trg_sources():
    return [SqlSourceFile.read(f) for f in sorted((TRIGGERS / "batch1").glob("*.sql"))]


@pytest.fixture(scope="module")
def trg_model(trg_sources):
    return load_batch1(trg_sources)


@pytest.fixture(scope="module")
def trg_graph(trg_model):
    sg = build_graph(trg_model)
    rank_graph(sg)
    return sg


TABLES = "CREATE TABLE dbo.T (Id INT PRIMARY KEY, A INT, B INT, C INT);\nGO\nCREATE TABLE dbo.L (Id INT, N INT);\nGO\n"


def _inline(body: str, header: str = "AFTER UPDATE"):
    """Batch 1 model of one inline trigger ``dbo.trg`` on ``dbo.T``."""
    sql = TABLES + f"CREATE TRIGGER dbo.trg ON dbo.T {header}\nAS\nBEGIN\n{body}\nEND;\nGO\n"
    return load_batch1([SqlSourceFile.from_text("inline.sql", sql)])


# ============================================================================================================
class TestTriggerTiming:
    def test_every_fixture_trigger(self, trg_model):
        got = {p.name.name: (p.timing, p.events, p.parent_table.canonical.split(".")[1])
               for p in trg_model.catalog.programs.values() if p.kind == "trigger"}
        assert got == EXPECTED_TRIGGERS

    def test_before_warns_once(self, trg_model):
        warns = [w for w in trg_model.catalog.warnings if "non_tsql_trigger_timing" in w]
        assert len(warns) == 1 and "trg_outbox_beforeinsert" in warns[0]
        assert [w for w in trg_model.catalog.warnings if w not in warns] == []

    @pytest.mark.parametrize("header,timing,events", [
        ("FOR INSERT, UPDATE", "AFTER", ["INSERT", "UPDATE"]),
        ("AFTER DELETE, INSERT", "AFTER", ["INSERT", "DELETE"]),          # canonical order
        ("INSTEAD OF UPDATE, DELETE", "INSTEAD_OF", ["UPDATE", "DELETE"]),
        ("WITH EXECUTE AS CALLER AFTER UPDATE", "AFTER", ["UPDATE"]),
        ("FOR INSERT NOT FOR REPLICATION", "AFTER", ["INSERT"]),          # NOT FOR is no timing word
        ("AFTER INSERT WITH APPEND", "AFTER", ["INSERT"]),
    ])
    def test_header_forms(self, header, timing, events):
        sql = TABLES + f"CREATE TRIGGER dbo.trg ON dbo.T {header}\nAS\nBEGIN\n  SET NOCOUNT ON;\nEND;\nGO\n"
        cat = build_catalog([SqlSourceFile.from_text("h.sql", sql)])
        p = cat.program("dbo.trg")
        assert (p.timing, p.events, p.parent_table.canonical) == (timing, events, "dbo.t")
        assert cat.warnings == []

    def test_catalog_dict(self, trg_model):
        d = trg_model.catalog.to_dict()["programs"]["trigger:dbo.trg_inbox_insteadofinsert"]
        assert (d["timing"], d["events"], d["parent_table"]) == ("INSTEAD_OF", ["INSERT"], "dbo.inbox")
        assert "trigger_events" not in d

    def test_fixture_update_guard(self, trg_model):
        cols = {pid.split(".", 1)[1]: pl.update_columns for pid, pl in trg_model.programs.items()
                if pid.startswith("trigger:")}
        assert cols["trg_a_afterupdate"] == ["status"]
        assert all(v is None for k, v in cols.items() if k != "trg_a_afterupdate")

    @pytest.mark.parametrize("body,want", [
        # guarded block
        ("IF UPDATE(A)\nBEGIN\n  INSERT INTO dbo.L (Id) SELECT i.Id FROM inserted i;\nEND", ["a"]),
        # OR of several columns, with parentheses
        ("IF (UPDATE(A) OR UPDATE(B))\n  INSERT INTO dbo.L (Id) SELECT i.Id FROM inserted i;", ["a", "b"]),
        # two guarded statements: union
        ("IF UPDATE(A) INSERT INTO dbo.L (Id) SELECT i.Id FROM inserted i;\n"
         "IF UPDATE(C) UPDATE dbo.L SET N = 1;", ["a", "c"]),
        # a nested non-guard IF inherits the enclosing guard
        ("IF UPDATE(B)\nBEGIN\n  IF EXISTS (SELECT 1 FROM inserted)\n    UPDATE dbo.L SET N = 2;\nEND", ["b"]),
        # write outside the guard → acts on any UPDATE
        ("IF UPDATE(A) INSERT INTO dbo.L (Id) SELECT i.Id FROM inserted i;\nUPDATE dbo.L SET N = 0;", None),
        # the ELSE branch is not guarded
        ("IF UPDATE(A)\n  UPDATE dbo.L SET N = 1;\nELSE\n  UPDATE dbo.L SET N = 2;", None),
        ("IF UPDATE(A)\nBEGIN\n  UPDATE dbo.L SET N = 1;\nEND\nELSE\nBEGIN\n  UPDATE dbo.L SET N = 2;\nEND", None),
        # AND / NOT / COLUMNS_UPDATED() are no guard
        ("IF UPDATE(A) AND EXISTS (SELECT 1 FROM inserted)\n  UPDATE dbo.L SET N = 1;", None),
        ("IF NOT UPDATE(A) RETURN;\nUPDATE dbo.L SET N = 1;", None),
        ("IF COLUMNS_UPDATED() > 0\n  UPDATE dbo.L SET N = 1;", None),
        # a guarded EXEC counts as an effect; reads alone are not effects
        ("DECLARE @n INT;\nSELECT @n = COUNT(*) FROM inserted;\nIF UPDATE(C) EXEC dbo.usp_x;", ["c"]),
        # no effects at all
        ("SET NOCOUNT ON;", None),
    ])
    def test_inline_update_guard(self, body, want):
        m = _inline(body)
        assert m.programs["trigger:dbo.trg"].update_columns == want

    def test_guard_only_for_update_triggers(self):
        m = _inline("IF UPDATE(A) UPDATE dbo.L SET N = 1;", header="AFTER INSERT")
        assert m.programs["trigger:dbo.trg"].update_columns is None

    def test_segment_guards(self):
        text = ("IF UPDATE(A)\nBEGIN\n  UPDATE dbo.L SET N = 1;\n  SELECT 1;\nEND\n"
                "UPDATE dbo.L SET N = 2;\nIF UPDATE(B) DELETE FROM dbo.L;\nELSE DELETE FROM dbo.L WHERE Id = 1;")
        segs = [(s.kind, s.update_guard) for s in segment(text).segments]
        assert segs == [
            ("CONDITION", None), ("UPDATE", frozenset({"a"})), ("SELECT", frozenset({"a"})),
            ("UPDATE", None), ("CONDITION", None), ("DELETE", frozenset({"b"})), ("DELETE", None)]


# ============================================================================================================
class TestTriggerGraph:
    def test_trigger_node_attrs(self, trg_graph):
        n = trg_graph.node("trigger:dbo.trg_a_afterupdate")
        assert (n["timing"], n["events"], n["parent_table"], n["update_columns"]) == (
            "AFTER", ["UPDATE"], "table:dbo.tablea", ["status"])
        assert "trigger_events" not in n

    def test_fires_edges(self, trg_graph):
        got = {(u, v): (d["timing"], d["events"], d["update_columns"])
               for u, v, d in trg_graph.edges_of("fires")}
        want = {(f"table:dbo.{t}", f"trigger:dbo.{name}"): (timing, events,
                                                            ["status"] if name == "trg_a_afterupdate" else None)
                for name, (timing, events, t) in EXPECTED_TRIGGERS.items()}
        assert got == want

    def test_trigger_exec_only_from_triggers(self, trg_graph):
        te = [(u, v, d) for u, v, d in trg_graph.edges_of("trigger_exec")]
        assert [(u, v) for u, v, _ in te] == [("trigger:dbo.trg_root", "proc:dbo.usp_syncstage")]
        u, v, d = te[0]
        assert d["lines"] and d["in_try_catch"] is False
        assert d["sites"][0]["arg_bindings"]["@code"]["kind"] == "variable"
        # the call edge is kept, callee → caller, for both callers
        assert trg_graph.edge("proc:dbo.usp_syncstage", "trigger:dbo.trg_root", "exec_by") is not None
        assert trg_graph.edge("proc:dbo.usp_syncstage", "proc:dbo.usp_manualsync", "exec_by") is not None
        assert trg_graph.edge("proc:dbo.usp_manualsync", "proc:dbo.usp_syncstage", "trigger_exec") is None

    def test_no_build_warnings_or_unresolved(self, trg_graph):
        assert all(not d.get("unresolved_refs") for _, d in trg_graph.g.nodes(data=True))

    def test_hits_ignores_trigger_exec(self, trg_graph):
        g2 = nx.MultiDiGraph(trg_graph.g)
        g2.remove_edges_from([(u, v, k) for u, v, k in g2.edges(keys=True) if k == "trigger_exec"])
        without = SpireGraph(g2)
        assert dependency_edges(trg_graph) == dependency_edges(without)
        assert rank_graph(SpireGraph(nx.MultiDiGraph(trg_graph.g))) == rank_graph(without)


# --- C–F: trigger cascades (M18) ----------------------------------------------------------------------------
EXPECTED_TRG = sorted((Path(__file__).parent / "fixtures" / "expected").glob("trg_b2_*.json"))
TRG = "trigger:dbo."


@pytest.fixture(scope="module")
def trg_radius(trg_model, trg_graph):
    """``trg_radius(file, index=0, data_paths=False)`` over the trigger fixture; ``file`` may be inline SQL."""
    @lru_cache(maxsize=None)
    def run(file: str, index: int = 0, data_paths: bool = False, max_hops: int = 4):
        src = (SqlSourceFile.from_text("inline.sql", file) if "\n" in file or ";" in file
               else TRIGGERS / "batch2" / file)
        ev = extract_events(trg_model, [src]).events[index]
        return blast_radius(trg_graph, trg_model, ev, data_paths=data_paths, max_hops=max_hops)
    return run


def _trg_scenarios():
    for f in EXPECTED_TRG:
        data = json.loads(f.read_text(encoding="utf-8"))
        for i, ev in enumerate(data["events"]):
            yield pytest.param(data["file"], i, ev, id=f"{f.stem}[{i}]")


def _has_subsequence(nodes, seq) -> bool:
    it = iter(nodes)
    return all(any(n == s for n in it) for s in seq)


def _check(br, want):
    got = {str(h): sorted(ids) for h, ids in br.hop_sets().items()}
    assert got == {h: sorted(ids) for h, ids in want["hops"].items()}
    for n, sev in want.get("severity", {}).items():
        assert br.node(n).severity == sev, n
    for n, flags in want.get("flags_required", {}).items():
        assert set(flags) <= br.node(n).flags, (n, br.node(n).flags)
    for n, flags in want.get("flags_forbidden", {}).items():
        assert not set(flags) & br.node(n).flags, (n, br.node(n).flags)
    if "needs_review" in want:
        assert sorted(n for n, x in br.nodes.items() if x.needs_review) == sorted(want["needs_review"])
    assert {n: br.node(n).path_kind for n in want.get("path_kind", {})} == want.get("path_kind", {})
    for n, timing in want.get("timing", {}).items():
        assert br.node(n).trigger["timing"] == timing, n
    for n, writers in want.get("rolls_back", {}).items():
        assert br.node(n).trigger["rolls_back"] == writers, n
    for rp in want.get("required_paths", []):
        assert any(list(p.nodes) == rp["nodes"] and p.kind == rp["kind"] for p in br.node(rp["nodes"][-1]).paths), rp
    for n in want.get("forbidden", []):
        assert n not in br, n
    paths = [p.nodes for x in br.nodes.values() for p in x.paths]
    for fp in want.get("forbidden_paths", []):
        assert not any(_has_subsequence(p, fp) for p in paths), fp
    for x in br.nodes.values():
        assert all(p.nodes[0] == br.event.target and p.nodes[-1] == x.node_id for p in x.paths)


class TestCrossEventChains:
    def test_five_trigger_events(self):
        assert sum(len(json.loads(f.read_text(encoding="utf-8"))["events"]) for f in EXPECTED_TRG) == 5

    @pytest.mark.parametrize("file,index,want", list(_trg_scenarios()))
    def test_scenario(self, trg_radius, file, index, want):
        br = trg_radius(file, index)
        ev = br.event
        assert (ev.type, ev.target, sorted(ev.flags), ev.resolved) == (want["type"], want["target"],
                                                                       sorted(want["flags"]), True)
        assert {b.node_id: b.reason for b in br.blockers} == want["blockers"]
        _check(br, want)
        assert br.cycles == want["cycles"] and br.cycle_detected == bool(want["cycles"])

    @pytest.mark.parametrize("file,index,want", [p for p in _trg_scenarios() if "with_data_paths" in p.values[2]])
    def test_data_paths_variant(self, trg_radius, file, index, want):
        _check(trg_radius(file, index, data_paths=True), want["with_data_paths"])

    def test_op_matching_insert_does_not_fire_delete_trigger(self, trg_radius):
        br = trg_radius("01_status_to_int.sql")
        assert TRG + "trg_tracking_afterinsert" in br and TRG + "trg_tracking_afterdelete" not in br

    def test_update_guard_blocks_non_intersecting_update(self, trg_radius):
        br = trg_radius("04_ledger_rename.sql", data_paths=True)
        x = br.node(TRG + "trg_a_afterupdate")
        assert all("proc:dbo.usp_postamount" not in p.nodes for p in x.paths)
        assert any("proc:dbo.usp_poststatus" in p.nodes and "table:dbo.tablea" in p.nodes for p in x.paths)

    def test_hard_non_trigger_writer_starts_no_chain_by_default(self, trg_radius):
        assert not any(n.startswith(TRG) for n in trg_radius("04_ledger_rename.sql").nodes)

    def test_firing_op_for_merge_and_truncate(self):
        from spire.graph.cascade import _Cascade
        assert _Cascade._events({"merge_update"}) == {"INSERT", "UPDATE", "DELETE"}
        assert _Cascade._events({"truncate"}) == frozenset()
        assert _Cascade._events({"insert_exec", "update"}) == {"INSERT", "UPDATE"}

    def test_to_dict_carries_trigger_block_and_cycles(self, trg_radius, trg_graph):
        d = trg_radius("02_root_rename.sql").to_dict(trg_graph)
        assert d["cycle_detected"] is False and d["cycles"] == []
        root = next(n for n in d["hops"]["1"] if n["node_id"] == TRG + "trg_root")
        assert root["trigger"] == {"timing": "AFTER", "events": ["UPDATE"], "parent_table": "table:dbo.tableroot",
                                   "update_columns": None, "rolls_back": []}
        proc = next(n for n in d["hops"]["2"] if n["node_id"] == "proc:dbo.usp_syncstage")
        assert "trigger" not in proc
        json.dumps(d)


class TestTriggerProcChain:
    def test_chain_reaches_through_the_proc(self, trg_radius):
        br = trg_radius("02_root_rename.sql")
        assert [br.node(TRG + n).hop for n in ("trg_root", "trg_stage_afterinsert", "trg_leaf_afterupdate")] == [1, 3, 4]
        assert br.node("proc:dbo.usp_syncstage").causes == {"invoked_by_trigger"}

    def test_callee_never_reaches_its_other_callers(self, trg_radius):
        br = trg_radius("02_root_rename.sql", max_hops=8)
        assert "proc:dbo.usp_manualsync" not in br

    def test_needs_the_trigger_exec_edge(self, trg_model, trg_graph):
        sg = SpireGraph()
        sg.g = trg_graph.g.copy()
        sg.g.remove_edges_from([(u, v, k) for u, v, k in sg.g.edges(keys=True) if k == "trigger_exec"])
        ev = extract_events(trg_model, [TRIGGERS / "batch2" / "02_root_rename.sql"]).events[0]
        br = blast_radius(sg, trg_model, ev)
        assert set(br.nodes) == {TRG + "trg_root"}

    def test_max_hops_cuts_the_chain(self, trg_radius):
        br = trg_radius("02_root_rename.sql", max_hops=2)
        assert set(br.nodes) == {TRG + "trg_root", "proc:dbo.usp_syncstage"}


class TestTimingSemantics:
    def test_instead_of_intercepts_after_trigger(self, trg_radius):
        br = trg_radius("03_inbox_drop_payload.sql")
        x = br.node(TRG + "trg_inbox_afterinsert")
        assert x.causes == {"intercepted"} and "intercepted_by_instead_of" in x.flags
        assert "dml_intercepted" in br.node(TRG + "trg_inbox_insteadofinsert").flags

    def test_rolls_back_writer_lists_matching_writers(self, trg_radius):
        br = trg_radius("ALTER TABLE dbo.TableA DROP COLUMN Status;\nGO\n")
        upd, dele = br.node(TRG + "trg_a_afterupdate"), br.node(TRG + "trg_a_afterdelete")
        assert upd.severity == dele.severity == "hard"
        assert "rolls_back_writer" in upd.flags and "rolls_back_writer" in dele.flags
        # usp_PostStatus updates Status (guard {status}); usp_PostAmount only Amount; nobody deletes from TableA
        assert upd.trigger["rolls_back"] == ["proc:dbo.usp_poststatus"]
        assert dele.trigger["rolls_back"] == []
        assert "proc:dbo.usp_postamount" not in br   # rollback is a flag only: no new hops

    def test_soft_trigger_has_no_timing_flag(self, trg_radius):
        x = trg_radius("01_status_to_int.sql").node(TRG + "trg_a_afterupdate")
        assert not x.flags & {"rolls_back_writer", "dml_intercepted"}

    def test_triggers_are_never_blockers(self, trg_radius):
        for f in EXPECTED_TRG:
            data = json.loads(f.read_text(encoding="utf-8"))
            for i in range(len(data["events"])):
                assert not any(b.node_id.startswith("trigger:") for b in trg_radius(data["file"], i).blockers)

    def test_trigger_causes_are_data_paths(self, trg_radius):
        for f in EXPECTED_TRG:
            data = json.loads(f.read_text(encoding="utf-8"))
            for i in range(len(data["events"])):
                for x in trg_radius(data["file"], i, data_paths=True).nodes.values():
                    if x.causes and x.causes <= TRIGGER_CAUSES:
                        assert x.path_kind == "data" and x.severity == "soft" and "data_path" in x.flags


class TestTriggerCycles:
    def test_cycle_detected_and_reported(self, trg_radius):
        br = trg_radius("05_ping_to_bigint.sql")
        assert br.cycle_detected
        assert br.cycles == [[TRG + "trg_ping_afterupdate", TRG + "trg_pong_afterupdate", TRG + "trg_ping_afterupdate"]]
        assert any(str(NESTING_LIMIT) in w and "trigger cycle" in w for w in br.warnings)
        for n in ("trg_ping_afterupdate", "trg_pong_afterupdate"):
            assert "recursive_trigger_chain" in br.node(TRG + n).flags

    def test_terminates_with_a_large_hop_budget(self, trg_radius):
        br = trg_radius("05_ping_to_bigint.sql", max_hops=64)
        assert set(br.nodes) == {TRG + "trg_ping_afterupdate", TRG + "trg_pong_afterupdate"}
        assert len(br.cycles) == 1

    def test_no_cycle_elsewhere(self, trg_radius):
        for f in ("01_status_to_int.sql", "02_root_rename.sql", "03_inbox_drop_payload.sql", "04_ledger_rename.sql"):
            assert not trg_radius(f, data_paths=True).cycle_detected

    def test_self_writing_trigger_does_not_refire(self):
        sql = (TABLES + "CREATE TRIGGER dbo.trg ON dbo.T AFTER UPDATE\nAS\nBEGIN\n"
               "UPDATE t SET t.B = i.A FROM dbo.T AS t JOIN inserted AS i ON i.Id = t.Id;\nEND;\nGO\n")
        model = load_batch1([SqlSourceFile.from_text("inline.sql", sql)])
        sg = build_graph(model)
        ev = extract_events(model, [SqlSourceFile.from_text("m.sql", "ALTER TABLE dbo.T DROP COLUMN A;\nGO\n")]).events[0]
        br = blast_radius(sg, model, ev, max_hops=8)
        x = br.node("trigger:dbo.trg")
        assert x.severity == "hard" and x.hop == 1 and len(x.paths) == 1
        assert not br.cycle_detected and "recursive_trigger_chain" not in x.flags
        assert x.trigger["rolls_back"] == []     # its own write never fires itself
