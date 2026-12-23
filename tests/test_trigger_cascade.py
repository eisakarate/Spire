"""Trigger timing, trigger graph and (from M18) trigger cascades — PLAN.md §3.5, §4.2, §5.3, §8.3-I, §8.5.

Fixtures: ``tests/fixtures/triggers/batch1`` (a schema of its own). Groups:

- **A TestTriggerTiming**: timing / events / parent table, ``FOR`` → AFTER, lenient ``BEFORE``, update guard.
- **B TestTriggerGraph**: ``fires`` attributes, the forward ``trigger_exec`` edge, HITS ignores it.
"""

from __future__ import annotations

from pathlib import Path

import networkx as nx
import pytest

from spire.graph.builder import build_graph
from spire.graph.model import SpireGraph
from spire.graph.ranking import dependency_edges, rank_graph
from spire.sql.batch1_loader import load_batch1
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
