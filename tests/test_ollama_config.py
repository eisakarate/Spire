"""Ollama configuration, payloads and preflight (PLAN.md §9.9).

- A settings & payloads (M0)
- B slicer, budget calibration and context-overflow retry (M7)
- C AuditVerdict validation, stream extraction, failure handling and the audit queue (M7)
- D preflight & setup_env (M0)
- E degraded mode through the API over fake services (M8)
- F live smoke tests.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
import respx
from pydantic import ValidationError
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

import scripts.setup_env as setup_env
from spire import config as cfg
from spire.config import AppSettings, load_settings, normalize_model_name
from spire.llm import payloads
from spire.llm.ollama_client import OllamaClient
from spire.llm.preflight import QdrantProbe, run_preflight, warmup
from spire.llm.schema import AuditVerdict, audit_format

BASE = "http://localhost:11434"
REPO = Path(__file__).resolve().parents[1]


def settings(env: dict[str, str] | None = None, **overrides) -> AppSettings:
    """Defaults only (no repo YAML, no .env) unless a test opts in."""
    return load_settings(env=env or {}, dotenv_path=None, yaml_path=None, **overrides)


# ======================================================================================= A. settings & payloads
class TestSettingsDefaults:
    def test_code_defaults(self):
        s = settings().ollama
        assert s.url == BASE
        assert (s.chat.num_ctx, s.chat.num_predict, s.chat.think, s.chat.keep_alive) == (8192, 1024, False, "10m")
        assert (s.chat.temperature, s.chat.top_p, s.chat.seed, s.chat.num_thread) == (0.1, 0.9, 42, None)
        assert (s.timeouts.connect_s, s.timeouts.embed_read_s, s.timeouts.generate_read_s) == (5, 30, 180)
        assert (s.models.embed, s.models.embed_dim, s.models.audit) == ("nomic-embed-text", 768, "qwen3:8b")
        assert s.queue.concurrency == 1 and s.auto_pull is False

    def test_repo_yaml_matches_spec(self):
        s = load_settings(env={}, dotenv_path=None)  # repo config/ollama.yaml
        o = s.ollama
        assert o.chat.num_ctx == 8192 and o.chat.think is False and o.chat.num_thread is None
        assert o.budget.chars_per_token == 3.0  # measured baseline 2026-12-03
        assert o.models.allowed_audit_models == ["qwen3:8b", "qwen3:14b", "qwen3:30b-a3b"]
        sources = {path: src for path, _, src in s.describe()}
        assert sources["ollama.chat.num_ctx"] == "yaml"
        assert sources["qdrant.collection"] == "yaml"


class TestPrecedence:
    def test_env_over_dotenv_over_yaml(self, tmp_path: Path):
        y = tmp_path / "o.yaml"
        y.write_text("ollama:\n  chat:\n    num_predict: 512\n    top_p: 0.8\n    seed: 7\n")
        d = tmp_path / ".env"
        d.write_text("OLLAMA_NUM_PREDICT=768\nOLLAMA_TOP_P=0.85\n")
        s = load_settings(env={"OLLAMA_NUM_PREDICT": "900"}, dotenv_path=d, yaml_path=y)
        c = s.ollama.chat
        assert (c.num_predict, c.top_p, c.seed) == (900, 0.85, 7)
        src = {p: v for p, _, v in s.describe()}
        assert src["ollama.chat.num_predict"] == "env"
        assert src["ollama.chat.top_p"] == ".env"
        assert src["ollama.chat.seed"] == "yaml"
        assert src["ollama.chat.temperature"] == "default"

    def test_override_beats_env(self):
        s = settings({"OLLAMA_NUM_PREDICT": "900"}, ollama__chat__num_predict=600)
        assert s.ollama.chat.num_predict == 600

    @pytest.mark.parametrize(
        ("var", "raw", "getter", "expected"),
        [
            ("OLLAMA_BASE_URL", "http://127.0.0.1:11500", lambda o: o.url, "http://127.0.0.1:11500"),
            ("OLLAMA_NUM_THREAD", "4", lambda o: o.chat.num_thread, 4),
            ("OLLAMA_NUM_CTX", "16384", lambda o: o.chat.num_ctx, 16384),
            ("OLLAMA_AUDIT_MODEL", "qwen3:14b", lambda o: o.models.audit, "qwen3:14b"),
            ("OLLAMA_AUDIT_FALLBACK_MODELS", "qwen3:14b, qwen3:30b-a3b", lambda o: o.models.audit_fallbacks,
             ["qwen3:14b", "qwen3:30b-a3b"]),
            ("OLLAMA_THINK", "false", lambda o: o.chat.think, False),
            ("OLLAMA_KEEP_ALIVE", "30m", lambda o: o.chat.keep_alive, "30m"),
            ("OLLAMA_GENERATE_TIMEOUT", "240", lambda o: o.timeouts.generate_read_s, 240),
            ("OLLAMA_AUDIT_CONCURRENCY", "2", lambda o: o.queue.concurrency, 2),
        ],
    )
    def test_flat_aliases(self, var, raw, getter, expected):
        assert getter(settings({var: raw}).ollama) == expected

    def test_qdrant_alias(self):
        assert str(settings({"QDRANT_URL": "http://127.0.0.1:7000"}).qdrant.url).startswith("http://127.0.0.1:7000")

    def test_nested_env(self):
        s = settings({"OLLAMA__QUEUE__CONCURRENCY": "2", "OLLAMA__QUEUE__BACKOFF_S": "[0.5, 1]"}).ollama
        assert s.queue.concurrency == 2 and s.queue.backoff_s == [0.5, 1.0]

    def test_flat_alias_beats_nested_for_same_field(self):
        s = settings({"OLLAMA__CHAT__NUM_PREDICT": "700", "OLLAMA_NUM_PREDICT": "800"})
        assert s.ollama.chat.num_predict == 800


class TestValidation:
    @pytest.mark.parametrize(
        ("env", "fragment"),
        [
            ({"OLLAMA_NUM_CTX": "1024"}, "num_ctx"),
            ({"OLLAMA_TEMPERATURE": "1.5"}, "temperature"),
            ({"OLLAMA_KEEP_ALIVE": "ten minutes"}, "keep_alive"),
            ({"OLLAMA_NUM_PREDICT": "4000"}, "num_predict"),
            ({"OLLAMA_AUDIT_MODEL": "llama3:8b"}, "allowed_audit_models"),
            ({"OLLAMA_AUDIT_FALLBACK_MODELS": "mistral"}, "allowed_audit_models"),
            ({"OLLAMA_THINK": "true"}, "allow_thinking"),
            ({"OLLAMA_NUM_THREAD": str((os.cpu_count() or 8) + 1)}, "logical CPUs"),
            ({"OLLAMA_CANDIDATE_TOKENS": "7000"}, "exceeds num_ctx"),
            ({"OLLAMA_GENERATE_TIMEOUT": "600", "OLLAMA_GENERATE_TOTAL_TIMEOUT": "300"}, "generate_total_s"),
        ],
    )
    def test_rejected(self, env, fragment):
        with pytest.raises(ValidationError, match=fragment):
            settings(env)

    def test_thinking_allowed_only_with_governance_flag(self):
        s = settings({"OLLAMA_THINK": "true", "OLLAMA__GOVERNANCE__ALLOW_THINKING": "true"})
        assert s.ollama.chat.think is True

    def test_any_model_with_governance_flag(self):
        s = settings({"OLLAMA_AUDIT_MODEL": "llama3:8b", "OLLAMA__GOVERNANCE__ALLOW_ANY_MODEL": "true"})
        assert s.ollama.models.audit == "llama3:8b"

    @pytest.mark.parametrize("raw", ["0", "", " "])
    def test_num_thread_zero_or_empty_means_auto(self, raw):
        s = settings({"OLLAMA_NUM_THREAD": raw}).ollama
        assert s.chat.num_thread is None
        assert "num_thread" not in payloads.chat_options(s)

    def test_num_thread_advisory_above_physical_cores(self, monkeypatch):
        monkeypatch.setattr(cfg, "physical_cores", lambda: 4)
        s = settings({"OLLAMA_NUM_THREAD": str(min(6, os.cpu_count() or 6))}).ollama
        if s.chat.num_thread and s.chat.num_thread > 4:
            assert any("physical cores" in a for a in s.advisories())

    def test_non_loopback_advisory(self):
        s = settings({"OLLAMA_BASE_URL": "http://10.0.0.5:11434"}).ollama
        assert any("not loopback" in a for a in s.advisories())
        assert not settings().ollama.advisories()


class TestPayloads:
    def test_chat_payload_shape(self):
        s = settings({"OLLAMA_NUM_THREAD": "4"}).ollama
        body = payloads.build_chat_payload(s, "qwen3:8b", [{"role": "user", "content": "x"}])
        assert set(body) == {"model", "stream", "think", "keep_alive", "messages", "options", "format"}
        assert body["think"] is False and body["keep_alive"] == "10m" and body["stream"] is True
        assert set(body["options"]) == {"num_ctx", "num_predict", "temperature", "top_p", "seed", "num_thread"}
        assert "think" not in body["options"] and "keep_alive" not in body["options"]
        assert body["options"] == {"num_ctx": 8192, "num_predict": 1024, "temperature": 0.1, "top_p": 0.9,
                                   "seed": 42, "num_thread": 4}

    def test_format_is_audit_verdict_schema_in_emit_order(self):
        f = payloads.build_chat_payload(settings().ollama, "m", [])["format"]
        assert f == audit_format()
        assert list(f["properties"]) == ["severity", "confidence", "affected_lines", "reason", "suggested_tsql_fix",
                                         "suggested_app_fix"]
        assert f["required"] == list(f["properties"])
        assert f["additionalProperties"] is False
        assert f["properties"]["severity"]["enum"] == ["HARD_BREAK", "SOFT_IMPACT", "FALSE_POSITIVE"]

    def test_warmup_payload_free_text_one_token(self):
        body = payloads.build_chat_payload(settings().ollama, "m", [], stream=False, fmt=None, num_predict=1)
        assert "format" not in body and body["options"]["num_predict"] == 1 and body["stream"] is False

    def test_embed_payload(self):
        s = settings().ollama
        doc = payloads.build_embed_payload(s, ["CREATE VIEW v AS SELECT 1"])
        assert doc == {"model": "nomic-embed-text", "input": ["search_document: CREATE VIEW v AS SELECT 1"],
                       "truncate": True, "keep_alive": "10m", "options": {"num_ctx": 2048}}
        assert payloads.build_embed_payload(s, ["q"], kind="query")["input"] == ["search_query: q"]

    def test_timeouts(self):
        s = settings().ollama
        c, e = payloads.chat_timeout(s), payloads.embed_timeout(s)
        assert (c.connect, c.read) == (5, 180) and (e.connect, e.read) == (5, 30)

    def test_options_hash_tracks_output_affecting_settings(self):
        a = payloads.options_hash(settings().ollama)
        assert a == payloads.options_hash(settings().ollama)
        assert a != payloads.options_hash(settings({"OLLAMA_TEMPERATURE": "0.2"}).ollama)
        assert a == payloads.options_hash(settings({"OLLAMA_CONNECT_TIMEOUT": "9"}).ollama)

    @pytest.mark.parametrize(("raw", "norm"), [("nomic-embed-text", "nomic-embed-text:latest"),
                                               ("qwen3:8b", "qwen3:8b"), ("library/foo", "library/foo:latest")])
    def test_model_name_normalization(self, raw, norm):
        assert normalize_model_name(raw) == norm

    def test_audit_verdict_contract(self):
        v = AuditVerdict.model_validate({"severity": "HARD_BREAK", "confidence": 0.9, "affected_lines": [31],
                                         "reason": "literal 'Closed' no longer converts", "suggested_tsql_fix": None})
        assert v.severity == "HARD_BREAK"
        with pytest.raises(ValidationError):
            AuditVerdict.model_validate({**v.model_dump(), "extra": 1})
        with pytest.raises(ValidationError):
            AuditVerdict.model_validate({**v.model_dump(), "severity": "MAYBE"})


# ======================================================================================= B. slicer
def big_proc(n_lines: int = 1000) -> tuple[str, dict[str, int]]:
    """Deterministic ~1,000-line procedure: header with 6 params, 40 DECLAREs, 2 CREATE TABLE #…, a 2-level CTE
    ending in dbo.Orders.Status (~L120), an UPDATE alias write (~L640), a #TempOrders transitive step (~L910) and
    unrelated filler. Returns (sql, marker lines)."""
    out = ["CREATE PROCEDURE dbo.usp_BigReport",
           "    @Status VARCHAR(20), @FromDate DATE, @ToDate DATE,",
           "    @CustomerId INT, @Limit INT = 100, @Verbose BIT = 0",
           "AS", "BEGIN", "    SET NOCOUNT ON;"]
    out += [f"    DECLARE @v{i:02d} INT = {i};" for i in range(40)]
    out += ["    CREATE TABLE #TempOrders (OrderId INT, Status VARCHAR(20));",
            "    CREATE TABLE #Scratch (Id INT, Note NVARCHAR(100));"]
    marks: dict[str, int] = {}
    k = 0
    while len(out) < n_lines - 2:
        ln = len(out) + 1
        if ln >= 120 and "alias" not in marks:
            marks["alias"] = ln
            out.append("    SELECT o.OrderId, o.Status FROM dbo.Orders AS o WHERE o.CustomerId = @CustomerId;")
            marks["cte"] = len(out) + 1
            out += ["    WITH Ranked AS (",
                    "        SELECT o.OrderId, o.Status AS CurrentStatus FROM dbo.Orders AS o",
                    "    ), Latest AS (",
                    "        SELECT r.OrderId, r.CurrentStatus FROM Ranked AS r",
                    "    )",
                    "    INSERT INTO #TempOrders (OrderId, Status)",
                    "    SELECT l.OrderId, l.CurrentStatus FROM Latest AS l WHERE l.CurrentStatus <> 'Closed';"]
            marks["cte_end"] = len(out)
        elif ln >= 640 and "update" not in marks:
            marks["update"] = ln
            out.append("    UPDATE o SET o.Status = 'Shipped' FROM dbo.Orders o WHERE o.Status = @Status;")
        elif ln >= 910 and "temp" not in marks:
            marks["temp"] = ln
            out += ["    INSERT INTO dbo.OrderSummary (OrderId, CustomerId, CurrentStatus, StatusRank)",
                    "    SELECT t.OrderId, 1, t.Status, 1 FROM #TempOrders AS t;"]
        else:
            out.append(f"    UPDATE dbo.AuditLog SET ChangeNote = N'note {k}' WHERE AuditId = {k};")
            k += 1
    out += ["    DROP TABLE #TempOrders;", "END;"]
    return "\n".join(out) + "\n", marks


@pytest.fixture(scope="module")
def big():
    """Batch 1 fixtures + the generated procedure, the b2_06 event (Status → INT) and its blast radius."""
    from spire.graph.builder import build_graph
    from spire.graph.cascade import blast_radius
    from spire.graph.ranking import rank_graph
    from spire.sql.batch1_loader import load_batch1
    from spire.sql.batch2_extractor import extract_events
    from spire.sql.batching import SqlSourceFile

    sql, marks = big_proc()
    srcs = [SqlSourceFile.read(f) for f in sorted((REPO / "tests/fixtures/batch1").glob("*.sql"))]
    model = load_batch1([*srcs, SqlSourceFile.from_text("99_big.sql", sql)])
    sg = build_graph(model)
    rank_graph(sg)
    ev = extract_events(model, [REPO / "tests/fixtures/batch2/06_status_to_int.sql"]).events[0]
    return SimpleNamespace(sql=sql, lines=sql.split("\n"), marks=marks, model=model, sg=sg,
                           br=blast_radius(sg, model, ev), pid="proc:dbo.usp_bigreport")


def _slice(big, **kw):
    from spire.llm.slicer import slice_program

    args = {"budget_tokens": 4500, "context_lines": 15, "chars_per_token": 3.0, "target_label": "dbo.orders.status"}
    return slice_program(big.model, big.pid, {"column:dbo.orders.status"}, **(args | kw))


def _rendered(res) -> dict[int, str]:
    out = {}
    for line in res.text.split("\n"):
        m = re.match(r"^\s*(\d+): (.*)$", line)
        if m:
            out[int(m.group(1))] = m.group(2)
    return out


class TestSlicer:
    def test_big_proc_fits_budget(self, big):
        from spire.llm.auditor import Auditor
        from spire.llm.budget import estimate_tokens

        res = _slice(big)
        assert res.sliced and not res.truncated and res.tokens <= 4500
        s = settings().ollama
        req = Auditor(s, None, big.sg, big.model).prepare(big.br, big.pid)
        assert req.candidate.sliced
        total = sum(estimate_tokens(m["content"], s.budget.chars_per_token) for m in req.messages)
        assert total <= s.chat.num_ctx - s.chat.num_predict

    def test_declarations_and_targets_kept(self, big):
        res = _slice(big)
        shown = _rendered(res)
        for n, text in enumerate(big.lines, 1):
            if "DECLARE" in text or "CREATE TABLE #" in text:
                assert n in shown, n
        m = big.marks
        must = [m["alias"], *range(m["cte"], m["cte_end"] + 1), m["update"], m["temp"], m["temp"] + 1]
        assert set(must) <= set(shown)
        for n in must:      # context ±15 around each target statement
            assert {n - 15, n + 15} <= set(shown) | {n for n in range(1, 7)}
        assert set(range(1, 6)) <= set(shown)          # header: CREATE … BEGIN with the 6 params

    def test_original_line_numbers_and_markers(self, big):
        res = _slice(big)
        for n, text in _rendered(res).items():
            assert text == big.lines[n - 1]
        pl = big.model.programs[big.pid]
        starts = [st.line for st in pl.statements]
        markers = re.findall(r"-- … lines (\d+)–(\d+) omitted \((\d+) statements, none reference dbo\.orders\.status\) …",
                             res.text)
        assert markers and len(markers) == len(res.omitted)
        for a, b, k in markers:
            a, b, k = int(a), int(b), int(k)
            assert not set(range(a, b + 1)) & set(_rendered(res))
            assert k == sum(1 for s in starts if a <= s <= b)

    def test_deterministic(self, big):
        assert _slice(big).text == _slice(big).text

    def test_fixture_procs_unchanged(self, batch1_model):
        from spire.llm.slicer import number_lines, slice_program

        for pid in batch1_model.programs:
            info = batch1_model.catalog.programs[pid.split(":", 1)[1]]
            res = slice_program(batch1_model, pid, {"column:dbo.orders.status"}, budget_tokens=4500,
                                context_lines=15, chars_per_token=3.0)
            assert not res.sliced
            lines = {info.start_line + i: t for i, t in enumerate(info.definition.split("\n"))}
            assert res.text == number_lines(lines)

    def test_degradation_ladder(self, batch1_sources):
        from spire.llm.slicer import slice_program
        from spire.sql.batch1_loader import load_batch1
        from spire.sql.batching import SqlSourceFile

        body = ["CREATE PROCEDURE dbo.usp_Many AS", "BEGIN"]
        body += [f"    DECLARE @unrelated{i:02d} INT = {i};" for i in range(20)]
        body += [f"    UPDATE dbo.Orders SET Status = 'S{i:03d}' WHERE OrderId = {i} AND CustomerId > 0;"
                 for i in range(400)]
        body += ["END;"]
        model = load_batch1([*batch1_sources, SqlSourceFile.from_text("98_many.sql", "\n".join(body) + "\n")])
        hot = 2 + 20 + 350 + 1            # the 351st UPDATE
        res = slice_program(model, "proc:dbo.usp_many", {"column:dbo.orders.status"}, budget_tokens=1500,
                            context_lines=15, chars_per_token=3.0, priority_lines={hot})
        assert res.truncated and res.tokens <= 1500 and res.context_lines == 0
        assert res.ladder == ["context ±15", "context ±5", "context ±0", "dropped unrelated DECLAREs",
                              "collapsed long lists", "truncated target statements"]
        shown = _rendered(res)
        assert hot in shown and 23 in shown            # priority statement first, then the earliest
        assert not any("@unrelated" in t for t in shown.values())


class TestBudget:
    def test_calibration_ema_and_clamp(self, tmp_path):
        from spire.llm.budget import Calibrator

        c = Calibrator(3.0, path=tmp_path / "cal.json")
        assert c.observe(3500, 1000) == pytest.approx(3.15)
        for _ in range(50):
            c.observe(10_000, 1000)
        assert c.chars_per_token == 4.5
        for _ in range(50):
            c.observe(1000, 1000)
        assert c.chars_per_token == 2.5
        assert Calibrator(3.0, path=tmp_path / "cal.json").chars_per_token == 2.5   # persisted
        assert c.observe(1000, None) == 2.5                                       # no count, no change

    async def test_overflow_retries_with_smaller_budget(self, batch1_graph, batch1_model, blast):
        from spire.llm.auditor import Auditor
        from spire.llm.fake import FakeOllama

        fake = FakeOllama(prompt_eval_count=999_999)
        s = settings().ollama
        async with OllamaClient(s, transport=fake.transport) as client:
            rec = await Auditor(s, client, batch1_graph, batch1_model).audit(
                blast("06_status_to_int.sql"), "proc:dbo.usp_refreshstatusranking")
        assert rec.status == "done" and "context_overflow_retry" in rec.flags
        assert len(fake.requests) == 2           # retried once, not again
        second = fake.requests[1]["messages"][1]["content"]
        assert "sliced to lines" in second


# ======================================================================================= C. verdicts, streaming, failures, queue
def _ndjson(text: str, *, done_reason: str = "stop", pec: int = 900, size: int = 7) -> httpx.Response:
    lines = [json.dumps({"message": {"role": "assistant", "content": text[i:i + size]}, "done": False})
             for i in range(0, len(text), size)]
    lines.append(json.dumps({"message": {"role": "assistant", "content": ""}, "done": True,
                             "done_reason": done_reason, "prompt_eval_count": pec, "eval_count": 80}))
    return httpx.Response(200, content=("\n".join(lines) + "\n").encode())


VALID = {"severity": "HARD_BREAK", "confidence": 0.9, "affected_lines": [72],
         "reason": "ls.CurrentStatus <> 'Closed' fails after Status becomes INT.", "suggested_tsql_fix": None}
REFRESH = "proc:dbo.usp_refreshstatusranking"


@pytest.fixture
def auditor_for(batch1_graph, batch1_model):
    from spire.llm.auditor import Auditor

    def make(client, **kw):
        return Auditor(settings().ollama, client, batch1_graph, batch1_model, **kw)

    return make


class TestStreamExtract:
    @pytest.mark.parametrize("size", [1, 2, 5, 13, 1000])
    def test_severity_first_and_reason_deltas(self, size):
        from spire.llm.stream_extract import StreamExtractor

        reason = 'quote " backslash \\ newline\n tab\t unicode é ✓ 😀 and "severity": "FALSE_POSITIVE"'
        doc = json.dumps({"severity": "SOFT_IMPACT", "confidence": 0.5, "affected_lines": [1, 2],
                          "reason": reason, "suggested_tsql_fix": "SELECT 1;"}, ensure_ascii=size % 2 == 1)
        ex = StreamExtractor()
        events = []
        for i in range(0, len(doc), size):
            events += ex.feed(doc[i:i + size])
        assert events[0] == ("severity", "SOFT_IMPACT")
        assert [e for e in events if e[0] == "severity"] == [("severity", "SOFT_IMPACT")]
        assert "".join(t for k, t in events if k == "reason_delta") == reason == ex.reason
        assert json.loads(ex.text)["reason"] == reason


class TestVerdictValidation:
    @pytest.mark.parametrize("bad", [
        {**VALID, "extra": 1},
        {**VALID, "severity": "MAYBE"},
        {k: v for k, v in VALID.items() if k != "reason"},
        {**VALID, "reason": ""},
    ])
    def test_schema_violations(self, bad):
        from spire.llm.schema import VerdictError, parse_verdict

        with pytest.raises(VerdictError):
            parse_verdict(json.dumps(bad))

    def test_invalid_json(self):
        from spire.llm.schema import VerdictError, parse_verdict

        with pytest.raises(VerdictError, match="invalid JSON"):
            parse_verdict('{"severity": "HARD_BREAK", ')

    def test_confidence_clamped_not_rejected(self):
        from spire.llm.schema import parse_verdict

        v, warns, _ = parse_verdict(json.dumps({**VALID, "confidence": 1.4}))
        assert v.confidence == 1.0 and "clamped" in warns[0]

    def test_lines_filtered_and_fix_checked(self):
        from spire.llm.schema import parse_verdict

        v, warns, flags = parse_verdict(json.dumps({**VALID, "affected_lines": [3, 72, 999],
                                                    "suggested_tsql_fix": "this is ((( not sql"}),
                                        line_range=(53, 73))
        assert v.affected_lines == [72] and "[3, 999]" in warns[0] and flags == ["fix_unparsed"]
        v, _, flags = parse_verdict(json.dumps({**VALID, "suggested_tsql_fix": "UPDATE dbo.t SET c = 1 WHERE id = 2;"}))
        assert flags == []


class TestAuditFailures:
    async def test_stream_events_and_record(self, auditor_for, blast):
        from spire.llm.fake import FakeOllama

        fake = FakeOllama(responses={REFRESH: VALID}, chunk_size=3)
        events = []
        async with OllamaClient(settings().ollama, transport=fake.transport) as client:
            rec = await auditor_for(client).audit(blast("06_status_to_int.sql"), REFRESH,
                                                  lambda n, d: events.append((n, d)))
        names = [n for n, _ in events]
        assert names[0] == "audit_started" and names[1] == "severity" and names[-1] == "verdict"
        assert set(names[2:-1]) == {"reason_delta"}
        assert "".join(d["text"] for n, d in events if n == "reason_delta") == VALID["reason"]
        assert rec.status == "done" and rec.source == "llm" and rec.verdict.severity == "HARD_BREAK"
        assert rec.verdict.affected_lines == [72] and rec.model == "qwen3:8b" and rec.prompt_version == "audit-v2"
        assert rec.prompt_eval_count and rec.load_ms == 5 and rec.eval_ms == 60

    @pytest.mark.parametrize("bad", ['{"severity": "MAYBE", "confidence": 0.5, "affected_lines": [], "reason": "x",'
                                     ' "suggested_tsql_fix": null}', "not json at all"])
    async def test_invalid_output_retries_then_unparsed(self, auditor_for, blast, bad):
        with respx.mock(base_url=BASE) as router:
            route = router.post("/api/chat").mock(side_effect=lambda req: _ndjson(bad))
            async with OllamaClient(settings().ollama) as client:
                rec = await auditor_for(client).audit(blast("06_status_to_int.sql"), REFRESH)
        assert rec.status == "unparsed" and rec.source == "heuristic" and rec.verdict is None
        assert rec.severity == "HARD_BREAK"              # the heuristic is kept
        bodies = [json.loads(c.request.content) for c in route.calls]
        assert [b["options"]["num_predict"] for b in bodies] == [1024, 1536]

    async def test_length_cutoff_retries_with_larger_num_predict(self, auditor_for, blast):
        answers = iter([_ndjson(json.dumps(VALID)[:40], done_reason="length"), _ndjson(json.dumps(VALID))])
        with respx.mock(base_url=BASE) as router:
            route = router.post("/api/chat").mock(side_effect=lambda req: next(answers))
            async with OllamaClient(settings().ollama) as client:
                rec = await auditor_for(client).audit(blast("06_status_to_int.sql"), REFRESH)
        assert rec.status == "done" and rec.attempts == 2
        assert json.loads(route.calls[1].request.content)["options"]["num_predict"] == 1536

    @pytest.mark.parametrize("failure", [httpx.ConnectTimeout("slow"), httpx.ConnectError("refused"),
                                         httpx.Response(503, text="busy")])
    async def test_unavailable_backoff_then_pending(self, auditor_for, blast, failure):
        slept = []

        async def sleep(s):
            slept.append(s)

        def fail(req):
            if isinstance(failure, httpx.Response):
                return failure
            raise failure

        with respx.mock(base_url=BASE) as router:
            route = router.post("/api/chat").mock(side_effect=fail)
            async with OllamaClient(settings().ollama) as client:
                rec = await auditor_for(client, sleep=sleep).audit(blast("06_status_to_int.sql"), REFRESH)
        assert slept == [1.0, 2.0, 4.0] and route.call_count == 4
        assert rec.status == "pending_ollama" and rec.error["kind"] == "unavailable"

    async def test_read_timeout_fails(self, auditor_for, blast):
        with respx.mock(base_url=BASE) as router:
            router.post("/api/chat").mock(side_effect=httpx.ReadTimeout("silence"))
            async with OllamaClient(settings().ollama) as client:
                rec = await auditor_for(client).audit(blast("06_status_to_int.sql"), REFRESH)
        assert rec.status == "failed" and rec.error["kind"] == "timeout"

    async def test_total_timeout_fails(self, auditor_for, blast):
        from spire.llm.fake import FakeOllama

        fake = FakeOllama(delay_s=0.5)
        async with OllamaClient(settings().ollama, transport=fake.transport) as client:
            rec = await auditor_for(client, total_timeout_s=0.05).audit(blast("06_status_to_int.sql"), REFRESH)
        assert rec.status == "failed" and rec.error["kind"] == "timeout"

    async def test_model_missing_and_http_errors(self, auditor_for, blast):
        with respx.mock(base_url=BASE) as router:
            router.post("/api/chat").mock(return_value=httpx.Response(404, text='{"error":"model \\"qwen3:8b\\" not found"}'))
            async with OllamaClient(settings().ollama) as client:
                rec = await auditor_for(client).audit(blast("06_status_to_int.sql"), REFRESH)
        assert rec.status == "pending_ollama" and rec.error["kind"] == "model_missing" and "pull" in rec.error["hint"]
        with respx.mock(base_url=BASE) as router:
            router.post("/api/chat").mock(return_value=httpx.Response(500, text="boom"))
            async with OllamaClient(settings().ollama) as client:
                rec = await auditor_for(client).audit(blast("06_status_to_int.sql"), REFRESH)
        assert rec.status == "failed" and rec.error == {"kind": "http", "status": 500, "message": "boom"}

    async def test_truncated_context_caps_confidence(self, big):
        from spire.llm.auditor import Auditor
        from spire.llm.fake import FakeOllama

        s = settings(ollama__budget__candidate_tokens=500).ollama
        fake = FakeOllama(responses={big.pid: {**VALID, "affected_lines": [big.marks["update"]], "confidence": 0.95}})
        async with OllamaClient(s, transport=fake.transport) as client:
            rec = await Auditor(s, client, big.sg, big.model).audit(big.br, big.pid)
        assert rec.context_truncated and rec.sliced_ranges and rec.verdict.confidence == 0.6


B2_06_ORDER = [
    "func:dbo.fn_getactiveordersbycustomer", "proc:dbo.usp_processorderbatch", "proc:dbo.usp_refreshstatusranking",
    "proc:dbo.usp_runnightlyorderetl", "proc:dbo.usp_archiveclosedorders", "proc:dbo.usp_getordersbystatus",
    "func:dbo.fn_buildordersummary", "trigger:dbo.trg_orders_statusaudit", "proc:dbo.usp_getcustomerstatusreport",
    "proc:dbo.usp_runnightlybatch",
]


class TestAuditQueue:
    def test_priority_order_b2_06(self, batch1_graph, blast):
        from spire.llm.queue import order_nodes, priority

        br = blast("06_status_to_int.sql")
        assert order_nodes(br, batch1_graph) == B2_06_ORDER
        # hand check of the formula: hop 1 hard with authority a → 1.2·(0.5 + 0.5a); hop 2 soft → 0.6·0.5
        a = batch1_graph.node("func:dbo.fn_getactiveordersbycustomer")["hits_authority"]
        assert priority(br.node("func:dbo.fn_getactiveordersbycustomer"), batch1_graph, 0.6) == pytest.approx(1.2 * (0.5 + 0.5 * a))
        assert priority(br.node("proc:dbo.usp_runnightlybatch"), batch1_graph, 0.6) == pytest.approx(0.3)
        # dynamic SQL (needs_review) gets the 1.15 boost
        b1 = blast("01_drop_loyaltytier.sql")
        assert priority(b1.node("proc:dbo.usp_searchcustomers"), batch1_graph, 0.6) == pytest.approx(0.5 * 1.15)

    async def test_runs_in_priority_order_without_overlap(self, auditor_for, blast):
        from spire.llm.fake import FakeOllama
        from spire.llm.queue import AuditQueue

        fake = FakeOllama(delay_s=0.01)
        events = []
        async with OllamaClient(settings().ollama, transport=fake.transport) as client:
            q = AuditQueue(auditor_for(client), emit=lambda n, d: events.append((n, d)))
            q.submit(blast("06_status_to_int.sql"))
            recs = await q.run()
        assert [r.node_id for r in recs] == B2_06_ORDER and fake.max_in_flight == 1
        assert events[0] == ("queued", {"order": B2_06_ORDER})
        assert [d for n, d in events if n == "progress"][-1] == {"done": 10, "total": 10}
        per_item = [n for n, d in events if d.get("node_id") == REFRESH]
        assert per_item[0] == "audit_started" and per_item[1] == "severity" and per_item[-1] == "verdict"
        assert q.snapshot()["done"] == B2_06_ORDER

    async def test_concurrency_two_overlaps(self, auditor_for, blast):
        from spire.llm.fake import FakeOllama
        from spire.llm.queue import AuditQueue

        fake = FakeOllama(delay_s=0.02)
        async with OllamaClient(settings().ollama, transport=fake.transport) as client:
            q = AuditQueue(auditor_for(client), concurrency=2)
            q.submit(blast("06_status_to_int.sql"))
            await q.run()
        assert fake.max_in_flight == 2

    async def test_dedupe_and_cache(self, auditor_for, blast):
        from spire.llm.fake import FakeOllama
        from spire.llm.queue import AuditQueue

        fake = FakeOllama()
        async with OllamaClient(settings().ollama, transport=fake.transport) as client:
            auditor = auditor_for(client)
            q = AuditQueue(auditor)
            br = blast("06_status_to_int.sql")
            assert len(q.submit(br)) == 10 and q.submit(br) == []
            await q.run()
            n = len(fake.requests)
            q2 = AuditQueue(auditor)
            q2.submit(br)
            again = await q2.run()
        assert n == 10 and len(fake.requests) == 10 and all(r.cached for r in again)

    async def test_ollama_down_mid_run_then_resume(self, auditor_for, blast):
        from spire.llm.fake import FakeOllama
        from spire.llm.queue import AuditQueue

        fake = FakeOllama()
        events = []
        tripped = []

        def emit(name, data):
            events.append((name, data))
            if name == "verdict" and not tripped:
                tripped.append(True)
                fake.online = False          # goes down once, after the first completed audit

        async def no_sleep(_):
            return None

        async with OllamaClient(settings().ollama, transport=fake.transport) as client:
            q = AuditQueue(auditor_for(client, sleep=no_sleep), emit=emit)
            q.submit(blast("06_status_to_int.sql"))
            first = await q.run()
            assert [r.status for r in first] == ["done", "pending_ollama"]
            assert [d for n, d in events if n == "pending_ollama"] == [{"remaining": 9, "kind": "unavailable"}]
            assert q.pending == B2_06_ORDER[1:] and q.snapshot()["pending_ollama"] == B2_06_ORDER[1:]
            fake.online = True
            events.clear()
            resumed = await q.resume()
        assert [r.node_id for r in resumed] == B2_06_ORDER[1:] and {r.status for r in resumed} == {"done"}
        assert q.pending == [] and sorted(q.snapshot()["done"]) == sorted(B2_06_ORDER)


# ======================================================================================= D. preflight & setup_env
def _show(kind: str, *, dim: int = 768, ctx: int = 40960) -> dict:
    if kind == "embed":
        return {"capabilities": ["embedding"],
                "model_info": {"nomic-bert.embedding_length": dim, "nomic-bert.context_length": 2048}}
    return {"capabilities": ["completion", "tools", "thinking"],
            "model_info": {"qwen3.embedding_length": 4096, "qwen3.context_length": ctx}}


TAG_QWEN8 = {"name": "qwen3:8b", "digest": "500a1f067a9f" + "0" * 52, "size": 5_225_000_000}
TAG_QWEN14 = {"name": "qwen3:14b", "digest": "bdbd181c33f2" + "0" * 52, "size": 9_300_000_000}
TAG_NOMIC = {"name": "nomic-embed-text:latest", "digest": "0a109f422b47" + "0" * 52, "size": 274_000_000}
VERDICT_JSON = json.dumps({"severity": "HARD_BREAK", "confidence": 0.9, "affected_lines": [31],
                           "reason": "UPDATE assigns 'Shipped' to an INT column", "suggested_tsql_fix": None})


def mock_ollama(router: respx.MockRouter, *, tags=(TAG_QWEN8, TAG_NOMIC), embed_dim=768, ctx=40960,
                ps=(), show_embed_dim=768):
    router.get("/api/version").respond(json={"version": "0.40.20"})
    router.get("/api/tags").respond(json={"models": list(tags)})

    def show(request: httpx.Request) -> httpx.Response:
        model = json.loads(request.content)["model"]
        return httpx.Response(200, json=_show("embed", dim=show_embed_dim) if "nomic" in model else _show("chat", ctx=ctx))

    router.post("/api/show").mock(side_effect=show)
    router.get("/api/ps").respond(json={"models": list(ps)})
    router.post("/api/embed").respond(json={"embeddings": [[0.0] * embed_dim]})

    def chat(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        content = VERDICT_JSON if "format" in body else "OK"
        return httpx.Response(200, json={
            "message": {"role": "assistant", "content": content}, "done": True, "done_reason": "stop",
            "load_duration": 2_000_000_000, "prompt_eval_count": 600, "prompt_eval_duration": 8_000_000_000,
            "eval_count": 60, "eval_duration": 2_000_000_000})

    return router.post("/api/chat").mock(side_effect=chat)


@pytest.fixture
def ollama_mock():
    with respx.mock(base_url=BASE, assert_all_called=False) as router:
        yield router


@pytest.fixture
def memory_qdrant() -> QdrantProbe:
    return QdrantProbe(QdrantClient(":memory:"))


async def _preflight(s: AppSettings, **kw):
    async with OllamaClient(s.ollama) as client:
        return await run_preflight(s, client, available_ram=lambda: 30.0, **kw)


class TestPreflight:
    async def test_all_good(self, ollama_mock, memory_qdrant):
        mock_ollama(ollama_mock)
        rep = await _preflight(settings(), qdrant=memory_qdrant)
        assert rep.exit_code == 0, [(c.name, c.status, c.message) for c in rep.checks]
        assert rep.status == "ready" and rep.resolved_audit_model == "qwen3:8b"
        assert rep.embedding_length == 768 and rep.audit_context_length == 40960
        assert rep.digests["qwen3:8b"].startswith("500a1f067a9f")

    async def test_fallback_model_resolved_with_warning(self, ollama_mock):
        mock_ollama(ollama_mock, tags=(TAG_QWEN14, TAG_NOMIC))
        rep = await _preflight(settings({"OLLAMA_AUDIT_FALLBACK_MODELS": "qwen3:14b"}))
        assert rep.resolved_audit_model == "qwen3:14b" and rep.exit_code == 1
        assert {c.name: c.status for c in rep.checks}["audit_model"] == "warn"

    async def test_missing_models_fail(self, ollama_mock):
        mock_ollama(ollama_mock, tags=())
        rep = await _preflight(settings())
        assert rep.exit_code == 2 and rep.status == "degraded"
        assert set(rep.missing_models) == {"nomic-embed-text", "qwen3:8b"}
        assert any("--pull-models" in c.message for c in rep.checks if c.status == "fail")

    async def test_embedding_length_mismatch_fails(self, ollama_mock):
        mock_ollama(ollama_mock, show_embed_dim=1024)
        rep = await _preflight(settings())
        assert {c.name: c.status for c in rep.checks}["embed_dim"] == "fail" and rep.exit_code == 2

    async def test_context_length_too_small_fails(self, ollama_mock):
        mock_ollama(ollama_mock, ctx=4096)
        rep = await _preflight(settings())
        assert {c.name: c.status for c in rep.checks}["audit_context"] == "fail"

    async def test_digest_pin_mismatch_fails(self, ollama_mock):
        mock_ollama(ollama_mock)
        rep = await _preflight(settings({"OLLAMA__GOVERNANCE__PIN_DIGEST": "deadbeef"}))
        assert {c.name: c.status for c in rep.checks}["digest_pin"] == "fail"

    async def test_gpu_offload_reported(self, ollama_mock):
        mock_ollama(ollama_mock, ps=[{"name": "qwen3:8b", "size": 6_190_000_000, "size_vram": 6_190_000_000}])
        rep = await _preflight(settings())
        assert rep.gpu_offload["qwen3:8b"] == 1.0
        assert "GPU" in next(c.message for c in rep.checks if c.name == "offload")

    async def test_offline(self, ollama_mock):
        ollama_mock.get("/api/version").mock(side_effect=httpx.ConnectError("refused"))
        rep = await _preflight(settings())
        assert rep.status == "offline" and rep.exit_code == 2
        assert "install.ps1" in rep.checks[0].message

    async def test_qdrant_dimension_mismatch_disables_indexing(self, ollama_mock, memory_qdrant):
        mock_ollama(ollama_mock)
        memory_qdrant.client.create_collection("spire_objects", VectorParams(size=1024, distance=Distance.COSINE))
        rep = await _preflight(settings(), qdrant=memory_qdrant)
        q = next(c for c in rep.checks if c.name == "qdrant")
        assert q.status == "fail" and "--recreate-collection --yes" in q.message
        assert rep.indexing_enabled is False

    async def test_qdrant_unreachable_is_a_warning(self, ollama_mock):
        mock_ollama(ollama_mock)

        class Down:
            def collection_exists(self, _):
                raise ConnectionError("qdrant down")

        rep = await _preflight(settings(), qdrant=QdrantProbe(Down()))
        assert {c.name: c.status for c in rep.checks}["qdrant"] == "warn" and rep.indexing_enabled is False

    async def test_warmup_payloads_and_metrics(self, ollama_mock):
        chat_route = mock_ollama(ollama_mock)
        s = settings()
        async with OllamaClient(s.ollama) as client:
            rep = await run_preflight(s, client, available_ram=lambda: 30.0)
            m = await warmup(s, client, rep)
        first, probe = (json.loads(c.request.content) for c in chat_route.calls)
        assert first["think"] is False and first["options"]["num_predict"] == 1 and "format" not in first
        assert first["keep_alive"] == "10m"
        assert probe["format"] == audit_format() and probe["think"] is False
        embed_body = json.loads(next(c.request.content for c in ollama_mock.calls if c.request.url.path == "/api/embed"))
        assert embed_body["input"] == ["search_query: ping"]
        assert m["embed_dims"] == 768 and m["structured_output_valid"] is True
        assert m["prompt_tps"] == 75.0 and m["eval_tps"] == 30.0  # 600/8s, 60/2s
        assert m["projected_worst_ttft_s"] == round((8192 - 1024) / 75.0, 1)


class TestSetupEnvCli:
    @pytest.fixture(autouse=True)
    def _isolate(self, monkeypatch, tmp_path):
        import spire.llm.preflight as preflight_mod

        monkeypatch.setattr(setup_env, "detect_container_runtime", lambda: None)
        monkeypatch.setattr(preflight_mod, "available_ram_gb", lambda: 30.0)   # host free RAM must not decide
        monkeypatch.setattr(setup_env, "LEDGER", tmp_path / "ledger.jsonl")
        for k in list(os.environ):
            if k.startswith(("OLLAMA", "QDRANT")):
                monkeypatch.delenv(k)

    async def _run(self, argv, **kw):
        lines: list[str] = []
        code = await setup_env.main_async(
            [*argv, "--env-file", str(REPO / "nonexistent.env")], out=lines.append, **kw)
        return code, "\n".join(lines)

    async def test_pull_models_then_recheck(self, ollama_mock, memory_qdrant):
        mock_ollama(ollama_mock)
        ollama_mock.get("/api/tags").mock(side_effect=[
            httpx.Response(200, json={"models": []}),
            httpx.Response(200, json={"models": [TAG_QWEN8, TAG_NOMIC]}),
        ])
        progress = "\n".join(json.dumps(x) for x in [
            {"status": "pulling manifest"},
            {"status": "pulling", "digest": "sha256:aaaaaaaaaaaaaaaa", "total": 1000, "completed": 0},
            {"status": "pulling", "digest": "sha256:aaaaaaaaaaaaaaaa", "total": 1000, "completed": 500},
            {"status": "pulling", "digest": "sha256:aaaaaaaaaaaaaaaa", "total": 1000, "completed": 1000},
            {"status": "success"},
        ]) + "\n"
        pull = ollama_mock.post("/api/pull").respond(content=progress.encode())
        code, out = await self._run(["--pull-models"], qdrant=memory_qdrant)
        assert pull.call_count == 2  # embed + audit model
        assert "50%" in out and "100%" in out and "pulling manifest" in out
        assert code == 0, out

    async def test_recreate_requires_yes(self, memory_qdrant):
        memory_qdrant.client.create_collection("spire_objects", VectorParams(size=1024, distance=Distance.COSINE))
        code, out = await self._run(["--recreate-collection"], qdrant=memory_qdrant)
        assert code == 2 and "--yes" in out
        assert memory_qdrant.vector_size("spire_objects") == 1024  # untouched

    async def test_recreate_with_yes(self, ollama_mock, memory_qdrant):
        mock_ollama(ollama_mock)
        memory_qdrant.client.create_collection("spire_objects", VectorParams(size=1024, distance=Distance.COSINE))
        code, out = await self._run(["--recreate-collection", "--yes"], qdrant=memory_qdrant)
        assert memory_qdrant.vector_size("spire_objects") == 768
        assert code == 0, out

    async def test_json_report_and_warmup_ledger(self, ollama_mock, memory_qdrant, tmp_path):
        mock_ollama(ollama_mock)
        code, out = await self._run(["--json", "--warmup"], qdrant=memory_qdrant)
        rep = json.loads(out)
        assert code == 0 and rep["status"] == "ready" and rep["exit_code"] == 0
        assert rep["warmup"]["structured_output_valid"] is True
        ledger = [json.loads(line) for line in (tmp_path / "ledger.jsonl").read_text().splitlines()]
        assert ledger[0]["kind"] == "warmup" and ledger[0]["prompt_tps"] == 75.0

    async def test_human_output_lists_config_sources(self, ollama_mock, memory_qdrant):
        mock_ollama(ollama_mock)
        code, out = await self._run([], qdrant=memory_qdrant)
        assert "ollama.chat.num_ctx" in out and "<- yaml" in out and "status: ready" in out


# ======================================================================================= E. degraded mode
class TestDegradedMode:
    """§9.7: with Ollama unreachable everything deterministic still works; recovery resumes and backfills."""

    def _ingest(self, client):
        from conftest import FIXTURES, upload

        b1 = upload(client, 1, sorted((FIXTURES / "batch1").glob("*.sql")))
        b2 = upload(client, 2, [FIXTURES / "batch2" / "00_full_migration.sql"])
        return b1, b2

    def test_offline_ingest_search_audit_then_recover(self, make_api, fixtures_dir, blast, batch1_graph):
        from conftest import sse_events

        from spire.graph.snapshot import hits_snapshot
        from spire.llm.queue import order_nodes

        client, fake = make_api(online=False)
        assert client.get("/api/health").json()["ollama"] == "offline"
        b1, b2 = self._ingest(client)
        assert b1[-1][0] == "complete" and b2[-1][0] == "complete"

        # embedding skipped, points stored as pending_embeddings
        embed = next(d for n, d in b1 if n == "stage" and d["stage"] == "embed")
        assert embed == {"stage": "embed", "status": "skipped", "reason": "ollama offline"}
        index = next(d for n, d in b1 if n == "stage" and d["stage"] == "index")
        assert index["status"] == "pending_embeddings" and index["pending"] == index["points"] == 25

        # HITS and every blast radius equal the online golden data
        state = client.app.state.spire
        golden = json.loads((fixtures_dir / "expected" / "hits_scores.json").read_text(encoding="utf-8"))
        snap = hits_snapshot(state.ws.sg)
        assert all(snap[n] == pytest.approx(v, abs=1e-5) for n, v in golden.items())
        expected = [ev for f in sorted((fixtures_dir / "expected").glob("b2_*.json"))
                    for ev in json.loads(f.read_text(encoding="utf-8"))["events"]]
        events = client.get("/api/events").json()["events"]
        assert len(events) == len(expected) == 9
        for ev, want in zip(events, expected, strict=True):
            doc = client.get(f"/api/events/{ev['id']}/blast-radius").json()
            hops: dict[str, list[str]] = {}
            for bucket in doc["hops"].values():
                for n in bucket:
                    hops.setdefault(str(n["hop"]), []).append(n["node_id"])
            assert {h: sorted(v) for h, v in hops.items()} == {h: sorted(v) for h, v in want["hops"].items()}
            assert {b["node_id"]: b["reason"] for b in doc["blockers"]} == want["blockers"]

        # exact and lexical search work; semantic is a 503 with a notice; hybrid falls back to lexical
        exact = client.get("/api/search", params={"q": "dbo.usp_RunNightlyBatch", "mode": "exact"}).json()
        assert exact["hits"][0]["node_id"] == "proc:dbo.usp_runnightlybatch"
        lex = client.get("/api/search", params={"q": "loyalty tier discount", "mode": "lexical"}).json()
        assert "func:dbo.fn_getcustomertierdiscount" in [h["node_id"] for h in lex["hits"][:3]]
        sem = client.get("/api/search", params={"q": "loyalty discount", "mode": "semantic"})
        assert sem.status_code == 503 and "unavailable" in sem.json()["notice"]
        hyb = client.get("/api/search", params={"q": "loyalty discount"}).json()
        assert hyb["mode"] == "lexical" and hyb["notice"]

        # audit-all → every item pending_ollama, one pending_ollama{remaining} event, no HTTP chat calls
        eid = events[-1]["id"]
        r = client.post(f"/api/events/{eid}/audit-all")
        ev = sse_events(client, f"/api/jobs/{r.json()['job_id']}/events")
        names = [n for n, _ in ev]
        assert names.count("pending_ollama") == 1 and "verdict" not in names
        assert next(d for n, d in ev if n == "pending_ollama")["remaining"] == 10
        assert ev[-1][1]["pending"] == 10 and fake.requests == []
        q = client.get("/api/audit/queue").json()
        assert q["counts"]["pending_ollama"] == 10 and q["ollama"] == "offline"
        badges = [n["audit"] for b in client.get(f"/api/events/{eid}/blast-radius").json()["hops"].values()
                  for n in b if n["audit"]]
        assert badges and all(b["status"] == "pending_ollama" for b in badges)

        # Ollama comes back: the poller tick (here: an explicit recheck) → ready, auto-resume, backfill
        fake.online = True
        rc = client.post("/api/health/ollama/recheck").json()
        assert rc["status"] == "ready" and rc["resume_job"]
        resumed = sse_events(client, f"/api/jobs/{rc['resume_job']}/events")
        want = order_nodes(blast("06_status_to_int.sql"), batch1_graph)
        assert [d["node_id"] for n, d in resumed if n == "verdict"] == want
        assert resumed[-1] == ("complete", {"records": 10, "by_status": {"done": 10}, "pending": 0})
        q = client.get("/api/audit/queue").json()
        assert q["counts"]["pending_ollama"] == 0 and q["counts"]["done"] == 10
        h = client.get("/api/health").json()
        assert h["ollama"] == "ready" and h["pending_audits"] == 0 and h["pending_embeddings"] == 0
        assert state.store.pending() == []
        sem = client.get("/api/search", params={"q": "customer loyalty discount", "mode": "semantic"})
        assert sem.status_code == 200 and sem.json()["hits"]

    def test_manual_resume_without_auto_resume(self, make_api):
        from conftest import sse_events

        s = load_settings(env={}, dotenv_path=None, ollama__queue__auto_resume=False)
        client, fake = make_api(online=False, settings=s)
        self._ingest(client)
        eid = client.get("/api/events").json()["events"][0]["id"]
        sse_events(client, f"/api/jobs/{client.post(f'/api/events/{eid}/audit-all').json()['job_id']}/events")
        pending = client.get("/api/audit/queue").json()["counts"]["pending_ollama"]
        assert pending > 0
        fake.online = True
        rc = client.post("/api/health/ollama/recheck").json()
        assert rc["status"] == "ready" and rc["resume_job"] is None       # no auto-resume
        r = client.post("/api/audit/queue/resume")
        assert r.status_code == 202 and r.json()["pending"] == pending
        ev = sse_events(client, f"/api/jobs/{r.json()['job_id']}/events")
        assert ev[-1][1]["pending"] == 0 and ev[-1][1]["by_status"] == {"done": pending}

    def test_ollama_drops_mid_run(self, make_api):
        """Online at preflight, offline during the run: the auditor's retries end in pending_ollama."""
        from conftest import sse_events

        s = load_settings(env={}, dotenv_path=None, ollama__queue__backoff_s=[0.0], ollama__queue__max_retries=1)
        client, fake = make_api(settings=s)
        self._ingest(client)
        fake.online = False
        eid = client.get("/api/events").json()["events"][-1]["id"]
        ev = sse_events(client, f"/api/jobs/{client.post(f'/api/events/{eid}/audit-all').json()['job_id']}/events")
        err = next(d for n, d in ev if n == "audit_error")
        assert err["kind"] == "unavailable" and ev[-1][1]["pending"] == 10


# ======================================================================================= F. live
async def _ollama_up(url: str) -> bool:
    try:
        async with httpx.AsyncClient(timeout=2) as c:
            return (await c.get(f"{url}/api/version")).status_code == 200
    except httpx.HTTPError:
        return False


@pytest.mark.live
async def test_live_preflight_real_ollama():
    s = load_settings()
    if not await _ollama_up(s.ollama.url):
        pytest.skip("Ollama not reachable")
    async with OllamaClient(s.ollama) as client:
        rep = await run_preflight(s, client)
    assert rep.resolved_audit_model == normalize_model_name(s.ollama.models.audit)
    assert rep.embedding_length == s.ollama.models.embed_dim
    assert not [c for c in rep.checks if c.status == "fail"], rep.to_dict()
