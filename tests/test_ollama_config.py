"""Ollama configuration, payloads and preflight (PLAN.md §9.9).

M0 covers group A (settings & payloads), group D (preflight & setup_env) and a live preflight smoke test.
Groups B (slicer), C (AuditVerdict streaming/failures/queue) and E (degraded mode) arrive with M7/M8.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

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
        assert list(f["properties"]) == ["severity", "confidence", "affected_lines", "reason", "suggested_tsql_fix"]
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
        monkeypatch.setattr(setup_env, "detect_container_runtime", lambda: None)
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
