from __future__ import annotations

from pathlib import Path

import pytest

FIXTURES = Path(__file__).parent / "fixtures"


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--update-golden",
        action="store_true",
        default=False,
        help="regenerate generated golden files (only hits_scores.json; hand-authored expectations are never rewritten)",
    )


@pytest.fixture
def update_golden(request: pytest.FixtureRequest) -> bool:
    return bool(request.config.getoption("--update-golden"))


@pytest.fixture
def fixtures_dir() -> Path:
    return FIXTURES


@pytest.fixture(scope="session")
def batch1_sources():
    from spire.sql.batching import SqlSourceFile

    return [SqlSourceFile.read(f) for f in sorted((FIXTURES / "batch1").glob("*.sql"))]


@pytest.fixture(scope="session")
def batch1_catalog(batch1_sources):
    from spire.sql.catalog import build_catalog

    return build_catalog(batch1_sources)


@pytest.fixture(scope="session")
def batch1_analyzer(batch1_catalog):
    from spire.sql.lineage import Analyzer

    an = Analyzer(batch1_catalog)
    an.analyze_all()
    return an


@pytest.fixture(scope="session")
def batch1_model(batch1_sources):
    from spire.sql.batch1_loader import load_batch1

    return load_batch1(batch1_sources)


@pytest.fixture(scope="session")
def batch1_graph(batch1_model):
    """The Batch 1 graph, HITS-ranked (scores on node attrs)."""
    from spire.graph.builder import build_graph
    from spire.graph.ranking import rank_graph

    sg = build_graph(batch1_model)
    rank_graph(sg)
    return sg


@pytest.fixture(scope="session")
def blast(batch1_graph, batch1_model):
    """``blast(file, index=0, **kw)``: the blast radius of one Batch 2 fixture event (memoized)."""
    from spire.graph.cascade import blast_radius
    from spire.sql.batch2_extractor import extract_events

    memo: dict = {}

    def get(file: str, index: int = 0, **kw):
        key = (file, index, tuple(sorted(kw.items())))
        if key not in memo:
            ev = extract_events(batch1_model, [FIXTURES / "batch2" / file]).events[index]
            memo[key] = blast_radius(batch1_graph, batch1_model, ev, **kw)
        return memo[key]

    return get


@pytest.fixture(scope="session")
def audit_cases():
    import json

    return {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted((FIXTURES / "audit_cases").glob("*.json"))}


# --- API (M8) ---------------------------------------------------------------------------------------------
def sse_events(client, url: str, method: str = "GET", **kw) -> list[tuple[str, dict]]:
    """Read a whole SSE stream: ``[(event, data), ...]``."""
    import json

    out: list[tuple[str, dict]] = []
    name = None
    with client.stream(method, url, **kw) as r:
        assert r.status_code == 200, r.read()
        for line in r.iter_lines():
            if line.startswith("event: "):
                name = line[7:]
            elif line.startswith("data: "):
                out.append((name, json.loads(line[6:])))
    return out


def upload(client, batch: int, paths, *, expect: int = 202) -> list[tuple[str, dict]]:
    """POST files to ``/api/batches/{batch}`` and return the job's SSE events (or the error response).

    ``paths`` holds paths (sent under their base name) or ``(upload name, path)`` pairs, e.g. the relative name
    ``app/csharp/OrderRepository.cs`` a folder upload sends."""
    pairs = [x if isinstance(x, tuple) else (x.name, x) for x in paths]
    files = [("files", (name, p.read_bytes(), "application/octet-stream")) for name, p in pairs]
    r = client.post(f"/api/batches/{batch}", files=files)
    assert r.status_code == expect, r.text
    if expect != 202:
        return r
    return sse_events(client, f"/api/jobs/{r.json()['job_id']}/events")


@pytest.fixture
def make_api():
    """``make_api(online=True, preflight=True, **state_kw)`` → ``(TestClient, FakeOllama)`` over fake services.

    The poller is off (tests trigger ``POST /api/health/ollama/recheck``); the client is closed at teardown."""
    import contextlib

    from fastapi.testclient import TestClient

    from spire.api.app import create_app
    from spire.config import load_settings
    from spire.llm.fake import FakeOllama

    stack = contextlib.ExitStack()

    def make(*, online: bool = True, preflight: bool = True, **kw):
        fake = kw.pop("fake_ollama", None) or FakeOllama(online=online)
        settings = kw.pop("settings", None) or load_settings(env={}, dotenv_path=None)
        app = create_app(poll=False, preflight=False, settings=settings, fake=True, fake_ollama=fake, **kw)
        client = stack.enter_context(TestClient(app))
        if preflight:
            assert client.post("/api/health/ollama/recheck").status_code == 200
        return client, fake

    yield make
    stack.close()


@pytest.fixture
def loaded_api(make_api):
    """An online fake-services API with the Batch 1 fixtures and the full migration ingested."""
    client, fake = make_api()
    upload(client, 1, sorted((FIXTURES / "batch1").glob("*.sql")))
    upload(client, 2, [FIXTURES / "batch2" / "00_full_migration.sql"])
    return client, fake
