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
