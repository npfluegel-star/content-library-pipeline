"""Shared pytest fixtures for CCE tests.

Provides:
  - fixture_corpus: 3 in-memory EvidenceItem pages covering different scenarios
    (with year, with year, without year) for unit testing retrieval and citation logic.
  - mock_generator: a MockGenerator instance (deterministic, no network).
"""
import sys
import pathlib

# Ensure repo root is on sys.path so `import cce` works regardless of how
# pytest is invoked (e.g. `python -m pytest tests/` from the repo root).
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

import pytest
from cce.contracts import EvidenceItem
from cce.adapters.generator_mock import MockGenerator


@pytest.fixture(autouse=True)
def _isolate_drafter_db(tmp_path, monkeypatch):
    """Route every test's durable capture store to a per-test temp DB so no
    test ever writes to the real ~/.cvc-drafter/drafter.db. Tests that set
    CVC_DRAFTER_DB themselves (module-local fixtures run after this one) still
    win; this is a safety net for tests that don't.

    Also neutralizes the trained likeness-model path to a non-existent temp file
    and resets the eval module's likeness cache, so a real model trained into
    ~/.cvc-drafter/ never bleeds into the heuristic-voice tests.
    """
    monkeypatch.setenv("CVC_DRAFTER_DB", str(tmp_path / "drafter.db"))
    monkeypatch.setenv("CVC_LIKENESS_MODEL_PATH", str(tmp_path / "no_likeness.joblib"))
    monkeypatch.setenv("CVC_REWARD_MODEL_PATH", str(tmp_path / "no_reward.joblib"))
    try:
        import cce.eval as _ev
        _ev._LIKENESS_MODEL = None
        _ev._LIKENESS_TRIED = False
    except Exception:
        pass


FIXTURE_CORPUS = [
    EvidenceItem(
        text="Corporate venture capital has grown rapidly over the past decade as incumbents seek strategic innovation.",
        source_path="docs/cvc_overview.pdf",
        title="CVC Overview 2024",
        section="Introduction",
        year="2024",
        page_no="1",
        score=0.9,
    ),
    EvidenceItem(
        text="Example Ventures focuses on deep tech and climate innovation through strategic CVC partnerships.",
        source_path="docs/example_profile.pdf",
        title="Example Ventures Profile",
        section="Strategy",
        year="2023",
        page_no="5",
        score=0.85,
    ),
    EvidenceItem(
        text="Portfolio construction in CVC differs fundamentally from traditional VC in alignment and time horizon.",
        source_path="docs/portfolio_strategy.pdf",
        title="Portfolio Strategy Guide",
        section="Framework",
        year="",
        page_no="12",
        score=0.75,
    ),
]


@pytest.fixture
def fixture_corpus() -> list[EvidenceItem]:
    """Three in-memory EvidenceItem pages for unit tests."""
    return list(FIXTURE_CORPUS)


@pytest.fixture
def mock_generator() -> MockGenerator:
    """A MockGenerator instance — deterministic, no network."""
    return MockGenerator()
