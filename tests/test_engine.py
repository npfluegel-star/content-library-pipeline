"""Tests for T5 — DrafterEngine.draft().

Covers:
  - draft() returns a contracts.Draft instance.
  - Draft has non-empty content.
  - Draft has >= 1 EvidenceItem in .evidence.
  - Draft has >= 1 (claim_text, [evidence_idx]) tuple in .claims.
  - All tests use MockGenerator + a FakeRetriever (fixture corpus) — no network.
"""

import sys
import pathlib

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

from cce.contracts import Brief, Draft, EvidenceItem
from cce.adapters.generator_mock import MockGenerator


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

class FakeRetriever:
    """Returns a fixed list of EvidenceItems regardless of query."""

    def __init__(self, items: list[EvidenceItem]) -> None:
        self._items = items

    def retrieve(self, query: str, *, limit: int = 8) -> list[EvidenceItem]:
        return list(self._items[:limit])


class FakeVoice:
    """Minimal VoiceSpec implementation for tests."""

    def system_prompt(self) -> str:
        return "You are a helpful assistant. Write clearly and cite evidence."

    def exemplars(self, brief, k: int = 4) -> list:
        return []


@pytest.fixture
def fake_retriever(fixture_corpus) -> FakeRetriever:
    return FakeRetriever(fixture_corpus)


@pytest.fixture
def fake_voice() -> FakeVoice:
    return FakeVoice()


@pytest.fixture
def sample_brief() -> Brief:
    return Brief(
        id="brief-test-001",
        kind="draft",
        topic="corporate venture capital trends and portfolio construction",
        params={},
    )


@pytest.fixture
def engine(fake_retriever, fake_voice, mock_generator):
    from cce.engine import DrafterEngine
    return DrafterEngine(fake_retriever, fake_voice, mock_generator)


# ---------------------------------------------------------------------------
# Basic contract tests
# ---------------------------------------------------------------------------

def test_draft_returns_draft_instance(engine, sample_brief):
    """draft() returns a contracts.Draft."""
    draft = engine.draft(sample_brief)
    assert isinstance(draft, Draft)


def test_draft_has_nonempty_content(engine, sample_brief):
    """Draft.content is a non-empty string."""
    draft = engine.draft(sample_brief)
    assert isinstance(draft.content, str)
    assert len(draft.content) > 0


def test_draft_brief_id_matches(engine, sample_brief):
    """Draft.brief_id matches the Brief.id it was produced from."""
    draft = engine.draft(sample_brief)
    assert draft.brief_id == sample_brief.id


def test_draft_has_id(engine, sample_brief):
    """Draft.id is a non-empty string (UUID)."""
    draft = engine.draft(sample_brief)
    assert isinstance(draft.id, str)
    assert len(draft.id) > 0


def test_draft_has_model(engine, sample_brief):
    """Draft.model is a non-empty string."""
    draft = engine.draft(sample_brief)
    assert isinstance(draft.model, str)
    assert len(draft.model) > 0


# ---------------------------------------------------------------------------
# Evidence requirements
# ---------------------------------------------------------------------------

def test_draft_has_evidence(engine, sample_brief):
    """Draft.evidence has at least one EvidenceItem."""
    draft = engine.draft(sample_brief)
    assert isinstance(draft.evidence, list)
    assert len(draft.evidence) >= 1


def test_draft_evidence_are_evidence_items(engine, sample_brief):
    """All items in Draft.evidence are EvidenceItem instances."""
    draft = engine.draft(sample_brief)
    for ev in draft.evidence:
        assert isinstance(ev, EvidenceItem)


def test_draft_evidence_deduped(fixture_corpus, fake_voice, mock_generator):
    """Evidence is deduplicated by (source_path, page_no)."""
    # FakeRetriever returns fixture_corpus for every sub-query, so the gather
    # step will call retrieve() 3 times and receive 9 total items — all from
    # the 3 unique pages in fixture_corpus.  After deduplication, evidence
    # should have exactly 3 items (the 3 unique pages).
    from cce.engine import DrafterEngine
    retriever = FakeRetriever(fixture_corpus)
    eng = DrafterEngine(retriever, fake_voice, mock_generator)
    brief = Brief(id="b", kind="draft", topic="CVC trends", params={})
    draft = eng.draft(brief)
    # Must not exceed the number of unique pages in fixture_corpus.
    unique_pages = {(ev.source_path, ev.page_no) for ev in fixture_corpus}
    assert len(draft.evidence) <= len(unique_pages)


# ---------------------------------------------------------------------------
# Claims requirements
# ---------------------------------------------------------------------------

def test_draft_has_claims(engine, sample_brief):
    """Draft.claims has at least one (claim_text, [evidence_idx]) tuple."""
    draft = engine.draft(sample_brief)
    assert isinstance(draft.claims, list)
    assert len(draft.claims) >= 1


def test_draft_claims_structure(engine, sample_brief):
    """Each claim is a (str, list) pair."""
    draft = engine.draft(sample_brief)
    for claim in draft.claims:
        assert len(claim) == 2
        claim_text, ev_indices = claim
        assert isinstance(claim_text, str)
        assert isinstance(ev_indices, list)


def test_draft_claim_indices_in_bounds(engine, sample_brief):
    """All evidence indices in claims refer to valid evidence positions."""
    draft = engine.draft(sample_brief)
    n = len(draft.evidence)
    for _claim_text, ev_indices in draft.claims:
        for idx in ev_indices:
            assert 0 <= idx < n, f"Claim evidence index {idx} is out of bounds (n={n})"


# ---------------------------------------------------------------------------
# Different briefs produce different drafts (deterministic per input)
# ---------------------------------------------------------------------------

def test_different_briefs_different_content(engine):
    """Two different briefs produce different Draft content (MockGenerator is hash-based)."""
    b1 = Brief(id="b1", kind="draft", topic="CVC diligence frameworks", params={})
    b2 = Brief(id="b2", kind="draft", topic="deep tech climate innovation funding", params={})
    d1 = engine.draft(b1)
    d2 = engine.draft(b2)
    assert d1.content != d2.content


# ---------------------------------------------------------------------------
# Empty retriever — engine is robust to no evidence
# ---------------------------------------------------------------------------

def test_draft_empty_retriever(fake_voice, mock_generator):
    """Engine handles a retriever that returns no results."""
    from cce.engine import DrafterEngine

    class EmptyRetriever:
        def retrieve(self, q, *, limit=8):
            return []

    eng = DrafterEngine(EmptyRetriever(), fake_voice, mock_generator)
    brief = Brief(id="b", kind="draft", topic="anything", params={})
    draft = eng.draft(brief)
    assert isinstance(draft, Draft)
    assert isinstance(draft.content, str)
