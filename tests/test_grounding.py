"""Tests for T6 — MiniLMGroundingChecker.

Covers:
  - A claim citing unrelated evidence is flagged 'unsupported'.
  - A claim closely matching its cited evidence is flagged 'supported'.
  - GroundingReport structure (overall float, verdicts list with required keys).
  - Behaviour when no evidence is cited (uncertain).
  - Behaviour with MockGenerator for borderline cases.
"""

import sys
import pathlib

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

from cce.contracts import Draft, EvidenceItem, GroundingReport
from cce.adapters.generator_mock import MockGenerator


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _make_evidence(text: str, title: str = "Test Doc", page: str = "1") -> EvidenceItem:
    return EvidenceItem(
        text=text,
        source_path=f"docs/{title.lower().replace(' ', '_')}.pdf",
        title=title,
        section="Section",
        year="2024",
        page_no=page,
        score=0.9,
    )


def _make_draft(claims, evidence):
    return Draft(
        id="d-test",
        brief_id="b-test",
        content="Test draft content.",
        model="mock",
        claims=claims,
        evidence=evidence,
    )


# ---------------------------------------------------------------------------
# Core verdict tests
# ---------------------------------------------------------------------------

def test_unrelated_claim_is_unsupported():
    """A claim about cooking pasta should be flagged unsupported against CVC evidence."""
    from cce.grounding import MiniLMGroundingChecker

    evidence = [
        _make_evidence(
            "Corporate venture capital has grown rapidly over the past decade "
            "as incumbents seek strategic innovation.",
            title="CVC Overview",
        )
    ]
    draft = _make_draft(
        claims=[("The chef prepares pasta with tomato sauce in the kitchen.", [0])],
        evidence=evidence,
    )

    checker = MiniLMGroundingChecker(generator=MockGenerator())
    report = checker.check(draft, evidence)

    assert isinstance(report, GroundingReport)
    assert len(report.verdicts) == 1
    assert report.verdicts[0]["verdict"] == "unsupported", (
        f"Expected 'unsupported' but got {report.verdicts[0]['verdict']!r} "
        f"(sim={report.verdicts[0].get('score', '?')})"
    )


def test_matching_claim_is_supported():
    """A claim closely paraphrasing its evidence should be flagged supported."""
    from cce.grounding import MiniLMGroundingChecker

    evidence = [
        _make_evidence(
            "Corporate venture capital has grown rapidly over the past decade "
            "as incumbents seek strategic innovation.",
            title="CVC Overview",
        )
    ]
    draft = _make_draft(
        claims=[("Corporate venture capital has grown rapidly", [0])],
        evidence=evidence,
    )

    checker = MiniLMGroundingChecker(generator=MockGenerator())
    report = checker.check(draft, evidence)

    assert isinstance(report, GroundingReport)
    assert len(report.verdicts) == 1
    assert report.verdicts[0]["verdict"] == "supported", (
        f"Expected 'supported' but got {report.verdicts[0]['verdict']!r} "
        f"(sim={report.verdicts[0].get('score', '?')})"
    )


def test_mixed_claims_produces_correct_verdicts():
    """A draft with one supported and one unsupported claim produces both verdicts."""
    from cce.grounding import MiniLMGroundingChecker

    evidence = [
        _make_evidence(
            "Corporate venture capital has grown rapidly over the past decade.",
            title="CVC Overview",
            page="1",
        ),
        _make_evidence(
            "Portfolio construction in CVC differs from traditional VC.",
            title="Portfolio Guide",
            page="2",
        ),
    ]
    draft = _make_draft(
        claims=[
            # Closely matches evidence[0] → should be supported
            ("Corporate venture capital has grown rapidly", [0]),
            # Unrelated to evidence[1] → should be unsupported
            ("A fresh salad with olive oil and lemon dressing is delicious.", [1]),
        ],
        evidence=evidence,
    )

    checker = MiniLMGroundingChecker(generator=MockGenerator())
    report = checker.check(draft, evidence)

    verdicts_by_text = {v["claim"][:20]: v["verdict"] for v in report.verdicts}
    assert len(report.verdicts) == 2

    # overall score should be 0.5 (1 supported out of 2)
    assert report.overall == pytest.approx(0.5, abs=0.01)

    # Find the verdicts
    supported_found = any(v["verdict"] == "supported" for v in report.verdicts)
    unsupported_found = any(v["verdict"] == "unsupported" for v in report.verdicts)
    assert supported_found, "Expected at least one 'supported' verdict"
    assert unsupported_found, "Expected at least one 'unsupported' verdict"


# ---------------------------------------------------------------------------
# GroundingReport structure
# ---------------------------------------------------------------------------

def test_grounding_report_has_overall_float():
    """GroundingReport.overall is a float in [0, 1]."""
    from cce.grounding import MiniLMGroundingChecker

    evidence = [_make_evidence("CVC is growing.", title="CVC")]
    draft = _make_draft(
        claims=[("CVC is growing.", [0])],
        evidence=evidence,
    )
    checker = MiniLMGroundingChecker(generator=MockGenerator())
    report = checker.check(draft, evidence)

    assert isinstance(report.overall, float)
    assert 0.0 <= report.overall <= 1.0


def test_grounding_report_verdicts_keys():
    """Each verdict dict has 'claim', 'verdict', and 'score' keys."""
    from cce.grounding import MiniLMGroundingChecker

    evidence = [_make_evidence("CVC is growing.", title="CVC")]
    draft = _make_draft(
        claims=[("CVC is growing.", [0])],
        evidence=evidence,
    )
    checker = MiniLMGroundingChecker(generator=MockGenerator())
    report = checker.check(draft, evidence)

    for v in report.verdicts:
        assert "claim" in v
        assert "verdict" in v
        assert "score" in v
        assert v["verdict"] in {"supported", "unsupported", "uncertain"}


def test_grounding_report_no_claims():
    """A draft with no claims produces an empty verdicts list and overall=1.0."""
    from cce.grounding import MiniLMGroundingChecker

    evidence = [_make_evidence("text", title="Doc")]
    draft = _make_draft(claims=[], evidence=evidence)
    checker = MiniLMGroundingChecker(generator=MockGenerator())
    report = checker.check(draft, evidence)

    assert report.verdicts == []
    assert report.overall == 1.0


def test_grounding_uncited_claim_is_uncertain():
    """A claim that cites no evidence indices is marked uncertain."""
    from cce.grounding import MiniLMGroundingChecker

    evidence = [_make_evidence("CVC is growing.", title="CVC")]
    draft = _make_draft(
        claims=[("Some claim with no citation.", [])],
        evidence=evidence,
    )
    checker = MiniLMGroundingChecker(generator=MockGenerator())
    report = checker.check(draft, evidence)

    assert len(report.verdicts) == 1
    assert report.verdicts[0]["verdict"] == "uncertain"


# ---------------------------------------------------------------------------
# Sim score sanity
# ---------------------------------------------------------------------------

def test_matching_claim_has_high_sim_score():
    """The sim score for a matching claim should be > 0.5."""
    from cce.grounding import MiniLMGroundingChecker

    evidence = [
        _make_evidence(
            "Corporate venture capital has grown rapidly over the past decade.",
            title="CVC Overview",
        )
    ]
    draft = _make_draft(
        claims=[("Corporate venture capital has grown rapidly", [0])],
        evidence=evidence,
    )
    checker = MiniLMGroundingChecker(generator=MockGenerator())
    report = checker.check(draft, evidence)

    assert report.verdicts[0]["score"] > 0.5


def test_unrelated_claim_has_low_sim_score():
    """The sim score for an unrelated claim should be < 0.1."""
    from cce.grounding import MiniLMGroundingChecker

    evidence = [
        _make_evidence(
            "Corporate venture capital has grown rapidly over the past decade.",
            title="CVC Overview",
        )
    ]
    draft = _make_draft(
        claims=[("The chef prepares pasta with tomato sauce in the kitchen.", [0])],
        evidence=evidence,
    )
    checker = MiniLMGroundingChecker(generator=MockGenerator())
    report = checker.check(draft, evidence)

    assert report.verdicts[0]["score"] < 0.1
