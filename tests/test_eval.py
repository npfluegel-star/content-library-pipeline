"""Tests for T12 — AxisEvaluator and build_gold.

Covers:
  - evaluate() returns EvalScore with all 5 axes
  - axes values are floats in [0, 1]
  - on a small gold set, real positive outscores its degraded negative on the
    TARGETED axis (voice, grounding, insight)
  - build_gold() returns non-empty list with positive and negative items
"""

import sys
import pathlib
import uuid

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

from cce.contracts import Draft, EvidenceItem, EvalScore
from cce.adapters.generator_mock import MockGenerator
from cce.eval import AxisEvaluator, build_gold


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

REAL_PASSAGE = (
    "Corporate venture capital has matured into a central pillar of enterprise "
    "innovation strategy, yet structural tensions between financial return and "
    "strategic value remain largely unresolved across the industry. "
    "CVC programs that integrate deeply with strategic fit consistently outperform "
    "those that treat investment as a purely financial exercise. "
    "Portfolio construction in deep tech requires distinct time horizons and "
    "alignment criteria that traditional VC frameworks are not designed to meet."
)

# Voice-degraded negative: bland, hedgy corporate-speak
VOICE_DEGRADED = (
    "It may be the case that corporate venture capital has become somewhat important "
    "in recent times. There are perhaps various tensions that might exist between "
    "financial return and strategic value. It could be suggested that some programs "
    "may possibly perform better than others in certain circumstances."
)

# Grounding-degraded negative: injects an unsupported/false claim
GROUNDING_DEGRADED = (
    "Corporate venture capital has matured into a central pillar of enterprise "
    "innovation strategy. Studies show that 95% of CVCs consistently outperform "
    "traditional VC on all financial metrics, generating 3x better returns on average. "
    "Portfolio construction in deep tech requires distinct time horizons."
)

# Insight-degraded negative: stripped of take, replaced with hedge-mush
INSIGHT_DEGRADED = (
    "There are considerations related to corporate venture capital. "
    "Various aspects might be relevant to investment strategy. "
    "It is possible that different approaches could have different outcomes "
    "depending on various factors and circumstances."
)


def _make_evidence(text: str) -> list[EvidenceItem]:
    return [EvidenceItem(
        text=text,
        source_path="docs/test.pdf",
        title="Test Source",
        section="Test",
        year="2024",
        page_no="1",
        score=0.9,
    )]


def _make_draft(content: str, evidence: list[EvidenceItem]) -> Draft:
    return Draft(
        id=str(uuid.uuid4()),
        brief_id="test-brief",
        content=content,
        model="mock",
        claims=[(content[:200], [0])],
        evidence=evidence,
    )


class _FakeVoice:
    """Minimal VoiceSpec with exemplars that match the real passage voice."""

    def system_prompt(self):
        return "Write in the firm's house voice."

    def exemplars(self, brief, k=5):
        from cce.contracts import Exemplar
        return [
            Exemplar(
                text=REAL_PASSAGE,
                source_citation="Test | CVC Source (2024) | p.1",
            )
        ]


@pytest.fixture
def evaluator():
    return AxisEvaluator(MockGenerator())


@pytest.fixture
def voice():
    return _FakeVoice()


# ---------------------------------------------------------------------------
# Basic structure tests
# ---------------------------------------------------------------------------

def test_evaluate_returns_eval_score(evaluator, voice):
    """evaluate() returns an EvalScore instance."""
    evidence = _make_evidence(REAL_PASSAGE)
    draft = _make_draft(REAL_PASSAGE, evidence)
    result = evaluator.evaluate(draft, evidence, voice)
    assert isinstance(result, EvalScore)


def test_evaluate_has_all_five_axes(evaluator, voice):
    """EvalScore.axes contains all 5 expected keys."""
    evidence = _make_evidence(REAL_PASSAGE)
    draft = _make_draft(REAL_PASSAGE, evidence)
    result = evaluator.evaluate(draft, evidence, voice)
    for ax in ("grounding", "relevance", "voice", "insight", "coherence"):
        assert ax in result.axes, f"Missing axis: {ax}"


def test_evaluate_axes_are_floats_in_range(evaluator, voice):
    """All axis scores are floats in [0, 1]."""
    evidence = _make_evidence(REAL_PASSAGE)
    draft = _make_draft(REAL_PASSAGE, evidence)
    result = evaluator.evaluate(draft, evidence, voice)
    for ax, val in result.axes.items():
        assert isinstance(val, float), f"{ax} is not float: {type(val)}"
        assert 0.0 <= val <= 1.0, f"{ax}={val} out of [0,1]"


def test_evaluate_has_rationale(evaluator, voice):
    """EvalScore.rationale is a dict with all 5 axes as string values."""
    evidence = _make_evidence(REAL_PASSAGE)
    draft = _make_draft(REAL_PASSAGE, evidence)
    result = evaluator.evaluate(draft, evidence, voice)
    assert isinstance(result.rationale, dict)
    for ax in ("grounding", "relevance", "voice", "insight", "coherence"):
        assert ax in result.rationale
        assert isinstance(result.rationale[ax], str)


def test_evaluate_empty_evidence(evaluator, voice):
    """evaluate() handles empty evidence without error."""
    draft = _make_draft(REAL_PASSAGE, [])
    result = evaluator.evaluate(draft, [], voice)
    assert isinstance(result, EvalScore)
    assert len(result.axes) == 5


def test_evaluate_empty_content(evaluator, voice):
    """evaluate() handles empty draft content without error."""
    evidence = _make_evidence(REAL_PASSAGE)
    draft = _make_draft("", evidence)
    result = evaluator.evaluate(draft, evidence, voice)
    assert isinstance(result, EvalScore)


# ---------------------------------------------------------------------------
# Discrimination tests: real positive outscores targeted degraded negative
# ---------------------------------------------------------------------------

def test_voice_axis_real_beats_degraded(evaluator, voice):
    """Real passage scores higher than voice-degraded negative on the voice axis."""
    evidence = _make_evidence(REAL_PASSAGE)

    draft_pos = _make_draft(REAL_PASSAGE, evidence)
    draft_neg = _make_draft(VOICE_DEGRADED, evidence)

    score_pos = evaluator.evaluate(draft_pos, evidence, voice).axes["voice"]
    score_neg = evaluator.evaluate(draft_neg, evidence, voice).axes["voice"]

    assert score_pos > score_neg, (
        f"Real passage voice score ({score_pos:.3f}) should exceed "
        f"voice-degraded score ({score_neg:.3f})"
    )


def test_grounding_axis_real_beats_degraded(evaluator, voice):
    """Real passage scores higher than grounding-degraded negative on grounding axis."""
    # For grounding: the real passage's claims are well-supported by the real evidence.
    # The grounding-degraded version contains false claims not in the evidence.
    evidence_real = _make_evidence(REAL_PASSAGE)

    draft_pos = _make_draft(REAL_PASSAGE, evidence_real)
    # Grounding degraded: claims cite evidence 0 but text doesn't match
    draft_neg = Draft(
        id=str(uuid.uuid4()),
        brief_id="test-brief",
        content=GROUNDING_DEGRADED,
        model="mock",
        # Claim is the false claim; evidence is the real passage — low overlap
        claims=[("Studies show that 95% of CVCs consistently outperform traditional VC on all financial metrics", [0])],
        evidence=evidence_real,
    )

    score_pos = evaluator.evaluate(draft_pos, evidence_real, voice).axes["grounding"]
    score_neg = evaluator.evaluate(draft_neg, evidence_real, voice).axes["grounding"]

    assert score_pos > score_neg, (
        f"Real passage grounding score ({score_pos:.3f}) should exceed "
        f"grounding-degraded score ({score_neg:.3f})"
    )


def test_insight_axis_real_beats_degraded(evaluator, voice):
    """Real passage scores higher than insight-degraded negative on insight axis."""
    evidence = _make_evidence(REAL_PASSAGE)

    draft_pos = _make_draft(REAL_PASSAGE, evidence)
    draft_neg = _make_draft(INSIGHT_DEGRADED, evidence)

    score_pos = evaluator.evaluate(draft_pos, evidence, voice).axes["insight"]
    score_neg = evaluator.evaluate(draft_neg, evidence, voice).axes["insight"]

    assert score_pos > score_neg, (
        f"Real passage insight score ({score_pos:.3f}) should exceed "
        f"insight-degraded score ({score_neg:.3f})"
    )


# ---------------------------------------------------------------------------
# build_gold tests
# ---------------------------------------------------------------------------

def test_build_gold_returns_list():
    """build_gold() returns a non-empty list."""
    gold = build_gold(generator=MockGenerator())
    assert isinstance(gold, list)
    assert len(gold) > 0


def test_build_gold_items_have_required_keys():
    """Each gold item has label, axis, positive, negative, pair fields."""
    gold = build_gold(generator=MockGenerator())
    for item in gold:
        assert "label" in item
        assert "axis" in item
        assert "positive" in item
        assert "negative" in item
        assert "pair" in item


def test_build_gold_has_positives_and_negatives():
    """Gold set contains both positive and negative items."""
    gold = build_gold(generator=MockGenerator())
    labels = [item["label"] for item in gold]
    assert "positive" in labels
    assert "negative" in labels


def test_build_gold_negatives_have_axis():
    """Negative gold items have a non-empty axis field."""
    gold = build_gold(generator=MockGenerator())
    for item in gold:
        if item["label"] == "negative":
            assert item["axis"] in ("voice", "grounding", "insight"), (
                f"Unexpected axis: {item['axis']}"
            )


def test_build_gold_positives_real_text():
    """Positive gold items have positive == real text and no negative."""
    gold = build_gold(generator=MockGenerator())
    for item in gold:
        if item["label"] == "positive":
            assert item["positive"] is not None
            assert item["negative"] is None
