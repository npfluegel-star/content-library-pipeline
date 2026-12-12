"""Tests for T11 — SyntheticGenerator.

Covers:
  - invert_briefs returns pairs whose positive equals the real text
  - degrade produces a negative tagged with the right axis and provenance="synthetic"
  - NO pair ever has a synthetic positive (safe asymmetry)
  - quality_gate sets verified appropriately (True/False based on generator response)
  - Invalid axis raises ValueError
  - SyntheticGenerator satisfies the SyntheticGenerator protocol
"""

import sys
import pathlib
from dataclasses import replace

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

from cce.contracts import SyntheticPair, EvidenceItem
from cce.adapters.generator_mock import MockGenerator
from cce.synthetic import SyntheticGenerator


# ---------------------------------------------------------------------------
# Fixture data — real corpus passages
# ---------------------------------------------------------------------------

REAL_PASSAGES = [
    "Corporate venture capital has grown rapidly over the past decade as incumbents seek strategic innovation.",
    "Example Ventures focuses on deep tech and climate innovation through strategic CVC partnerships.",
    "Portfolio construction in CVC differs fundamentally from traditional VC in alignment and time horizon.",
]

REAL_EVIDENCE_ITEMS = [
    EvidenceItem(
        text="Corporate venture capital has grown rapidly over the past decade.",
        source_path="docs/cvc_overview.pdf",
        title="CVC Overview 2024",
        section="Introduction",
        year="2024",
        page_no="1",
        score=0.9,
    ),
    EvidenceItem(
        text="Example Ventures focuses on deep tech and climate innovation.",
        source_path="docs/example_profile.pdf",
        title="Example Ventures Profile",
        section="Strategy",
        year="2023",
        page_no="5",
        score=0.85,
    ),
]


@pytest.fixture
def gen():
    """A SyntheticGenerator backed by the offline MockGenerator."""
    return SyntheticGenerator(MockGenerator())


# ---------------------------------------------------------------------------
# invert_briefs — Strategy A
# ---------------------------------------------------------------------------

def test_invert_briefs_returns_list(gen):
    """invert_briefs returns a list of SyntheticPair objects, one per passage."""
    pairs = gen.invert_briefs(REAL_PASSAGES)
    assert isinstance(pairs, list)
    assert len(pairs) == len(REAL_PASSAGES)
    for pair in pairs:
        assert isinstance(pair, SyntheticPair)


def test_invert_briefs_positive_equals_real_text(gen):
    """positive must be the exact real passage text for every pair."""
    pairs = gen.invert_briefs(REAL_PASSAGES)
    for pair, real_text in zip(pairs, REAL_PASSAGES):
        assert pair.positive == real_text, (
            f"positive was not the real text:\n"
            f"  positive={pair.positive!r}\n"
            f"  real    ={real_text!r}"
        )


def test_invert_briefs_strategy_is_invert_brief(gen):
    """strategy='invert_brief' for all pairs from invert_briefs."""
    pairs = gen.invert_briefs(REAL_PASSAGES)
    for pair in pairs:
        assert pair.strategy == "invert_brief"


def test_invert_briefs_provenance_is_real(gen):
    """provenance='real' for all pairs from invert_briefs."""
    pairs = gen.invert_briefs(REAL_PASSAGES)
    for pair in pairs:
        assert pair.provenance == "real"


def test_invert_briefs_negative_is_none(gen):
    """invert_briefs pairs have negative=None (no degraded text needed)."""
    pairs = gen.invert_briefs(REAL_PASSAGES)
    for pair in pairs:
        assert pair.negative is None


def test_invert_briefs_brief_is_dict(gen):
    """brief field is populated as a dict (inferred by the generator)."""
    pairs = gen.invert_briefs(REAL_PASSAGES)
    for pair in pairs:
        assert isinstance(pair.brief, dict)


def test_invert_briefs_with_evidence_items(gen):
    """invert_briefs accepts EvidenceItem objects; positive = item.text."""
    pairs = gen.invert_briefs(REAL_EVIDENCE_ITEMS)
    assert len(pairs) == len(REAL_EVIDENCE_ITEMS)
    for pair, item in zip(pairs, REAL_EVIDENCE_ITEMS):
        assert pair.positive == item.text
        assert pair.provenance == "real"


def test_invert_briefs_source_citation_from_evidence_items(gen):
    """source_citation is populated from EvidenceItem.citation."""
    pairs = gen.invert_briefs(REAL_EVIDENCE_ITEMS)
    for pair, item in zip(pairs, REAL_EVIDENCE_ITEMS):
        assert pair.source_citation == item.citation


def test_invert_briefs_empty_list(gen):
    """Empty passage list → empty result list."""
    assert gen.invert_briefs([]) == []


def test_invert_briefs_unique_ids(gen):
    """Every returned pair has a unique id."""
    pairs = gen.invert_briefs(REAL_PASSAGES)
    ids = [p.id for p in pairs]
    assert len(ids) == len(set(ids))


# ---------------------------------------------------------------------------
# degrade — Strategy B
# ---------------------------------------------------------------------------

def test_degrade_voice_axis(gen):
    """degrade with axis='voice' sets axis and provenance correctly."""
    pair = gen.degrade(REAL_PASSAGES[0], "voice")
    assert isinstance(pair, SyntheticPair)
    assert pair.axis == "voice"
    assert pair.provenance == "synthetic"
    assert pair.strategy == "degrade"


def test_degrade_grounding_axis(gen):
    """degrade with axis='grounding' sets axis and provenance correctly."""
    pair = gen.degrade(REAL_PASSAGES[1], "grounding")
    assert pair.axis == "grounding"
    assert pair.provenance == "synthetic"
    assert pair.strategy == "degrade"


def test_degrade_insight_axis(gen):
    """degrade with axis='insight' sets axis and provenance correctly."""
    pair = gen.degrade(REAL_PASSAGES[2], "insight")
    assert pair.axis == "insight"
    assert pair.provenance == "synthetic"
    assert pair.strategy == "degrade"


def test_degrade_positive_equals_real_passage(gen):
    """positive must always equal the real passage text (safe asymmetry)."""
    for axis in ("voice", "grounding", "insight"):
        for passage in REAL_PASSAGES:
            pair = gen.degrade(passage, axis)
            assert pair.positive == passage, (
                f"SAFE ASYMMETRY VIOLATION (axis={axis}): "
                f"positive != real passage\n"
                f"  positive={pair.positive!r}\n"
                f"  passage ={passage!r}"
            )


def test_degrade_negative_is_not_none(gen):
    """degrade always sets negative to a non-None string."""
    for axis in ("voice", "grounding", "insight"):
        pair = gen.degrade(REAL_PASSAGES[0], axis)
        assert pair.negative is not None
        assert isinstance(pair.negative, str)


def test_degrade_negative_differs_from_positive(gen):
    """negative differs from positive (MockGenerator produces a hash string)."""
    for axis in ("voice", "grounding", "insight"):
        pair = gen.degrade(REAL_PASSAGES[0], axis)
        # MockGenerator hashes (system, messages, model) → hash ≠ real passage
        assert pair.negative != pair.positive


def test_degrade_initially_unverified(gen):
    """degrade sets verified=False initially; quality_gate updates it."""
    pair = gen.degrade(REAL_PASSAGES[0], "voice")
    assert pair.verified is False


def test_degrade_unknown_axis_raises(gen):
    """degrade raises ValueError for an unrecognized axis."""
    with pytest.raises(ValueError, match="Unknown axis"):
        gen.degrade(REAL_PASSAGES[0], "clarity")


def test_degrade_all_axes_produce_pairs(gen):
    """All three valid axes produce well-formed SyntheticPair objects."""
    for axis in ("voice", "grounding", "insight"):
        pair = gen.degrade(REAL_PASSAGES[0], axis)
        assert isinstance(pair, SyntheticPair)
        assert pair.axis == axis
        assert pair.positive == REAL_PASSAGES[0]
        assert pair.negative is not None


# ---------------------------------------------------------------------------
# Safe asymmetry — no synthetic positive, anywhere
# ---------------------------------------------------------------------------

def test_no_synthetic_positive_invert_briefs(gen):
    """invert_briefs: positive == real text for every pair (not the generated brief)."""
    pairs = gen.invert_briefs(REAL_PASSAGES)
    for i, (pair, real_text) in enumerate(zip(pairs, REAL_PASSAGES)):
        assert pair.positive == real_text, (
            f"pair[{i}] has synthetic positive: "
            f"{pair.positive!r} != {real_text!r}"
        )


def test_no_synthetic_positive_degrade(gen):
    """degrade: positive is always the real passage, never the degraded text."""
    for axis in ("voice", "grounding", "insight"):
        for passage in REAL_PASSAGES:
            pair = gen.degrade(passage, axis)
            assert pair.positive == passage, (
                f"SAFE ASYMMETRY VIOLATION (axis={axis}): "
                f"positive is not the real passage"
            )


def test_safe_asymmetry_combined(gen):
    """Across all strategies, no pair has a positive outside the real corpus."""
    real_corpus_set = set(REAL_PASSAGES)

    invert_pairs = gen.invert_briefs(REAL_PASSAGES)
    degrade_pairs = [
        gen.degrade(p, ax)
        for p in REAL_PASSAGES
        for ax in ("voice", "grounding", "insight")
    ]

    for pair in invert_pairs + degrade_pairs:
        assert pair.positive in real_corpus_set, (
            f"Positive not found in real corpus: {pair.positive!r}"
        )


def test_safe_asymmetry_with_evidence_items(gen):
    """invert_briefs with EvidenceItems: positive == item.text (real corpus text)."""
    pairs = gen.invert_briefs(REAL_EVIDENCE_ITEMS)
    for pair, item in zip(pairs, REAL_EVIDENCE_ITEMS):
        assert pair.positive == item.text, (
            f"Positive is not real EvidenceItem text: "
            f"{pair.positive!r} != {item.text!r}"
        )


# ---------------------------------------------------------------------------
# quality_gate
# ---------------------------------------------------------------------------

def test_quality_gate_returns_synthetic_pair(gen):
    """quality_gate returns a SyntheticPair instance."""
    pair = gen.degrade(REAL_PASSAGES[0], "voice")
    gated = gen.quality_gate(pair)
    assert isinstance(gated, SyntheticPair)


def test_quality_gate_sets_verified_bool(gen):
    """quality_gate sets verified to a bool value."""
    pair = gen.degrade(REAL_PASSAGES[0], "voice")
    assert pair.verified is False  # initially False from degrade()

    gated = gen.quality_gate(pair)
    assert isinstance(gated.verified, bool)


def test_quality_gate_preserves_other_fields(gen):
    """quality_gate preserves all fields except verified."""
    pair = gen.degrade(REAL_PASSAGES[0], "insight")
    gated = gen.quality_gate(pair)

    assert gated.id == pair.id
    assert gated.strategy == pair.strategy
    assert gated.provenance == pair.provenance
    assert gated.axis == pair.axis
    assert gated.positive == pair.positive
    assert gated.negative == pair.negative
    assert gated.source_citation == pair.source_citation
    assert gated.brief == pair.brief


def test_quality_gate_no_negative_returns_unverified(gen):
    """quality_gate returns verified=False when negative is None."""
    pair = gen.invert_briefs([REAL_PASSAGES[0]])[0]
    assert pair.negative is None

    gated = gen.quality_gate(pair)
    assert gated.verified is False


def test_quality_gate_empty_axis_returns_unverified(gen):
    """quality_gate returns verified=False when axis is empty string."""
    pair = gen.degrade(REAL_PASSAGES[0], "voice")
    pair_no_axis = replace(pair, axis="")  # simulate missing axis

    gated = gen.quality_gate(pair_no_axis)
    assert gated.verified is False


def test_quality_gate_mock_generator_defaults_to_true(gen):
    """MockGenerator returns [mock:hexdigest] — no PASS/FAIL → defaults to verified=True."""
    pair = gen.degrade(REAL_PASSAGES[0], "voice")
    gated = gen.quality_gate(pair)
    # MockGenerator output is [mock:...] — hex chars only, no PASS or FAIL
    assert gated.verified is True


def test_quality_gate_pass_response_sets_unverified():
    """When generator responds with PASS, verified=False (degradation did not take)."""
    class _PassGen:
        def generate(self, system, messages, *, model=None):
            return "PASS"

    gen_pass = SyntheticGenerator(_PassGen())
    pair = gen_pass.degrade(REAL_PASSAGES[0], "grounding")
    gated = gen_pass.quality_gate(pair)
    assert gated.verified is False


def test_quality_gate_fail_response_sets_verified():
    """When generator responds with FAIL, verified=True (degradation confirmed)."""
    class _FailGen:
        def generate(self, system, messages, *, model=None):
            return "FAIL"

    gen_fail = SyntheticGenerator(_FailGen())
    pair = gen_fail.degrade(REAL_PASSAGES[0], "insight")
    gated = gen_fail.quality_gate(pair)
    assert gated.verified is True


def test_quality_gate_case_insensitive_pass():
    """quality_gate is case-insensitive: 'pass' → verified=False."""
    class _LowerPassGen:
        def generate(self, system, messages, *, model=None):
            return "pass"

    gen_lower = SyntheticGenerator(_LowerPassGen())
    pair = gen_lower.degrade(REAL_PASSAGES[0], "voice")
    gated = gen_lower.quality_gate(pair)
    assert gated.verified is False


def test_quality_gate_case_insensitive_fail():
    """quality_gate is case-insensitive: 'fail' → verified=True."""
    class _LowerFailGen:
        def generate(self, system, messages, *, model=None):
            return "fail"

    gen_lower = SyntheticGenerator(_LowerFailGen())
    pair = gen_lower.degrade(REAL_PASSAGES[1], "grounding")
    gated = gen_lower.quality_gate(pair)
    assert gated.verified is True


def test_quality_gate_all_axes(gen):
    """quality_gate works across all three axes."""
    for axis in ("voice", "grounding", "insight"):
        pair = gen.degrade(REAL_PASSAGES[0], axis)
        gated = gen.quality_gate(pair)
        assert isinstance(gated.verified, bool)
        assert gated.axis == axis


# ---------------------------------------------------------------------------
# Protocol conformance
# ---------------------------------------------------------------------------

def test_satisfies_synthetic_generator_protocol():
    """SyntheticGenerator satisfies the SyntheticGenerator Protocol from interfaces.py."""
    from cce.interfaces import SyntheticGenerator as _Protocol
    gen = SyntheticGenerator(MockGenerator())
    assert isinstance(gen, _Protocol)


def test_invert_briefs_signature():
    """invert_briefs accepts a list and returns list[SyntheticPair]."""
    gen = SyntheticGenerator(MockGenerator())
    result = gen.invert_briefs(["some passage"])
    assert isinstance(result, list)
    assert all(isinstance(p, SyntheticPair) for p in result)


def test_degrade_signature():
    """degrade accepts (str, str) and returns SyntheticPair."""
    gen = SyntheticGenerator(MockGenerator())
    result = gen.degrade("some passage", "voice")
    assert isinstance(result, SyntheticPair)
