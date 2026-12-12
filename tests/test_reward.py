"""Tests for T8 — TypedEditReward.

Covers:
  - A lightly-edited final scores a higher value than a heavily/factually-edited one.
  - Reward.components is always a dict with all 5 buckets present.
  - Reward.value is in [0, 1].
  - Reward is a vector (components populated), never a bare scalar.
  - Attribution dict is present and maps to pipeline stages.
  - Heuristic classifier correctly identifies factual, stylistic, cosmetic edits.
  - Reward.brief_id and .draft_id match the inputs.
"""

import sys
import pathlib
import uuid

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

from cce.contracts import Brief, Draft, EvidenceItem, Final, Reward
from cce.reward import TypedEditReward, _split_sentences, _heuristic_classify


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

DRAFT_CONTENT = (
    "Corporate venture capital has grown rapidly over the past decade. "
    "Silicon Valley leads CVC investment globally. "
    "Companies like Google and Intel pioneered this model."
)

LIGHT_FINAL_CONTENT = (
    "Corporate venture capital has grown rapidly over the past decade. "
    "Silicon Valley leads CVC investment globally. "
    "Companies like Google and Intel were early pioneers of this model."
)

# Heavy factual edit: numbers introduced, claims reversed
HEAVY_FINAL_CONTENT = (
    "Corporate venture capital declined sharply in 2023. "
    "Only 15% of Fortune 500 companies maintain CVC programs. "
    "The average return rate is negative 5% annually."
)


def _make_evidence():
    return [
        EvidenceItem(
            text="CVC has grown rapidly.",
            source_path="docs/cvc.pdf",
            title="CVC Overview",
            section="Intro",
            year="2024",
            page_no="1",
            score=0.9,
        )
    ]


@pytest.fixture
def base_draft() -> Draft:
    brief_id = str(uuid.uuid4())
    return Draft(
        id=str(uuid.uuid4()),
        brief_id=brief_id,
        content=DRAFT_CONTENT,
        model="mock",
        claims=[("CVC grew rapidly", [0])],
        evidence=_make_evidence(),
    )


@pytest.fixture
def light_final(base_draft) -> Final:
    return Final(
        id=str(uuid.uuid4()),
        brief_id=base_draft.brief_id,
        draft_id=base_draft.id,
        content=LIGHT_FINAL_CONTENT,
        edited_by="human",
    )


@pytest.fixture
def heavy_final(base_draft) -> Final:
    return Final(
        id=str(uuid.uuid4()),
        brief_id=base_draft.brief_id,
        draft_id=base_draft.id,
        content=HEAVY_FINAL_CONTENT,
        edited_by="human",
    )


@pytest.fixture
def identical_final(base_draft) -> Final:
    return Final(
        id=str(uuid.uuid4()),
        brief_id=base_draft.brief_id,
        draft_id=base_draft.id,
        content=DRAFT_CONTENT,  # unchanged
        edited_by="human",
    )


# ---------------------------------------------------------------------------
# Core scoring tests
# ---------------------------------------------------------------------------

def test_light_edit_scores_higher_than_heavy(mock_generator, base_draft, light_final, heavy_final):
    """A lightly-edited final must score higher value than a heavily/factually-edited one."""
    reward_fn = TypedEditReward(mock_generator)

    light_reward = reward_fn.score(base_draft, light_final)
    heavy_reward = reward_fn.score(base_draft, heavy_final)

    assert light_reward.value > heavy_reward.value, (
        f"Light edit ({light_reward.value:.3f}) should score higher "
        f"than heavy/factual edit ({heavy_reward.value:.3f})"
    )


def test_identical_final_scores_one(mock_generator, base_draft, identical_final):
    """An unchanged final should score 1.0 (no edits)."""
    reward_fn = TypedEditReward(mock_generator)
    reward = reward_fn.score(base_draft, identical_final)
    assert abs(reward.value - 1.0) < 1e-9


def test_value_in_range(mock_generator, base_draft, light_final, heavy_final):
    """Reward.value must be in [0, 1] for all cases."""
    reward_fn = TypedEditReward(mock_generator)
    for final in (light_final, heavy_final):
        reward = reward_fn.score(base_draft, final)
        assert 0.0 <= reward.value <= 1.0, f"value out of range: {reward.value}"


# ---------------------------------------------------------------------------
# Components dict — vector requirement
# ---------------------------------------------------------------------------

def test_components_is_dict(mock_generator, base_draft, light_final):
    """Reward.components must be a dict."""
    reward = TypedEditReward(mock_generator).score(base_draft, light_final)
    assert isinstance(reward.components, dict)


def test_components_has_all_five_buckets(mock_generator, base_draft, light_final):
    """Reward.components must contain all 5 typed buckets."""
    expected_keys = {"cosmetic", "stylistic", "structural", "factual", "additive"}
    reward = TypedEditReward(mock_generator).score(base_draft, light_final)
    assert set(reward.components.keys()) == expected_keys


def test_components_has_all_five_buckets_heavy(mock_generator, base_draft, heavy_final):
    """All 5 buckets present even when edits are heavy."""
    expected_keys = {"cosmetic", "stylistic", "structural", "factual", "additive"}
    reward = TypedEditReward(mock_generator).score(base_draft, heavy_final)
    assert set(reward.components.keys()) == expected_keys


def test_reward_is_vector_not_scalar(mock_generator, base_draft, light_final):
    """Reward must carry a populated components dict — it is NOT a bare scalar."""
    reward = TypedEditReward(mock_generator).score(base_draft, light_final)
    # A bare scalar would have no .components attribute or an empty dict
    assert isinstance(reward.components, dict)
    assert len(reward.components) == 5
    # Counts are integers >= 0
    for k, v in reward.components.items():
        assert isinstance(v, int), f"component {k!r} should be int, got {type(v)}"
        assert v >= 0


def test_heavy_edit_has_nonzero_factual_component(mock_generator, base_draft, heavy_final):
    """The heavy factual edit should register factual changes in components."""
    reward = TypedEditReward(mock_generator).score(base_draft, heavy_final)
    assert reward.components["factual"] > 0, (
        "Heavy factual final should have factual > 0 in components"
    )


# ---------------------------------------------------------------------------
# Attribution
# ---------------------------------------------------------------------------

def test_attribution_is_dict(mock_generator, base_draft, heavy_final):
    """Reward.attribution must be a dict."""
    reward = TypedEditReward(mock_generator).score(base_draft, heavy_final)
    assert isinstance(reward.attribution, dict)


def test_factual_edit_attribution_points_to_retriever(mock_generator, base_draft, heavy_final):
    """Factual edits should attribute to 'retriever'."""
    reward = TypedEditReward(mock_generator).score(base_draft, heavy_final)
    if reward.components["factual"] > 0:
        assert "factual" in reward.attribution
        assert reward.attribution["factual"] == "retriever"


def test_attribution_empty_for_identical_final(mock_generator, base_draft, identical_final):
    """No edits → attribution dict should be empty."""
    reward = TypedEditReward(mock_generator).score(base_draft, identical_final)
    assert reward.attribution == {}


# ---------------------------------------------------------------------------
# Reward field correctness
# ---------------------------------------------------------------------------

def test_reward_brief_id_matches(mock_generator, base_draft, light_final):
    reward = TypedEditReward(mock_generator).score(base_draft, light_final)
    assert reward.brief_id == base_draft.brief_id


def test_reward_draft_id_matches(mock_generator, base_draft, light_final):
    reward = TypedEditReward(mock_generator).score(base_draft, light_final)
    assert reward.draft_id == base_draft.id


def test_reward_method(mock_generator, base_draft, light_final):
    reward = TypedEditReward(mock_generator).score(base_draft, light_final)
    assert reward.method == "typed_edit_reward"


def test_reward_is_frozen_dataclass(mock_generator, base_draft, light_final):
    """Reward is a frozen dataclass — should raise on attribute assignment."""
    reward = TypedEditReward(mock_generator).score(base_draft, light_final)
    with pytest.raises((AttributeError, TypeError)):
        reward.value = 0.0  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Heuristic classifier unit tests
# ---------------------------------------------------------------------------

def test_heuristic_cosmetic_capitalisation():
    """Only capitalisation change → cosmetic."""
    result = _heuristic_classify("cvc trends", "CVC trends")
    assert result == "cosmetic"


def test_heuristic_cosmetic_word_order_same():
    """Exactly same words → cosmetic."""
    result = _heuristic_classify("The CVC grew.", "the CVC grew.")
    assert result == "cosmetic"


def test_heuristic_factual_digit_added():
    """Adding a number to a sentence → factual."""
    result = _heuristic_classify(
        "Corporate venture capital has grown rapidly.",
        "Corporate venture capital grew by 45% over the decade.",
    )
    assert result == "factual"


def test_heuristic_factual_number_changed():
    """Number changed → factual."""
    result = _heuristic_classify(
        "CVC programs number in the hundreds.",
        "CVC programs number in the 500s.",
    )
    assert result == "factual"


def test_heuristic_stylistic_minor_rewording():
    """Minor rewording with no new numbers/names → stylistic."""
    result = _heuristic_classify(
        "Silicon Valley leads global CVC investment.",
        "Silicon Valley is the global hub for CVC investment.",
    )
    assert result in {"stylistic", "structural"}  # either is acceptable


def test_heuristic_additive_via_split_sentences():
    """_split_sentences produces correct sentence list."""
    sents = _split_sentences(
        "First sentence. Second sentence! Third sentence?"
    )
    assert len(sents) == 3
    assert sents[0].startswith("First")
    assert sents[1].startswith("Second")
    assert sents[2].startswith("Third")


def test_heuristic_no_crash_on_empty():
    """Empty strings are handled without error."""
    result = _heuristic_classify("", "")
    assert result in {"cosmetic", "stylistic", "structural", "factual", "additive"}


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

def test_score_empty_draft_content(mock_generator):
    """score() handles drafts with empty content without raising."""
    draft = Draft(
        id=str(uuid.uuid4()),
        brief_id=str(uuid.uuid4()),
        content="",
        model="mock",
        claims=[],
        evidence=[],
    )
    final = Final(
        id=str(uuid.uuid4()),
        brief_id=draft.brief_id,
        draft_id=draft.id,
        content="Some new content was added entirely.",
        edited_by="human",
    )
    reward = TypedEditReward(mock_generator).score(draft, final)
    assert isinstance(reward, Reward)
    assert 0.0 <= reward.value <= 1.0
    assert isinstance(reward.components, dict)
    assert len(reward.components) == 5


def test_score_empty_final_content(mock_generator):
    """score() handles finals with empty content without raising."""
    draft = Draft(
        id=str(uuid.uuid4()),
        brief_id=str(uuid.uuid4()),
        content="Original content with multiple sentences. Second sentence here.",
        model="mock",
        claims=[],
        evidence=[],
    )
    final = Final(
        id=str(uuid.uuid4()),
        brief_id=draft.brief_id,
        draft_id=draft.id,
        content="",
        edited_by="human",
    )
    reward = TypedEditReward(mock_generator).score(draft, final)
    assert isinstance(reward, Reward)
    assert 0.0 <= reward.value <= 1.0
