"""Tests for P3-J2 — eval-freeze + thresholds + eval_report.

Covers:
  - freeze_gold persists a versioned gold set to the eval_gold table in drafter.db
  - load_frozen_gold round-trips all persisted items (label, axis, positive, negative)
  - eval_report shows positive items outscore their degraded negatives on the targeted axis
  - per-axis thresholds exist in cce.config and are floats in [0, 1]
  - thresholds are overridable via CVC_EVAL_*_MIN env vars (read fresh at call time)

All tests run offline with CVC_LLM_BACKEND=mock (no network, no live model).
"""

import sqlite3
import sys
import pathlib

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

import cce.config as cfg
from cce.adapters.generator_mock import MockGenerator
from cce.capture import SqliteCaptureStore
from cce.contracts import Exemplar
from cce.eval import (
    AxisEvaluator,
    build_gold,
    eval_report,
    freeze_gold,
    load_frozen_gold,
)


# ---------------------------------------------------------------------------
# Hand-crafted gold passages with known discrimination properties
# (same texts used by test_eval.py — grounded in documented behaviour)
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

# Voice-degraded: bland hedgy corporate-speak → low _score_voice (Jaccard vs real exemplar)
VOICE_DEGRADED = (
    "It may be the case that corporate venture capital has become somewhat important "
    "in recent times. There are perhaps various tensions that might exist between "
    "financial return and strategic value. It could be suggested that some programs "
    "may possibly perform better than others in certain circumstances."
)

# Insight-degraded: all hedge-mush → _score_insight = 0.0
INSIGHT_DEGRADED = (
    "There are considerations related to corporate venture capital. "
    "Various aspects might be relevant to investment strategy. "
    "It is possible that different approaches could have different outcomes "
    "depending on various factors and circumstances."
)


def _manual_gold() -> list[dict]:
    """Manually-constructed gold with known discrimination on voice + insight axes."""
    return [
        {
            "label": "positive",
            "axis": "",
            "positive": REAL_PASSAGE,
            "negative": None,
            "pair": None,
        },
        {
            "label": "negative",
            "axis": "voice",
            "positive": REAL_PASSAGE,
            "negative": VOICE_DEGRADED,
            "pair": None,
        },
        {
            "label": "negative",
            "axis": "insight",
            "positive": REAL_PASSAGE,
            "negative": INSIGHT_DEGRADED,
            "pair": None,
        },
    ]


def _synthetic_gold() -> list[dict]:
    """Gold built via build_gold() + MockGenerator (uses fallback passages)."""
    return build_gold(generator=MockGenerator())


class _FakeVoice:
    """Minimal VoiceSpec whose exemplar is the real passage."""

    def system_prompt(self) -> str:
        return "Write in the firm's house voice."

    def exemplars(self, brief, k: int = 5) -> list:
        return [Exemplar(text=REAL_PASSAGE, source_citation="Test | CVC | p.1")]


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def tmp_db(tmp_path, monkeypatch):
    """Per-test temp drafter.db — also monkeypatches CVC_DRAFTER_DB."""
    db_path = str(tmp_path / "test_drafter.db")
    monkeypatch.setenv("CVC_DRAFTER_DB", db_path)
    return db_path


@pytest.fixture
def store(tmp_db):
    return SqliteCaptureStore(db_path=tmp_db)


@pytest.fixture
def evaluator():
    return AxisEvaluator(MockGenerator())


@pytest.fixture
def voice():
    return _FakeVoice()


# ---------------------------------------------------------------------------
# freeze_gold — basic persistence
# ---------------------------------------------------------------------------

def test_freeze_gold_returns_string_version(store):
    """freeze_gold returns a non-empty string version tag."""
    version = freeze_gold(_manual_gold(), store)
    assert isinstance(version, str)
    assert len(version) > 0


def test_freeze_gold_accepts_explicit_version(store):
    """Explicit version is returned unchanged."""
    version = freeze_gold(_manual_gold(), store, version="v1-test")
    assert version == "v1-test"


def test_freeze_gold_creates_eval_gold_table(tmp_db, store):
    """eval_gold table is created in the same SQLite database as drafter.db."""
    freeze_gold(_manual_gold(), store)
    conn = sqlite3.connect(tmp_db)
    tables = {row[0] for row in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'"
    ).fetchall()}
    conn.close()
    assert "eval_gold" in tables


def test_freeze_gold_writes_all_rows(tmp_db, store):
    """All gold items are written to eval_gold."""
    gold = _manual_gold()
    freeze_gold(gold, store)
    conn = sqlite3.connect(tmp_db)
    count = conn.execute("SELECT COUNT(*) FROM eval_gold").fetchone()[0]
    conn.close()
    assert count == len(gold)


def test_freeze_gold_writes_synthetic_gold(tmp_db, store):
    """freeze_gold also works on build_gold() output."""
    gold = _synthetic_gold()
    freeze_gold(gold, store)
    conn = sqlite3.connect(tmp_db)
    count = conn.execute("SELECT COUNT(*) FROM eval_gold").fetchone()[0]
    conn.close()
    assert count == len(gold)


# ---------------------------------------------------------------------------
# load_frozen_gold — round-trip
# ---------------------------------------------------------------------------

def test_load_frozen_gold_returns_correct_count(store):
    """load_frozen_gold returns the same number of items that were frozen."""
    gold = _manual_gold()
    version = freeze_gold(gold, store)
    loaded = load_frozen_gold(store, version=version)
    assert len(loaded) == len(gold)


def test_load_frozen_gold_round_trips_labels(store):
    """label field round-trips correctly."""
    gold = _manual_gold()
    version = freeze_gold(gold, store)
    loaded = load_frozen_gold(store, version=version)
    assert sorted(item["label"] for item in loaded) == sorted(
        item["label"] for item in gold
    )


def test_load_frozen_gold_round_trips_axes(store):
    """axis field round-trips correctly."""
    gold = _manual_gold()
    version = freeze_gold(gold, store)
    loaded = load_frozen_gold(store, version=version)
    assert sorted(item["axis"] for item in loaded) == sorted(
        item["axis"] for item in gold
    )


def test_load_frozen_gold_round_trips_positive_texts(store):
    """positive text round-trips correctly for all items."""
    gold = _manual_gold()
    version = freeze_gold(gold, store)
    loaded = load_frozen_gold(store, version=version)
    assert sorted(item["positive"] for item in loaded) == sorted(
        item["positive"] for item in gold
    )


def test_load_frozen_gold_round_trips_negative_texts(store):
    """negative text round-trips correctly (including None)."""
    gold = _manual_gold()
    version = freeze_gold(gold, store)
    loaded = load_frozen_gold(store, version=version)
    orig = sorted(item["negative"] or "" for item in gold)
    loaded_neg = sorted(item["negative"] or "" for item in loaded)
    assert orig == loaded_neg


def test_load_frozen_gold_version_filters_correctly(store):
    """load_frozen_gold with version loads only that version's rows."""
    gold = _manual_gold()
    v1 = freeze_gold(gold, store, version="v1")
    freeze_gold(gold, store, version="v2")
    loaded_v1 = load_frozen_gold(store, version=v1)
    assert len(loaded_v1) == len(gold)


def test_load_frozen_gold_no_version_loads_all(store):
    """load_frozen_gold without version loads all rows across versions."""
    gold = _manual_gold()
    freeze_gold(gold, store, version="v1")
    freeze_gold(gold, store, version="v2")
    loaded_all = load_frozen_gold(store)
    assert len(loaded_all) == 2 * len(gold)


def test_load_frozen_gold_pair_is_none(store):
    """Loaded items always have pair=None (SyntheticPair is not persisted)."""
    version = freeze_gold(_manual_gold(), store)
    loaded = load_frozen_gold(store, version=version)
    for item in loaded:
        assert item["pair"] is None


def test_round_trip_with_synthetic_gold(store):
    """Freeze → load works on build_gold() (SyntheticGenerator-based) gold."""
    gold = _synthetic_gold()
    version = freeze_gold(gold, store)
    loaded = load_frozen_gold(store, version=version)
    assert len(loaded) == len(gold)
    # All positive texts should be the real passage texts (safe-asymmetry invariant)
    for item in loaded:
        assert isinstance(item["positive"], str)
        assert len(item["positive"]) > 0


# ---------------------------------------------------------------------------
# eval_report — discrimination
# ---------------------------------------------------------------------------

def test_eval_report_returns_dict(evaluator, voice):
    """eval_report returns a dict."""
    report = eval_report(_manual_gold(), evaluator, voice)
    assert isinstance(report, dict)


def test_eval_report_has_voice_key(evaluator, voice):
    """eval_report includes the voice axis when voice negatives are present."""
    report = eval_report(_manual_gold(), evaluator, voice)
    assert "voice" in report


def test_eval_report_has_insight_key(evaluator, voice):
    """eval_report includes the insight axis when insight negatives are present."""
    report = eval_report(_manual_gold(), evaluator, voice)
    assert "insight" in report


def test_eval_report_voice_positive_discrimination(evaluator, voice):
    """Real passage voice score > voice-degraded score (positive discrimination)."""
    report = eval_report(_manual_gold(), evaluator, voice)
    assert report["voice"] > 0, (
        f"Voice discrimination should be positive; got {report['voice']:.4f}"
    )


def test_eval_report_insight_positive_discrimination(evaluator, voice):
    """Real passage insight score > insight-degraded score (positive discrimination)."""
    report = eval_report(_manual_gold(), evaluator, voice)
    assert report["insight"] > 0, (
        f"Insight discrimination should be positive; got {report['insight']:.4f}"
    )


def test_eval_report_scores_are_floats(evaluator, voice):
    """All discrimination values are floats."""
    report = eval_report(_manual_gold(), evaluator, voice)
    for axis, val in report.items():
        assert isinstance(val, float), f"{axis} discrimination is not float: {type(val)}"


def test_eval_report_on_frozen_then_loaded_gold(store, evaluator, voice):
    """Freeze → load → eval_report shows positive discrimination end-to-end."""
    version = freeze_gold(_manual_gold(), store)
    loaded = load_frozen_gold(store, version=version)
    report = eval_report(loaded, evaluator, voice)

    assert "voice" in report
    assert report["voice"] > 0, (
        f"After freeze/load round-trip, voice discrimination should be positive "
        f"(got {report['voice']:.4f})"
    )
    assert "insight" in report
    assert report["insight"] > 0, (
        f"After freeze/load round-trip, insight discrimination should be positive "
        f"(got {report['insight']:.4f})"
    )


def test_eval_report_empty_gold_returns_empty_dict(evaluator, voice):
    """eval_report on an empty gold list returns an empty dict, no crash."""
    report = eval_report([], evaluator, voice)
    assert report == {}


def test_eval_report_positives_only_returns_empty_dict(evaluator, voice):
    """Gold with only positive items (no negatives) returns an empty dict."""
    pos_only = [item for item in _manual_gold() if item["label"] == "positive"]
    report = eval_report(pos_only, evaluator, voice)
    assert report == {}


def test_eval_report_voice_discrimination_on_synthetic_gold(store, evaluator, voice):
    """With MockGenerator negatives, positives outscore hash-negatives on voice axis."""
    # MockGenerator.degrade() produces a hash string with no vocabulary overlap with
    # the real passage, so the real passage always wins on Jaccard-based voice score.
    gold = _synthetic_gold()
    version = freeze_gold(gold, store)
    loaded = load_frozen_gold(store, version=version)
    report = eval_report(loaded, evaluator, voice)

    # voice negatives from MockGenerator are hash strings — voice discrimination > 0
    assert "voice" in report
    assert report["voice"] > 0, (
        f"Voice discrimination on synthetic (mock) gold should be positive; "
        f"got {report['voice']:.4f}"
    )


# ---------------------------------------------------------------------------
# Threshold tests
# ---------------------------------------------------------------------------

def test_get_thresholds_returns_dict():
    """cfg.get_thresholds() returns a dict."""
    thresholds = cfg.get_thresholds()
    assert isinstance(thresholds, dict)


def test_get_thresholds_has_all_five_axes():
    """Thresholds dict contains all 5 AxisEvaluator axes."""
    thresholds = cfg.get_thresholds()
    for axis in ("grounding", "relevance", "voice", "insight", "coherence"):
        assert axis in thresholds, f"Missing threshold for axis: {axis}"


def test_get_thresholds_values_are_floats():
    """All threshold values are Python floats."""
    thresholds = cfg.get_thresholds()
    for axis, val in thresholds.items():
        assert isinstance(val, float), f"{axis} threshold is {type(val)}, expected float"


def test_get_thresholds_defaults_in_range():
    """Default thresholds are in [0, 1]."""
    thresholds = cfg.get_thresholds()
    for axis, val in thresholds.items():
        assert 0.0 <= val <= 1.0, f"{axis} default threshold {val} is out of [0, 1]"


def test_module_level_threshold_constants_exist():
    """Module-level threshold constants are present in cce.config."""
    assert hasattr(cfg, "EVAL_GROUNDING_MIN")
    assert hasattr(cfg, "EVAL_RELEVANCE_MIN")
    assert hasattr(cfg, "EVAL_VOICE_MIN")
    assert hasattr(cfg, "EVAL_INSIGHT_MIN")
    assert hasattr(cfg, "EVAL_COHERENCE_MIN")


def test_threshold_env_override_insight(monkeypatch):
    """CVC_EVAL_INSIGHT_MIN env var overrides the insight threshold at call time."""
    monkeypatch.setenv("CVC_EVAL_INSIGHT_MIN", "0.75")
    thresholds = cfg.get_thresholds()
    assert thresholds["insight"] == pytest.approx(0.75), (
        f"Expected insight=0.75 after env override, got {thresholds['insight']}"
    )


def test_threshold_env_override_grounding(monkeypatch):
    """CVC_EVAL_GROUNDING_MIN env var overrides the grounding threshold at call time."""
    monkeypatch.setenv("CVC_EVAL_GROUNDING_MIN", "0.60")
    thresholds = cfg.get_thresholds()
    assert thresholds["grounding"] == pytest.approx(0.60)


def test_threshold_env_override_voice(monkeypatch):
    """CVC_EVAL_VOICE_MIN env var overrides the voice threshold at call time."""
    monkeypatch.setenv("CVC_EVAL_VOICE_MIN", "0.80")
    thresholds = cfg.get_thresholds()
    assert thresholds["voice"] == pytest.approx(0.80)


def test_threshold_env_override_relevance(monkeypatch):
    """CVC_EVAL_RELEVANCE_MIN env var overrides the relevance threshold at call time."""
    monkeypatch.setenv("CVC_EVAL_RELEVANCE_MIN", "0.45")
    thresholds = cfg.get_thresholds()
    assert thresholds["relevance"] == pytest.approx(0.45)


def test_threshold_env_override_coherence(monkeypatch):
    """CVC_EVAL_COHERENCE_MIN env var overrides the coherence threshold at call time."""
    monkeypatch.setenv("CVC_EVAL_COHERENCE_MIN", "0.55")
    thresholds = cfg.get_thresholds()
    assert thresholds["coherence"] == pytest.approx(0.55)


def test_threshold_override_does_not_affect_other_axes(monkeypatch):
    """Overriding one axis threshold does not change others."""
    monkeypatch.setenv("CVC_EVAL_INSIGHT_MIN", "0.99")
    thresholds = cfg.get_thresholds()
    # Other axes should remain at their defaults (0.3)
    for axis in ("grounding", "relevance", "voice", "coherence"):
        assert thresholds[axis] == pytest.approx(0.3), (
            f"{axis} threshold changed unexpectedly: {thresholds[axis]}"
        )
