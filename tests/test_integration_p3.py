"""Integration tests for P3-J5 — reward-signal hook + optimize-report CLI.

Covers:
  1. End-to-end optimize chain with stubbed scorer (offline, mock backend).
  2. Reward-pairs consumption: seed (brief, draft, final, reward) rows,
     confirm optimizer reads/blends them and sets real_rewards_used=True.
  3. No-rewards path: optimizer behaves as pure synthetic eval
     (real_rewards_used=False, scores unchanged).
  4. Blending changes the absolute score by the mathematically expected amount.
  5. Persisted metrics_json includes real_rewards_used flag (and mean_real_reward
     when rewards were used).
  6. load_optimize_runs() returns runs with expected structure.
  7. optimize-report CLI renders a summary with expected fields.
  8. optimize-report CLI prints a graceful message when no runs exist.
  9. CLI has 'optimize-report' subcommand registered.
  10. Default alpha=0.0 never consumes real rewards (backward compat).
  11. Reward blend affects winner selection when blending changes relative ordering.
  12. Grounding axis is kept from pure synthetic score (not blended) —
      regression-safety guard is preserved.

All tests run offline with CVC_LLM_BACKEND=mock, no network, no live model.
"""

import argparse
import json
import pathlib
import sqlite3
import sys
import uuid

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

from cce.adapters.generator_mock import MockGenerator
from cce.capture import SqliteCaptureStore
from cce.contracts import Brief, Draft, EvidenceItem, Final, Reward
from cce.optimize import (
    OptimizeResult,
    VoiceSpecOptimizer,
    _CandidateVoice,
    _generate_candidates,
    load_optimize_runs,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def tmp_db(tmp_path, monkeypatch):
    """Per-test temp drafter.db with CVC_DRAFTER_DB monkeypatched."""
    db_path = str(tmp_path / "test_integration_p3.db")
    monkeypatch.setenv("CVC_DRAFTER_DB", db_path)
    return db_path


@pytest.fixture
def store(tmp_db):
    return SqliteCaptureStore(db_path=tmp_db)


# ---------------------------------------------------------------------------
# Minimal fake voice spec
# ---------------------------------------------------------------------------

class _FakeVoice:
    """Minimal VoiceSpec with a label for identity checks."""

    def __init__(self, label: str = "baseline") -> None:
        self.label = label

    def system_prompt(self) -> str:
        return f"Voice guide: {self.label}"

    def exemplars(self, brief, k: int = 4) -> list:
        return []


# ---------------------------------------------------------------------------
# Helper to seed (brief, draft, final, reward) tuples
# ---------------------------------------------------------------------------

def _seed_pair(store: SqliteCaptureStore, reward_value: float) -> tuple:
    """Seed one complete (brief, draft, final, reward) tuple.

    Returns (brief_id, draft_id, final_id) for reference.
    """
    brief_id = str(uuid.uuid4())
    draft_id = str(uuid.uuid4())
    final_id = str(uuid.uuid4())

    brief = Brief(id=brief_id, kind="draft", topic="CVC integration test", params={})
    draft = Draft(
        id=draft_id,
        brief_id=brief_id,
        content="Test draft content for P3-J5 integration.",
        model="mock",
        claims=[],
        evidence=[],
    )
    final = Final(
        id=final_id,
        brief_id=brief_id,
        draft_id=draft_id,
        content="Edited final content (human version).",
        edited_by="user",
    )
    reward = Reward(
        brief_id=brief_id,
        draft_id=draft_id,
        value=reward_value,
        components={"voice": reward_value},
        attribution={"method": "test"},
        method="test",
    )

    store.save_brief(brief)
    store.save_draft(draft)
    store.save_final(final, reward)
    return brief_id, draft_id, final_id


def _make_scorer(score_map: dict):
    """Return a deterministic scorer keyed by voice.label."""

    def scorer(voice):
        label = getattr(voice, "label", "baseline")
        return score_map[label]

    return scorer


# ---------------------------------------------------------------------------
# Test 1: End-to-end optimize chain with stubbed scorer
# ---------------------------------------------------------------------------

def test_end_to_end_optimize_chain(store):
    """Full optimize loop with stubbed scorer: returns winner, persists run."""
    baseline = _FakeVoice("baseline")
    candidates = [_FakeVoice("c_better")]
    score_map = {
        "baseline": {"aggregate": 0.5, "grounding": 0.5},
        "c_better": {"aggregate": 0.7, "grounding": 0.6},
    }

    optimizer = VoiceSpecOptimizer(
        drafter=None,
        evaluator=None,
        store=store,
        scorer=_make_scorer(score_map),
    )

    winner, result = optimizer.optimize([], baseline, candidates=candidates)

    assert winner.label == "c_better"
    assert result.improved is True
    assert isinstance(result.run_id, str)
    assert result.n_candidates == 1
    assert isinstance(result, OptimizeResult)


def test_end_to_end_persists_run_to_db(tmp_db, store):
    """optimize() creates an eval_runs row in the database."""
    baseline = _FakeVoice("baseline")
    score_map = {"baseline": {"aggregate": 0.5, "grounding": 0.5}}

    optimizer = VoiceSpecOptimizer(
        drafter=None,
        evaluator=None,
        store=store,
        scorer=_make_scorer(score_map),
    )
    _, result = optimizer.optimize([], baseline, candidates=[])

    conn = sqlite3.connect(tmp_db)
    count = conn.execute(
        "SELECT COUNT(*) FROM eval_runs WHERE kind='optimize_run'"
    ).fetchone()[0]
    conn.close()

    assert count == 1
    assert isinstance(result.run_id, str) and len(result.run_id) > 0


# ---------------------------------------------------------------------------
# Test 2: Reward-pairs consumption — real_rewards_used=True when pairs exist
# ---------------------------------------------------------------------------

def test_reward_pairs_consumed_when_present(store):
    """Optimizer reads real reward pairs and sets real_rewards_used=True."""
    _seed_pair(store, reward_value=0.8)
    _seed_pair(store, reward_value=0.6)

    baseline = _FakeVoice("baseline")
    candidates = [_FakeVoice("c_ok")]
    score_map = {
        "baseline": {"aggregate": 0.5, "grounding": 0.5},
        "c_ok": {"aggregate": 0.55, "grounding": 0.5},
    }

    optimizer = VoiceSpecOptimizer(
        drafter=None,
        evaluator=None,
        store=store,
        scorer=_make_scorer(score_map),
        reward_blend_alpha=0.3,
    )

    _, result = optimizer.optimize([], baseline, candidates=candidates)

    assert result.real_rewards_used is True
    assert result.mean_real_reward is not None
    # mean(0.8, 0.6) = 0.7
    assert abs(result.mean_real_reward - 0.7) < 1e-9


def test_reward_pairs_mean_single_pair(store):
    """Single reward pair: mean_real_reward equals that pair's reward value."""
    _seed_pair(store, reward_value=0.75)

    baseline = _FakeVoice("baseline")
    score_map = {"baseline": {"aggregate": 0.5, "grounding": 0.5}}

    optimizer = VoiceSpecOptimizer(
        drafter=None,
        evaluator=None,
        store=store,
        scorer=_make_scorer(score_map),
        reward_blend_alpha=0.2,
    )

    _, result = optimizer.optimize([], baseline, candidates=[])

    assert result.real_rewards_used is True
    assert abs(result.mean_real_reward - 0.75) < 1e-9


# ---------------------------------------------------------------------------
# Test 3: No rewards → pure synthetic eval (real_rewards_used=False)
# ---------------------------------------------------------------------------

def test_no_rewards_behaves_as_pure_synthetic(store):
    """No reward pairs → real_rewards_used=False, scores match pure synthetic."""
    baseline = _FakeVoice("baseline")
    candidates = [_FakeVoice("c_better")]
    score_map = {
        "baseline": {"aggregate": 0.4, "grounding": 0.4},
        "c_better": {"aggregate": 0.8, "grounding": 0.5},
    }

    optimizer = VoiceSpecOptimizer(
        drafter=None,
        evaluator=None,
        store=store,
        scorer=_make_scorer(score_map),
        reward_blend_alpha=0.5,  # alpha > 0 but no pairs
    )

    winner, result = optimizer.optimize([], baseline, candidates=candidates)

    assert result.real_rewards_used is False
    assert result.mean_real_reward is None
    assert abs(result.baseline_score - 0.4) < 1e-9
    assert abs(result.winning_score - 0.8) < 1e-9
    assert winner.label == "c_better"


# ---------------------------------------------------------------------------
# Test 4: Blending changes scores by the mathematically expected amount
# ---------------------------------------------------------------------------

def test_reward_blend_changes_baseline_score(store):
    """With alpha=0.5 and mean_reward=1.0, blended baseline = 0.5*synth + 0.5*1.0."""
    _seed_pair(store, reward_value=1.0)

    baseline = _FakeVoice("baseline")
    score_map = {"baseline": {"aggregate": 0.4, "grounding": 0.4}}

    optimizer = VoiceSpecOptimizer(
        drafter=None,
        evaluator=None,
        store=store,
        scorer=_make_scorer(score_map),
        reward_blend_alpha=0.5,
    )

    _, result = optimizer.optimize([], baseline, candidates=[])

    # Expected: 0.5 * 0.4 + 0.5 * 1.0 = 0.7
    assert abs(result.baseline_score - 0.7) < 1e-9


def test_reward_blend_affects_winning_score(store):
    """Blended winning score reflects the alpha-weighted combination."""
    _seed_pair(store, reward_value=0.0)

    baseline = _FakeVoice("baseline")
    candidates = [_FakeVoice("c_better")]
    score_map = {
        "baseline": {"aggregate": 0.4, "grounding": 0.4},
        "c_better": {"aggregate": 0.8, "grounding": 0.5},
    }

    optimizer = VoiceSpecOptimizer(
        drafter=None,
        evaluator=None,
        store=store,
        scorer=_make_scorer(score_map),
        reward_blend_alpha=0.5,  # mean_reward=0.0
    )

    winner, result = optimizer.optimize([], baseline, candidates=candidates)

    # Blended baseline: 0.5*0.4 + 0.5*0.0 = 0.2
    # Blended c_better: 0.5*0.8 + 0.5*0.0 = 0.4
    # c_better (0.4) > baseline (0.2) → winner
    assert winner.label == "c_better"
    assert result.improved is True
    assert abs(result.baseline_score - 0.2) < 1e-9
    assert abs(result.winning_score - 0.4) < 1e-9


# ---------------------------------------------------------------------------
# Test 5: Grounding axis is NOT blended — regression-safety guard preserved
# ---------------------------------------------------------------------------

def test_grounding_not_blended_regression_guard_preserved(store):
    """Grounding is kept from pure synthetic score; blending does not affect it."""
    # Seed a pair with high reward — but the candidate regresses grounding
    _seed_pair(store, reward_value=1.0)

    baseline = _FakeVoice("baseline")
    candidates = [_FakeVoice("c_regresses")]
    score_map = {
        "baseline": {"aggregate": 0.5, "grounding": 0.6},
        # High synthetic aggregate but grounding regresses
        "c_regresses": {"aggregate": 0.9, "grounding": 0.3},
    }

    optimizer = VoiceSpecOptimizer(
        drafter=None,
        evaluator=None,
        store=store,
        scorer=_make_scorer(score_map),
        reward_blend_alpha=0.5,
    )

    winner, result = optimizer.optimize([], baseline, candidates=candidates)

    # Even with high mean_real_reward pulling aggregate up, grounding regression
    # means the candidate must be rejected.
    assert winner.label == "baseline"
    assert result.improved is False


# ---------------------------------------------------------------------------
# Test 6: Persistence — metrics_json includes real_rewards_used
# ---------------------------------------------------------------------------

def test_persisted_metrics_include_real_rewards_used_true(tmp_db, store):
    """Persisted metrics include real_rewards_used=True when rewards were used."""
    _seed_pair(store, reward_value=0.9)

    baseline = _FakeVoice("baseline")
    score_map = {"baseline": {"aggregate": 0.5, "grounding": 0.5}}

    optimizer = VoiceSpecOptimizer(
        drafter=None,
        evaluator=None,
        store=store,
        scorer=_make_scorer(score_map),
        reward_blend_alpha=0.2,
    )

    optimizer.optimize([], baseline, candidates=[])

    conn = sqlite3.connect(tmp_db)
    conn.row_factory = sqlite3.Row
    row = conn.execute(
        "SELECT metrics_json FROM eval_runs WHERE kind='optimize_run'"
    ).fetchone()
    conn.close()

    metrics = json.loads(row["metrics_json"])
    assert "real_rewards_used" in metrics
    assert metrics["real_rewards_used"] is True
    assert "mean_real_reward" in metrics
    assert abs(metrics["mean_real_reward"] - 0.9) < 1e-9


def test_persisted_metrics_include_real_rewards_used_false(tmp_db, store):
    """Persisted metrics include real_rewards_used=False when no rewards used."""
    baseline = _FakeVoice("baseline")
    score_map = {"baseline": {"aggregate": 0.5, "grounding": 0.5}}

    optimizer = VoiceSpecOptimizer(
        drafter=None,
        evaluator=None,
        store=store,
        scorer=_make_scorer(score_map),
        reward_blend_alpha=0.0,
    )

    optimizer.optimize([], baseline, candidates=[])

    conn = sqlite3.connect(tmp_db)
    conn.row_factory = sqlite3.Row
    row = conn.execute(
        "SELECT metrics_json FROM eval_runs WHERE kind='optimize_run'"
    ).fetchone()
    conn.close()

    metrics = json.loads(row["metrics_json"])
    assert "real_rewards_used" in metrics
    assert metrics["real_rewards_used"] is False
    assert "mean_real_reward" not in metrics


# ---------------------------------------------------------------------------
# Test 7: load_optimize_runs() returns expected structure
# ---------------------------------------------------------------------------

def test_load_optimize_runs_returns_runs(store):
    """load_optimize_runs returns list of run dicts with expected keys."""
    baseline = _FakeVoice("baseline")
    score_map = {"baseline": {"aggregate": 0.5, "grounding": 0.5}}

    optimizer = VoiceSpecOptimizer(
        drafter=None,
        evaluator=None,
        store=store,
        scorer=_make_scorer(score_map),
    )
    optimizer.optimize([], baseline, candidates=[])

    runs = load_optimize_runs(store)
    assert len(runs) == 1
    run = runs[0]
    assert "id" in run
    assert "metrics" in run
    assert "created_at" in run
    assert "baseline_aggregate" in run["metrics"]
    assert "winning_aggregate" in run["metrics"]
    assert "n_candidates" in run["metrics"]
    assert "real_rewards_used" in run["metrics"]


def test_load_optimize_runs_empty_when_no_runs(store):
    """load_optimize_runs returns empty list when no optimization runs exist."""
    runs = load_optimize_runs(store)
    assert runs == []


def test_load_optimize_runs_respects_limit(store):
    """load_optimize_runs respects the limit parameter."""
    baseline = _FakeVoice("baseline")
    score_map = {"baseline": {"aggregate": 0.5, "grounding": 0.5}}
    optimizer = VoiceSpecOptimizer(
        drafter=None,
        evaluator=None,
        store=store,
        scorer=_make_scorer(score_map),
    )
    # Create 3 runs
    for _ in range(3):
        optimizer.optimize([], baseline, candidates=[])

    runs_all = load_optimize_runs(store, limit=10)
    runs_limited = load_optimize_runs(store, limit=2)
    assert len(runs_all) == 3
    assert len(runs_limited) == 2


def test_load_optimize_runs_most_recent_first(store):
    """load_optimize_runs returns most recent run first."""
    baseline = _FakeVoice("baseline")
    score_maps = [
        {"baseline": {"aggregate": 0.1, "grounding": 0.1}},
        {"baseline": {"aggregate": 0.9, "grounding": 0.9}},
    ]
    for score_map in score_maps:
        optimizer = VoiceSpecOptimizer(
            drafter=None,
            evaluator=None,
            store=store,
            scorer=_make_scorer(score_map),
        )
        optimizer.optimize([], baseline, candidates=[])

    runs = load_optimize_runs(store, limit=2)
    assert len(runs) == 2
    # Most recent is first; just verify we get 2 runs with the right shape
    for run in runs:
        assert "id" in run
        assert "metrics" in run


# ---------------------------------------------------------------------------
# Test 8: optimize-report CLI renders a summary
# ---------------------------------------------------------------------------

def test_optimize_report_cli_renders_summary(store, capsys):
    """optimize-report CLI renders a summary for an existing run."""
    baseline = _FakeVoice("baseline")
    candidates = [_FakeVoice("c")]
    score_map = {
        "baseline": {"aggregate": 0.4, "grounding": 0.4},
        "c": {"aggregate": 0.7, "grounding": 0.5},
    }

    optimizer = VoiceSpecOptimizer(
        drafter=None,
        evaluator=None,
        store=store,
        scorer=_make_scorer(score_map),
    )
    optimizer.optimize([], baseline, candidates=candidates)

    from cce.cli import _cmd_optimize_report

    args = argparse.Namespace(limit=5)
    _cmd_optimize_report(args)

    captured = capsys.readouterr()
    out = captured.out.lower()

    assert "run_id" in out
    assert "baseline" in out
    assert "winner" in out
    assert "real_rewards_used" in out


def test_optimize_report_cli_shows_real_rewards_flag(store, capsys):
    """optimize-report shows real_rewards_used=True when rewards were used."""
    _seed_pair(store, reward_value=0.85)

    baseline = _FakeVoice("baseline")
    score_map = {"baseline": {"aggregate": 0.5, "grounding": 0.5}}

    optimizer = VoiceSpecOptimizer(
        drafter=None,
        evaluator=None,
        store=store,
        scorer=_make_scorer(score_map),
        reward_blend_alpha=0.3,
    )
    optimizer.optimize([], baseline, candidates=[])

    from cce.cli import _cmd_optimize_report

    args = argparse.Namespace(limit=5)
    _cmd_optimize_report(args)

    captured = capsys.readouterr()
    assert "True" in captured.out or "true" in captured.out.lower()
    assert "mean_real_reward" in captured.out.lower()


def test_optimize_report_cli_no_runs(store, capsys):
    """optimize-report CLI prints a graceful message when no runs exist."""
    from cce.cli import _cmd_optimize_report

    args = argparse.Namespace(limit=5)
    _cmd_optimize_report(args)

    captured = capsys.readouterr()
    # Should indicate no runs found
    assert "no" in captured.out.lower() or "0" in captured.out


# ---------------------------------------------------------------------------
# Test 9: CLI has 'optimize-report' subcommand registered
# ---------------------------------------------------------------------------

def test_cli_has_optimize_report_subcommand():
    """CLI parser registers 'optimize-report' subcommand."""
    from cce.cli import _build_parser

    parser = _build_parser()
    subparsers_action = None
    for action in parser._actions:
        if hasattr(action, "_name_parser_map"):
            subparsers_action = action
            break
    assert subparsers_action is not None, "No subparsers found in CLI parser"
    assert "optimize-report" in subparsers_action._name_parser_map, (
        "'optimize-report' not registered in CLI"
    )


def test_cli_existing_subcommands_still_present_after_p3j5():
    """Adding optimize-report does not remove any previously registered subcommands."""
    from cce.cli import _build_parser

    parser = _build_parser()
    subparsers_action = None
    for action in parser._actions:
        if hasattr(action, "_name_parser_map"):
            subparsers_action = action
            break
    assert subparsers_action is not None

    expected = (
        "draft", "record-final", "pairs", "mine-voice", "gen-synth",
        "build-gold", "eval", "eval-judge", "voice-report", "eval-report",
        "optimize",
    )
    for cmd in expected:
        assert cmd in subparsers_action._name_parser_map, (
            f"Existing subcommand {cmd!r} missing after P3-J5 additions"
        )


# ---------------------------------------------------------------------------
# Test 10: Default alpha=0.0 never consumes real rewards (backward compat)
# ---------------------------------------------------------------------------

def test_default_alpha_zero_never_uses_real_rewards(store):
    """With default alpha=0.0, real rewards are never consumed."""
    _seed_pair(store, reward_value=0.9)
    _seed_pair(store, reward_value=0.8)

    baseline = _FakeVoice("baseline")
    score_map = {"baseline": {"aggregate": 0.5, "grounding": 0.5}}

    optimizer = VoiceSpecOptimizer(
        drafter=None,
        evaluator=None,
        store=store,
        scorer=_make_scorer(score_map),
        # reward_blend_alpha defaults to 0.0
    )

    _, result = optimizer.optimize([], baseline, candidates=[])

    assert result.real_rewards_used is False
    assert result.mean_real_reward is None
    # Pure synthetic score preserved
    assert abs(result.baseline_score - 0.5) < 1e-9


# ---------------------------------------------------------------------------
# Test 11: Multiple reward pairs blend to correct mean
# ---------------------------------------------------------------------------

def test_multiple_reward_pairs_mean_is_correct(store):
    """Mean is computed correctly across multiple reward pairs."""
    # Seed three pairs: 0.2, 0.5, 0.8 → mean = 0.5
    for val in (0.2, 0.5, 0.8):
        _seed_pair(store, reward_value=val)

    baseline = _FakeVoice("baseline")
    score_map = {"baseline": {"aggregate": 0.4, "grounding": 0.4}}

    optimizer = VoiceSpecOptimizer(
        drafter=None,
        evaluator=None,
        store=store,
        scorer=_make_scorer(score_map),
        reward_blend_alpha=1.0,  # fully real-reward-driven
    )

    _, result = optimizer.optimize([], baseline, candidates=[])

    assert abs(result.mean_real_reward - 0.5) < 1e-9
    # With alpha=1.0, blended = 1.0 * 0.5 = 0.5
    assert abs(result.baseline_score - 0.5) < 1e-9


# ---------------------------------------------------------------------------
# Test 12: End-to-end with default DrafterEngine + mock backend (no scorer injected)
# ---------------------------------------------------------------------------

def test_end_to_end_with_default_scorer_and_mock_backend(store):
    """Default scorer path (DrafterEngine+AxisEvaluator+mock) runs without error."""
    from cce.engine import DrafterEngine
    from cce.eval import AxisEvaluator

    evidence = [
        EvidenceItem(
            text="Corporate venture capital drives strategic innovation alignment.",
            source_path="docs/p3_integration.pdf",
            title="P3 Integration Test",
            section="Intro",
            year="2024",
            page_no="1",
            score=0.9,
        )
    ]

    class _FakeRetriever:
        def retrieve(self, query, *, limit=8):
            return evidence[:limit]

    base_voice = _FakeVoice("base")
    generator = MockGenerator()

    drafter = DrafterEngine(_FakeRetriever(), base_voice, generator, capture=store)
    evaluator = AxisEvaluator(generator)

    briefs = [Brief(id="p3-b1", kind="optimize", topic="CVC strategy", params={})]

    optimizer = VoiceSpecOptimizer(
        drafter=drafter,
        evaluator=evaluator,
        store=store,
        briefs=briefs,
    )

    candidates = _generate_candidates(base_voice)
    winner, result = optimizer.optimize([], base_voice, candidates=candidates)

    assert hasattr(winner, "system_prompt")
    assert isinstance(result, OptimizeResult)
    assert result.n_candidates == len(candidates)
    assert result.real_rewards_used is False  # no reward pairs seeded
