"""Tests for P3-J3 — VoiceSpecOptimizer.

Covers:
  - With a deterministic stub scorer, optimizer selects the higher-scoring candidate.
  - Optimizer NEVER accepts a candidate that regresses the grounding axis.
  - An optimization run is persisted to eval_runs (kind='optimize_run') and is
    re-readable with the expected structure.
  - CLI subcommands 'optimize', 'voice-report', and 'eval-report' are registered.
  - _generate_candidates produces the expected both-axes grid.
  - Default scorer path: DrafterEngine + AxisEvaluator integration (mock backend).

All tests run offline with CVC_LLM_BACKEND=mock, no network, no live model.
"""

import json
import pathlib
import sqlite3
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

from cce.adapters.generator_mock import MockGenerator
from cce.capture import SqliteCaptureStore
from cce.contracts import Brief, EvidenceItem, Exemplar
from cce.optimize import (
    OptimizeResult,
    VoiceSpecOptimizer,
    _CandidateVoice,
    _generate_candidates,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def tmp_db(tmp_path, monkeypatch):
    """Per-test temp drafter.db with CVC_DRAFTER_DB monkeypatched."""
    db_path = str(tmp_path / "test_optimize.db")
    monkeypatch.setenv("CVC_DRAFTER_DB", db_path)
    return db_path


@pytest.fixture
def store(tmp_db):
    return SqliteCaptureStore(db_path=tmp_db)


# ---------------------------------------------------------------------------
# Minimal VoiceSpec for testing
# ---------------------------------------------------------------------------

class _FakeVoice:
    """Minimal VoiceSpec with a label for identity in stub scorers."""

    def __init__(self, label: str = "baseline") -> None:
        self.label = label

    def system_prompt(self) -> str:
        return f"Voice guide for: {self.label}"

    def exemplars(self, brief, k: int = 4) -> list:
        return []


# ---------------------------------------------------------------------------
# Stub scorer helpers
# ---------------------------------------------------------------------------

def _make_scorer(score_map: dict):
    """Return a scorer callable that looks up scores by voice.label."""

    def scorer(voice):
        label = getattr(voice, "label", "baseline")
        return score_map[label]

    return scorer


# ---------------------------------------------------------------------------
# Tests: candidate selection — selects highest scorer
# ---------------------------------------------------------------------------

def test_optimizer_selects_higher_scoring_candidate(store):
    """Optimizer returns the candidate with the highest aggregate score."""
    baseline = _FakeVoice("baseline")
    candidates = [
        _FakeVoice("candidate_low"),
        _FakeVoice("candidate_high"),
    ]
    score_map = {
        "baseline": {"aggregate": 0.5, "grounding": 0.5},
        "candidate_low": {"aggregate": 0.6, "grounding": 0.5},
        "candidate_high": {"aggregate": 0.8, "grounding": 0.6},
    }

    optimizer = VoiceSpecOptimizer(
        drafter=None,
        evaluator=None,
        store=store,
        scorer=_make_scorer(score_map),
    )

    winner, result = optimizer.optimize([], baseline, candidates=candidates)
    assert winner.label == "candidate_high"


def test_optimizer_returns_best_of_multiple_improving_candidates(store):
    """When multiple candidates improve over baseline, the absolute best is chosen."""
    baseline = _FakeVoice("baseline")
    candidates = [
        _FakeVoice("c_ok"),
        _FakeVoice("c_better"),
        _FakeVoice("c_best"),
    ]
    score_map = {
        "baseline": {"aggregate": 0.4, "grounding": 0.4},
        "c_ok": {"aggregate": 0.5, "grounding": 0.5},
        "c_better": {"aggregate": 0.65, "grounding": 0.5},
        "c_best": {"aggregate": 0.75, "grounding": 0.6},
    }

    optimizer = VoiceSpecOptimizer(
        drafter=None,
        evaluator=None,
        store=store,
        scorer=_make_scorer(score_map),
    )

    winner, result = optimizer.optimize([], baseline, candidates=candidates)
    assert winner.label == "c_best"


def test_optimizer_returns_baseline_when_no_candidate_improves(store):
    """Returns baseline when no candidate beats it."""
    baseline = _FakeVoice("baseline")
    candidates = [
        _FakeVoice("c_worse"),
        _FakeVoice("c_equal"),
    ]
    score_map = {
        "baseline": {"aggregate": 0.8, "grounding": 0.5},
        "c_worse": {"aggregate": 0.6, "grounding": 0.5},
        "c_equal": {"aggregate": 0.8, "grounding": 0.5},  # equal, not strictly better
    }

    optimizer = VoiceSpecOptimizer(
        drafter=None,
        evaluator=None,
        store=store,
        scorer=_make_scorer(score_map),
    )

    winner, result = optimizer.optimize([], baseline, candidates=candidates)
    assert winner.label == "baseline"


def test_optimizer_returns_baseline_when_no_candidates(store):
    """With an empty candidate list, returns baseline."""
    baseline = _FakeVoice("baseline")
    score_map = {"baseline": {"aggregate": 0.5, "grounding": 0.5}}

    optimizer = VoiceSpecOptimizer(
        drafter=None,
        evaluator=None,
        store=store,
        scorer=_make_scorer(score_map),
    )

    winner, result = optimizer.optimize([], baseline, candidates=[])
    assert winner.label == "baseline"


# ---------------------------------------------------------------------------
# Tests: grounding regression safety — NEVER accept grounding regression
# ---------------------------------------------------------------------------

def test_optimizer_never_accepts_grounding_regression(store):
    """A candidate with better aggregate but lower grounding is NEVER selected."""
    baseline = _FakeVoice("baseline")
    candidates = [
        _FakeVoice("c_regresses"),   # high aggregate, but grounding drops
        _FakeVoice("c_safe"),        # moderate aggregate, grounding maintained
    ]
    score_map = {
        "baseline": {"aggregate": 0.5, "grounding": 0.6},
        "c_regresses": {"aggregate": 0.9, "grounding": 0.3},  # grounding regression!
        "c_safe": {"aggregate": 0.7, "grounding": 0.6},       # safe
    }

    optimizer = VoiceSpecOptimizer(
        drafter=None,
        evaluator=None,
        store=store,
        scorer=_make_scorer(score_map),
    )

    winner, result = optimizer.optimize([], baseline, candidates=candidates)
    assert winner.label != "c_regresses", (
        "Optimizer must NOT select a candidate that regresses grounding"
    )
    assert winner.label == "c_safe"


def test_optimizer_rejects_all_grounding_regressions_falls_back_to_baseline(store):
    """Returns baseline when ALL candidates regress grounding."""
    baseline = _FakeVoice("baseline")
    candidates = [
        _FakeVoice("c_a"),
        _FakeVoice("c_b"),
    ]
    score_map = {
        "baseline": {"aggregate": 0.5, "grounding": 0.6},
        "c_a": {"aggregate": 0.8, "grounding": 0.4},   # grounding regression
        "c_b": {"aggregate": 0.9, "grounding": 0.2},   # grounding regression
    }

    optimizer = VoiceSpecOptimizer(
        drafter=None,
        evaluator=None,
        store=store,
        scorer=_make_scorer(score_map),
    )

    winner, result = optimizer.optimize([], baseline, candidates=candidates)
    assert winner.label == "baseline"
    assert result.improved is False


def test_optimizer_grounding_equal_to_baseline_is_accepted(store):
    """A candidate with grounding exactly equal to baseline is accepted."""
    baseline = _FakeVoice("baseline")
    candidates = [_FakeVoice("c_equal_grounding")]
    score_map = {
        "baseline": {"aggregate": 0.5, "grounding": 0.5},
        "c_equal_grounding": {"aggregate": 0.7, "grounding": 0.5},  # equal grounding
    }

    optimizer = VoiceSpecOptimizer(
        drafter=None,
        evaluator=None,
        store=store,
        scorer=_make_scorer(score_map),
    )

    winner, result = optimizer.optimize([], baseline, candidates=candidates)
    assert winner.label == "c_equal_grounding"


def test_optimizer_grounding_just_below_baseline_is_rejected(store):
    """A candidate with grounding even slightly below baseline is rejected."""
    baseline = _FakeVoice("baseline")
    candidates = [_FakeVoice("c_tiny_regression")]
    score_map = {
        "baseline": {"aggregate": 0.5, "grounding": 0.5},
        "c_tiny_regression": {"aggregate": 0.9, "grounding": 0.499},  # just below
    }

    optimizer = VoiceSpecOptimizer(
        drafter=None,
        evaluator=None,
        store=store,
        scorer=_make_scorer(score_map),
    )

    winner, result = optimizer.optimize([], baseline, candidates=candidates)
    assert winner.label == "baseline"


# ---------------------------------------------------------------------------
# Tests: persistence
# ---------------------------------------------------------------------------

def test_optimizer_persists_optimize_run_row(tmp_db, store):
    """optimize() creates exactly one 'optimize_run' row in eval_runs."""
    baseline = _FakeVoice("baseline")
    candidates = [_FakeVoice("c")]
    score_map = {
        "baseline": {"aggregate": 0.5, "grounding": 0.5},
        "c": {"aggregate": 0.6, "grounding": 0.5},
    }

    optimizer = VoiceSpecOptimizer(
        drafter=None,
        evaluator=None,
        store=store,
        scorer=_make_scorer(score_map),
    )

    _, result = optimizer.optimize([], baseline, candidates=candidates)

    conn = sqlite3.connect(tmp_db)
    rows = conn.execute(
        "SELECT * FROM eval_runs WHERE kind='optimize_run'"
    ).fetchall()
    conn.close()

    assert len(rows) == 1


def test_optimizer_run_has_expected_metrics_structure(tmp_db, store):
    """Persisted run metrics_json has required keys."""
    baseline = _FakeVoice("baseline")
    candidates = [_FakeVoice("c1"), _FakeVoice("c2")]
    score_map = {
        "baseline": {"aggregate": 0.5, "grounding": 0.5},
        "c1": {"aggregate": 0.6, "grounding": 0.5},
        "c2": {"aggregate": 0.7, "grounding": 0.6},
    }

    optimizer = VoiceSpecOptimizer(
        drafter=None,
        evaluator=None,
        store=store,
        scorer=_make_scorer(score_map),
    )

    _, result = optimizer.optimize([], baseline, candidates=candidates)

    conn = sqlite3.connect(tmp_db)
    conn.row_factory = sqlite3.Row
    row = conn.execute(
        "SELECT * FROM eval_runs WHERE kind='optimize_run'"
    ).fetchone()
    conn.close()

    metrics = json.loads(row["metrics_json"])
    assert "baseline_aggregate" in metrics
    assert "winning_aggregate" in metrics
    assert "n_candidates" in metrics
    assert "candidates" in metrics


def test_optimizer_run_winning_aggregate_correct(tmp_db, store):
    """Persisted winning_aggregate matches the actual best candidate."""
    baseline = _FakeVoice("baseline")
    candidates = [_FakeVoice("c_best")]
    score_map = {
        "baseline": {"aggregate": 0.4, "grounding": 0.4},
        "c_best": {"aggregate": 0.75, "grounding": 0.5},
    }

    optimizer = VoiceSpecOptimizer(
        drafter=None,
        evaluator=None,
        store=store,
        scorer=_make_scorer(score_map),
    )

    _, result = optimizer.optimize([], baseline, candidates=candidates)

    conn = sqlite3.connect(tmp_db)
    conn.row_factory = sqlite3.Row
    row = conn.execute(
        "SELECT metrics_json FROM eval_runs WHERE kind='optimize_run'"
    ).fetchone()
    conn.close()

    metrics = json.loads(row["metrics_json"])
    assert abs(metrics["winning_aggregate"] - 0.75) < 1e-9
    assert abs(metrics["baseline_aggregate"] - 0.4) < 1e-9


def test_optimizer_persists_n_candidates_correctly(tmp_db, store):
    """Persisted n_candidates matches the number of evaluated candidates."""
    baseline = _FakeVoice("baseline")
    n = 4
    candidates = [_FakeVoice(f"c{i}") for i in range(n)]
    base_score = {"aggregate": 0.5, "grounding": 0.5}
    score_map = {"baseline": base_score}
    for i in range(n):
        score_map[f"c{i}"] = {"aggregate": 0.4, "grounding": 0.5}

    optimizer = VoiceSpecOptimizer(
        drafter=None,
        evaluator=None,
        store=store,
        scorer=_make_scorer(score_map),
    )

    _, result = optimizer.optimize([], baseline, candidates=candidates)
    assert result.n_candidates == n

    conn = sqlite3.connect(tmp_db)
    conn.row_factory = sqlite3.Row
    row = conn.execute(
        "SELECT metrics_json FROM eval_runs WHERE kind='optimize_run'"
    ).fetchone()
    conn.close()

    metrics = json.loads(row["metrics_json"])
    assert metrics["n_candidates"] == n
    assert len(metrics["candidates"]) == n


def test_optimizer_run_id_in_result(tmp_db, store):
    """OptimizeResult.run_id matches the persisted eval_runs row id."""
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
    conn.row_factory = sqlite3.Row
    row = conn.execute(
        "SELECT id FROM eval_runs WHERE kind='optimize_run'"
    ).fetchone()
    conn.close()

    assert result.run_id == row["id"]


def test_multiple_runs_each_get_own_row(tmp_db, store):
    """Running optimize() twice persists two separate rows."""
    baseline = _FakeVoice("baseline")
    score_map = {"baseline": {"aggregate": 0.5, "grounding": 0.5}}

    optimizer = VoiceSpecOptimizer(
        drafter=None,
        evaluator=None,
        store=store,
        scorer=_make_scorer(score_map),
    )

    optimizer.optimize([], baseline, candidates=[])
    optimizer.optimize([], baseline, candidates=[])

    conn = sqlite3.connect(tmp_db)
    count = conn.execute(
        "SELECT COUNT(*) FROM eval_runs WHERE kind='optimize_run'"
    ).fetchone()[0]
    conn.close()

    assert count == 2


# ---------------------------------------------------------------------------
# Tests: OptimizeResult properties
# ---------------------------------------------------------------------------

def test_optimize_result_improved_true_when_winner_beats_baseline(store):
    """OptimizeResult.improved is True when winning score > baseline score."""
    baseline = _FakeVoice("baseline")
    candidates = [_FakeVoice("c_better")]
    score_map = {
        "baseline": {"aggregate": 0.5, "grounding": 0.5},
        "c_better": {"aggregate": 0.7, "grounding": 0.5},
    }

    optimizer = VoiceSpecOptimizer(
        drafter=None,
        evaluator=None,
        store=store,
        scorer=_make_scorer(score_map),
    )

    _, result = optimizer.optimize([], baseline, candidates=candidates)
    assert result.improved is True


def test_optimize_result_improved_false_when_no_improvement(store):
    """OptimizeResult.improved is False when baseline is returned."""
    baseline = _FakeVoice("baseline")
    candidates = [_FakeVoice("c_worse")]
    score_map = {
        "baseline": {"aggregate": 0.7, "grounding": 0.5},
        "c_worse": {"aggregate": 0.5, "grounding": 0.5},
    }

    optimizer = VoiceSpecOptimizer(
        drafter=None,
        evaluator=None,
        store=store,
        scorer=_make_scorer(score_map),
    )

    _, result = optimizer.optimize([], baseline, candidates=candidates)
    assert result.improved is False


# ---------------------------------------------------------------------------
# Tests: _generate_candidates grid
# ---------------------------------------------------------------------------

def test_generate_candidates_returns_correct_grid_size():
    """Default grid: len(exemplar_counts) * len(guide_framings) candidates."""
    from cce.optimize import _DEFAULT_EXEMPLAR_COUNTS, _DEFAULT_GUIDE_FRAMINGS
    base = _FakeVoice("base")
    candidates = _generate_candidates(base)
    expected = len(_DEFAULT_EXEMPLAR_COUNTS) * len(_DEFAULT_GUIDE_FRAMINGS)
    assert len(candidates) == expected


def test_generate_candidates_all_are_candidate_voice_instances():
    """All returned candidates are _CandidateVoice instances."""
    base = _FakeVoice("base")
    candidates = _generate_candidates(base)
    for c in candidates:
        assert isinstance(c, _CandidateVoice)


def test_generate_candidates_have_labels():
    """All generated candidates have non-empty labels."""
    base = _FakeVoice("base")
    candidates = _generate_candidates(base)
    for c in candidates:
        assert c.label, f"Candidate missing label: {c!r}"


def test_generate_candidates_respects_custom_counts():
    """Custom exemplar_counts overrides the default grid."""
    base = _FakeVoice("base")
    candidates = _generate_candidates(base, exemplar_counts=(2, 10))
    assert len(candidates) == 2 * 2  # 2 counts × 2 default framings


def test_candidate_voice_system_prompt_includes_prefix():
    """_CandidateVoice system_prompt prepends the framing prefix."""
    base = _FakeVoice("base")
    cv = _CandidateVoice(base, exemplar_k=5, guide_prefix="Be concise.", label="test")
    prompt = cv.system_prompt()
    assert "Be concise." in prompt


def test_candidate_voice_exemplars_capped_at_k():
    """_CandidateVoice.exemplars() caps the count at exemplar_k."""

    class _RichVoice:
        """Returns k exemplars regardless of k (simulates a large pool)."""

        def system_prompt(self):
            return "guide"

        def exemplars(self, brief, k: int = 4) -> list:
            return [Exemplar(text=f"ex{i}", source_citation="C") for i in range(k)]

    base = _RichVoice()
    cv = _CandidateVoice(base, exemplar_k=3, guide_prefix="")
    brief = Brief(id="x", kind="test", topic="t", params={})
    exs = cv.exemplars(brief, k=10)  # request 10 but cap at 3
    assert len(exs) <= 3


# ---------------------------------------------------------------------------
# Tests: default scorer integration (mock backend, real DrafterEngine)
# ---------------------------------------------------------------------------

class _FakeRetriever:
    """Fixed retriever for testing default scorer path."""

    def __init__(self, items: list[EvidenceItem]) -> None:
        self._items = items

    def retrieve(self, query: str, *, limit: int = 8) -> list[EvidenceItem]:
        return list(self._items[:limit])


def test_default_scorer_runs_with_mock_backend(store):
    """Default scorer works end-to-end with MockGenerator + FakeRetriever."""
    from cce.engine import DrafterEngine
    from cce.eval import AxisEvaluator

    evidence = [
        EvidenceItem(
            text="Corporate venture capital enables innovation.",
            source_path="docs/cvc.pdf",
            title="CVC Guide",
            section="Intro",
            year="2024",
            page_no="1",
            score=0.9,
        )
    ]
    retriever = _FakeRetriever(evidence)
    voice = _FakeVoice("base")
    generator = MockGenerator()

    drafter = DrafterEngine(retriever, voice, generator, capture=store)
    evaluator = AxisEvaluator(generator)

    briefs = [
        Brief(id="b1", kind="optimize", topic="CVC strategy", params={})
    ]

    optimizer = VoiceSpecOptimizer(
        drafter=drafter,
        evaluator=evaluator,
        store=store,
        briefs=briefs,
    )

    result_dict = optimizer.score_voice(voice)
    assert "aggregate" in result_dict
    assert "grounding" in result_dict
    assert 0.0 <= result_dict["aggregate"] <= 1.0
    assert 0.0 <= result_dict["grounding"] <= 1.0


def test_default_scorer_optimize_selects_winner(store):
    """optimize() with default scorer + mock backend selects a winner and persists run."""
    from cce.engine import DrafterEngine
    from cce.eval import AxisEvaluator

    evidence = [
        EvidenceItem(
            text="CVC portfolio construction focuses on strategic alignment.",
            source_path="docs/p.pdf",
            title="Portfolio",
            section="Strategy",
            year="2023",
            page_no="5",
            score=0.85,
        )
    ]
    retriever = _FakeRetriever(evidence)
    generator = MockGenerator()
    base_voice = _FakeVoice("base")
    drafter = DrafterEngine(retriever, base_voice, generator, capture=store)
    evaluator = AxisEvaluator(generator)

    briefs = [
        Brief(id="opt-b1", kind="optimize", topic="CVC strategy", params={})
    ]

    optimizer = VoiceSpecOptimizer(
        drafter=drafter,
        evaluator=evaluator,
        store=store,
        briefs=briefs,
    )

    candidates = _generate_candidates(base_voice)
    winner, result = optimizer.optimize([], base_voice, candidates=candidates)

    # The winner must be a valid voice spec (has system_prompt)
    assert hasattr(winner, "system_prompt")
    assert isinstance(result, OptimizeResult)
    assert isinstance(result.run_id, str)
    assert result.n_candidates == len(candidates)


# ---------------------------------------------------------------------------
# Tests: CLI subcommand registration
# ---------------------------------------------------------------------------

def test_cli_has_optimize_subcommand():
    """CLI parser registers 'optimize' subcommand."""
    from cce.cli import _build_parser
    parser = _build_parser()
    # Access subparsers choices to verify the subcommand is registered.
    subparsers_action = None
    for action in parser._actions:
        if hasattr(action, "_name_parser_map"):
            subparsers_action = action
            break
    assert subparsers_action is not None, "No subparsers found in CLI parser"
    assert "optimize" in subparsers_action._name_parser_map


def test_cli_has_voice_report_subcommand():
    """CLI parser registers 'voice-report' subcommand."""
    from cce.cli import _build_parser
    parser = _build_parser()
    subparsers_action = None
    for action in parser._actions:
        if hasattr(action, "_name_parser_map"):
            subparsers_action = action
            break
    assert subparsers_action is not None
    assert "voice-report" in subparsers_action._name_parser_map


def test_cli_has_eval_report_subcommand():
    """CLI parser registers 'eval-report' subcommand."""
    from cce.cli import _build_parser
    parser = _build_parser()
    subparsers_action = None
    for action in parser._actions:
        if hasattr(action, "_name_parser_map"):
            subparsers_action = action
            break
    assert subparsers_action is not None
    assert "eval-report" in subparsers_action._name_parser_map


def test_cli_existing_subcommands_still_present():
    """Adding new subcommands does not remove existing ones."""
    from cce.cli import _build_parser
    parser = _build_parser()
    subparsers_action = None
    for action in parser._actions:
        if hasattr(action, "_name_parser_map"):
            subparsers_action = action
            break
    assert subparsers_action is not None
    for cmd in ("draft", "pairs", "mine-voice", "build-gold", "eval", "eval-judge"):
        assert cmd in subparsers_action._name_parser_map, (
            f"Existing subcommand {cmd!r} is missing after CLI additions"
        )
