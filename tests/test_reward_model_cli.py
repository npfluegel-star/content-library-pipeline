"""tests/test_reward_model_cli.py — Cycle C1 reward-model CLI subcommand tests.

Covers the three subcommands added in Cycle C1 (rm-j2-integration):
  train-reward-model
  reward-model-status
  reward-model-predict

And verifies that the VoiceSpecOptimizer still runs unchanged when no trained
model file exists.

All tests run offline (CVC_LLM_BACKEND=mock).  CVC_DRAFTER_DB is monkeypatched
to a per-test tmp DB.  CVC_REWARD_MODEL_PATH is monkeypatched to a tmp path.
Synthetic (draft, reward) rows are injected directly via SqliteCaptureStore so
no real corpus or live model is required.
"""

import pathlib
import sys
import uuid

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

from cce.cli import main


# ---------------------------------------------------------------------------
# Synthetic labeled dataset — replicates signal from test_reward_model.py
# ---------------------------------------------------------------------------

# CVC-term-rich texts → HIGH reward values.
_HIGH_TEXTS = [
    "Strategic value through portfolio construction is core to our CVC mandate. All-weather resilience differentiates our program from traditional VC.",
    "Our portfolio companies benefit from direct access to corporate distribution networks and domain expertise unavailable in financial VC.",
    "All-weather CVC programs maintain conviction through market cycles, deploying capital when strategic alignment is highest.",
    "Portfolio construction in CVC differs fundamentally from traditional VC in alignment, time horizon, and co-development value.",
    "Strategic value creation requires patient capital and conviction that corporate resources compound investment returns.",
    "The fund mandate prioritizes strategic value over pure financial returns, aligning portfolio construction with parent goals.",
    "All-weather resilience is built through portfolio diversification anchored to strategic themes, not market momentum.",
    "CVC programs that endure define their mandate clearly: strategic value first, with financial returns as a natural consequence.",
    "Portfolio companies gain access to procurement channels, talent networks, and domain credibility unavailable to pure financial VC.",
    "Strategic conviction in an all-weather CVC program means holding portfolio positions through short-term market dislocations.",
    "Mandate alignment between the CVC arm and corporate parent is the single greatest predictor of portfolio performance.",
    "CVC strategic value is realized at the intersection of innovation scouting and corporate integration capacity.",
    "All-weather programs distinguish themselves by deploying through downturns, capturing strategic value at compressed valuations.",
    "Portfolio construction discipline requires balancing near-term strategic alignment with long-term return profiles.",
    "Resilient CVC programs treat strategic value and financial return as complementary, not competing, objectives.",
]

# Generic / low-signal texts → LOW reward values.
_LOW_TEXTS = [
    "The market has seen various changes over recent years.",
    "There are many factors to consider when making decisions.",
    "Results may vary depending on circumstances and conditions.",
    "General trends indicate shifting patterns in the broader landscape.",
    "Organizations across industries are exploring different approaches.",
    "It is important to evaluate all relevant considerations carefully.",
    "Various stakeholders have expressed interest in multiple outcomes.",
    "The situation is complex and multifaceted, requiring careful analysis.",
    "Different perspectives exist on the matter under consideration.",
    "Outcomes depend on a wide range of external and internal factors.",
    "Teams are working to understand the implications of recent developments.",
    "There is ongoing discussion about the best path forward.",
    "Decisions will be informed by available data and expert input.",
    "Further evaluation is needed before reaching a definitive conclusion.",
    "The landscape continues to evolve as new information becomes available.",
]


def _build_pairs(n_high: int = 10, n_low: int = 10) -> list[tuple[str, float]]:
    """Build a synthetic labeled dataset with a clear vocabulary-value correlation."""
    pairs: list[tuple[str, float]] = []
    for i, text in enumerate(_HIGH_TEXTS[:n_high]):
        value = 0.75 + (i % 5) * 0.05
        pairs.append((text, value))
    for i, text in enumerate(_LOW_TEXTS[:n_low]):
        value = 0.05 + (i % 5) * 0.05
        pairs.append((text, value))
    return pairs


def _build_many_pairs(n_total: int = 60) -> list[tuple[str, float]]:
    """Build n_total unique pairs by generating numbered variants."""
    pairs: list[tuple[str, float]] = []
    n_each = n_total // 2
    for i in range(n_each):
        text = (
            f"Strategic CVC portfolio all-weather mandate conviction variant_{i} "
            "portfolio company strategic value CVC mandate fund"
        )
        pairs.append((text, 0.75 + (i % 5) * 0.04))
    for i in range(n_total - n_each):
        text = (
            f"Generic market context considerations analysis variant_{i} "
            "general factors approach evaluation stakeholder"
        )
        pairs.append((text, 0.05 + (i % 5) * 0.04))
    return pairs


# ---------------------------------------------------------------------------
# DB-population helper — uses SqliteCaptureStore for schema compatibility
# ---------------------------------------------------------------------------

def _populate_db(db_path: str, pairs: list[tuple[str, float]]) -> None:
    """Insert synthetic (draft, reward) pairs into a drafter.db via the store."""
    from cce.capture import SqliteCaptureStore
    from cce.contracts import Brief, Draft, Final, Reward

    store = SqliteCaptureStore(db_path=db_path)
    for text, value in pairs:
        brief_id = str(uuid.uuid4())
        draft_id = str(uuid.uuid4())
        brief = Brief(id=brief_id, kind="draft", topic="test topic", params={})
        draft = Draft(
            id=draft_id,
            brief_id=brief_id,
            content=text,
            model="mock",
            claims=[],
            evidence=[],
        )
        final = Final(
            id=str(uuid.uuid4()),
            brief_id=brief_id,
            draft_id=draft_id,
            content=text,
            edited_by="human",
        )
        reward = Reward(
            brief_id=brief_id,
            draft_id=draft_id,
            value=value,
            components={},
            attribution={},
            method="manual",
        )
        store.save_brief(brief)
        store.save_draft(draft)
        store.save_final(final, reward)


# ===========================================================================
# Tests: train-reward-model
# ===========================================================================

class TestTrainRewardModelCmd:
    """Tests for the train-reward-model subcommand."""

    def _setup(self, tmp_path, monkeypatch):
        """Return (db_path, model_path) and set env vars."""
        db_path = str(tmp_path / "drafter.db")
        model_path = str(tmp_path / "reward_model.joblib")
        monkeypatch.setenv("CVC_DRAFTER_DB", db_path)
        monkeypatch.setenv("CVC_REWARD_MODEL_PATH", model_path)
        monkeypatch.setenv("CVC_LLM_BACKEND", "mock")
        return db_path, model_path

    def test_trains_and_saves_model_file(self, tmp_path, monkeypatch, capsys):
        """train-reward-model creates a model .joblib file at the configured path."""
        db_path, model_path = self._setup(tmp_path, monkeypatch)
        _populate_db(db_path, _build_pairs(10, 10))

        main(["train-reward-model"])
        capsys.readouterr()

        assert pathlib.Path(model_path).exists(), (
            f"Expected model file at {model_path!r} but it was not created."
        )

    def test_saved_model_is_loadable(self, tmp_path, monkeypatch, capsys):
        """The saved model file can be reloaded and used for prediction."""
        from cce.reward_model import RewardModel

        db_path, model_path = self._setup(tmp_path, monkeypatch)
        _populate_db(db_path, _build_pairs(10, 10))

        main(["train-reward-model"])
        capsys.readouterr()

        assert pathlib.Path(model_path).exists()
        loaded = RewardModel.load(model_path)
        score = loaded.predict("Strategic CVC portfolio mandate all-weather")
        assert isinstance(score, float)

    def test_prints_held_out_metrics(self, tmp_path, monkeypatch, capsys):
        """train-reward-model output includes r2, pearson, baseline_r2 keys."""
        db_path, model_path = self._setup(tmp_path, monkeypatch)
        _populate_db(db_path, _build_pairs(10, 10))

        main(["train-reward-model"])
        out = capsys.readouterr().out

        assert "r2" in out
        assert "pearson" in out
        assert "baseline_r2" in out

    def test_bootstrap_warning_when_too_few_pairs(self, tmp_path, monkeypatch, capsys):
        """train-reward-model warns when < 50 pairs (bootstrap model)."""
        db_path, model_path = self._setup(tmp_path, monkeypatch)
        # 10 pairs is well below the 50-pair threshold.
        _populate_db(db_path, _build_pairs(5, 5))

        main(["train-reward-model"])
        out = capsys.readouterr().out

        # Should mention "bootstrap" (case-insensitive) or "< 50".
        lower_out = out.lower()
        assert "bootstrap" in lower_out or "< 50" in out, (
            f"Expected bootstrap warning in output. Got:\n{out}"
        )

    def test_no_bootstrap_warning_when_sufficient_pairs(self, tmp_path, monkeypatch, capsys):
        """train-reward-model does NOT warn when >= 50 pairs are available."""
        db_path, model_path = self._setup(tmp_path, monkeypatch)
        # 60 pairs exceeds the 50-pair threshold.
        _populate_db(db_path, _build_many_pairs(60))

        main(["train-reward-model"])
        out = capsys.readouterr().out

        # The warning uses uppercase "BOOTSTRAP"; check for that specifically
        # so we don't accidentally match "bootstrap" appearing in the tmp path.
        assert "BOOTSTRAP" not in out, (
            f"Unexpected bootstrap warning with 60 pairs. Got:\n{out}"
        )

    def test_not_enough_pairs_prints_message_and_no_file(self, tmp_path, monkeypatch, capsys):
        """train-reward-model with < 4 pairs prints a message and creates no file."""
        db_path, model_path = self._setup(tmp_path, monkeypatch)
        # Only 2 pairs — less than the minimum 4 needed for held_out_eval.
        _populate_db(db_path, _build_pairs(1, 1))

        main(["train-reward-model"])
        out = capsys.readouterr().out

        assert not pathlib.Path(model_path).exists(), (
            "Model file should NOT be created with < 4 pairs."
        )
        # Should print a message explaining the situation.
        lower_out = out.lower()
        assert "not enough" in lower_out or "need" in lower_out or "4" in out

    def test_prints_trained_count(self, tmp_path, monkeypatch, capsys):
        """train-reward-model output mentions the number of pairs trained on."""
        db_path, model_path = self._setup(tmp_path, monkeypatch)
        pairs = _build_pairs(5, 5)  # 10 pairs
        _populate_db(db_path, pairs)

        main(["train-reward-model"])
        out = capsys.readouterr().out

        assert "10" in out, (
            f"Expected '10' (pair count) in output. Got:\n{out}"
        )


# ===========================================================================
# Tests: reward-model-status
# ===========================================================================

class TestRewardModelStatusCmd:
    """Tests for the reward-model-status subcommand."""

    def _setup(self, tmp_path, monkeypatch):
        db_path = str(tmp_path / "drafter.db")
        model_path = str(tmp_path / "reward_model.joblib")
        monkeypatch.setenv("CVC_DRAFTER_DB", db_path)
        monkeypatch.setenv("CVC_REWARD_MODEL_PATH", model_path)
        monkeypatch.setenv("CVC_LLM_BACKEND", "mock")
        return db_path, model_path

    def test_reports_not_found_when_no_model(self, tmp_path, monkeypatch, capsys):
        """reward-model-status reports 'not found' when no model file exists."""
        _db_path, _model_path = self._setup(tmp_path, monkeypatch)

        main(["reward-model-status"])
        out = capsys.readouterr().out

        lower_out = out.lower()
        assert "not found" in lower_out or "no trained" in lower_out or "no model" in lower_out, (
            f"Expected 'not found' message. Got:\n{out}"
        )

    def test_reports_trained_after_training(self, tmp_path, monkeypatch, capsys):
        """reward-model-status reports 'trained' after train-reward-model runs."""
        db_path, model_path = self._setup(tmp_path, monkeypatch)
        _populate_db(db_path, _build_pairs(10, 10))

        # Train first.
        main(["train-reward-model"])
        capsys.readouterr()

        # Now check status.
        main(["reward-model-status"])
        out = capsys.readouterr().out

        lower_out = out.lower()
        assert "trained" in lower_out or "loaded" in lower_out, (
            f"Expected 'trained' or 'loaded' in status output. Got:\n{out}"
        )

    def test_status_includes_model_path(self, tmp_path, monkeypatch, capsys):
        """reward-model-status includes the model file path in output."""
        db_path, model_path = self._setup(tmp_path, monkeypatch)
        _populate_db(db_path, _build_pairs(10, 10))

        main(["train-reward-model"])
        capsys.readouterr()

        main(["reward-model-status"])
        out = capsys.readouterr().out

        # The path should appear somewhere in the output.
        assert model_path in out or str(pathlib.Path(model_path).name) in out, (
            f"Expected model path in status output. Got:\n{out}"
        )

    def test_status_shows_metrics_after_training(self, tmp_path, monkeypatch, capsys):
        """reward-model-status shows r2/pearson metrics after training."""
        db_path, model_path = self._setup(tmp_path, monkeypatch)
        _populate_db(db_path, _build_pairs(10, 10))

        main(["train-reward-model"])
        capsys.readouterr()

        main(["reward-model-status"])
        out = capsys.readouterr().out

        # After training, sidecar metrics should be reported.
        assert "r2" in out or "pearson" in out or "n_pairs" in out, (
            f"Expected metrics keys in status output. Got:\n{out}"
        )


# ===========================================================================
# Tests: reward-model-predict
# ===========================================================================

class TestRewardModelPredictCmd:
    """Tests for the reward-model-predict subcommand."""

    def _setup(self, tmp_path, monkeypatch):
        db_path = str(tmp_path / "drafter.db")
        model_path = str(tmp_path / "reward_model.joblib")
        monkeypatch.setenv("CVC_DRAFTER_DB", db_path)
        monkeypatch.setenv("CVC_REWARD_MODEL_PATH", model_path)
        monkeypatch.setenv("CVC_LLM_BACKEND", "mock")
        return db_path, model_path

    def _train(self, db_path: str) -> None:
        """Helper: populate the DB and run train-reward-model."""
        _populate_db(db_path, _build_pairs(10, 10))
        main(["train-reward-model"])

    def test_predict_returns_float_with_text_flag(self, tmp_path, monkeypatch, capsys):
        """reward-model-predict --text returns a line containing a float."""
        db_path, _model_path = self._setup(tmp_path, monkeypatch)
        self._train(db_path)
        capsys.readouterr()

        main(["reward-model-predict", "--text",
              "Strategic value through portfolio construction CVC mandate"])
        out = capsys.readouterr().out

        # Output must contain a numeric float (the score).
        import re
        numbers = re.findall(r"[-+]?\d*\.\d+", out)
        assert numbers, (
            f"Expected a float score in predict output. Got:\n{out}"
        )

    def test_predict_returns_float_with_topic_flag(self, tmp_path, monkeypatch, capsys):
        """reward-model-predict --topic (alias for --text) returns a float."""
        db_path, _model_path = self._setup(tmp_path, monkeypatch)
        self._train(db_path)
        capsys.readouterr()

        main(["reward-model-predict", "--topic",
              "Corporate venture capital strategic alignment portfolio"])
        out = capsys.readouterr().out

        import re
        numbers = re.findall(r"[-+]?\d*\.\d+", out)
        assert numbers, (
            f"Expected a float score in predict output (--topic). Got:\n{out}"
        )

    def test_predict_graceful_when_no_model(self, tmp_path, monkeypatch, capsys):
        """reward-model-predict gives a graceful message when no model is trained."""
        _db_path, _model_path = self._setup(tmp_path, monkeypatch)
        # Do NOT train — no model file should exist.

        main(["reward-model-predict", "--text", "Some draft text"])
        out = capsys.readouterr().out

        lower_out = out.lower()
        assert "not found" in lower_out or "no trained" in lower_out or "no model" in lower_out, (
            f"Expected graceful 'no model' message. Got:\n{out}"
        )

    def test_predict_high_text_scores_above_low(self, tmp_path, monkeypatch, capsys):
        """reward-model-predict scores a CVC-rich text higher than a generic text."""
        import re

        db_path, _model_path = self._setup(tmp_path, monkeypatch)
        self._train(db_path)
        capsys.readouterr()

        # CVC-rich text → should score high.
        main(["reward-model-predict", "--text",
              "Strategic value CVC portfolio all-weather mandate conviction"])
        out_high = capsys.readouterr().out
        highs = re.findall(r"[-+]?\d*\.\d+", out_high)
        assert highs, f"No float found in high-text output: {out_high!r}"
        high_score = float(highs[0])

        # Generic text → should score low.
        main(["reward-model-predict", "--text",
              "The market has seen various changes over recent years"])
        out_low = capsys.readouterr().out
        lows = re.findall(r"[-+]?\d*\.\d+", out_low)
        assert lows, f"No float found in low-text output: {out_low!r}"
        low_score = float(lows[0])

        assert high_score > low_score, (
            f"Expected CVC-rich text ({high_score:.3f}) > generic text ({low_score:.3f})"
        )


# ===========================================================================
# Tests: optimizer unchanged when no trained model file exists
# ===========================================================================

class TestOptimizerWithoutTrainedModel:
    """Assert that VoiceSpecOptimizer still runs unchanged when no trained model exists."""

    def test_optimizer_runs_unchanged_no_model_file(self, tmp_path, monkeypatch):
        """Optimizer produces a valid OptimizeResult when the model file is absent."""
        from cce.capture import SqliteCaptureStore
        from cce.optimize import OptimizeResult, VoiceSpecOptimizer

        # Point CVC_REWARD_MODEL_PATH to a non-existent file.
        nonexistent = str(tmp_path / "no_model_here.joblib")
        monkeypatch.setenv("CVC_REWARD_MODEL_PATH", nonexistent)
        monkeypatch.setenv("CVC_LLM_BACKEND", "mock")

        db_path = str(tmp_path / "drafter.db")
        monkeypatch.setenv("CVC_DRAFTER_DB", db_path)
        store = SqliteCaptureStore(db_path=db_path)

        # Inject a deterministic scorer so the default DrafterEngine path is bypassed.
        def fixed_scorer(voice):
            score = getattr(voice, "_score", 0.5)
            return {"aggregate": score, "grounding": 0.6}

        optimizer = VoiceSpecOptimizer(
            drafter=None,
            evaluator=None,
            store=store,
            scorer=fixed_scorer,
        )

        # The trained model should NOT be loaded (file does not exist).
        assert optimizer._trained_model is None, (
            "Expected _trained_model=None when no model file exists."
        )

        class _FakeVoice:
            def __init__(self, score=0.5):
                self._score = score
                self.label = f"voice_{score}"

            def system_prompt(self):
                return "voice guide"

            def exemplars(self, brief, k=4):
                return []

        baseline = _FakeVoice(score=0.5)
        candidate = _FakeVoice(score=0.8)

        winner, result = optimizer.optimize([], baseline, candidates=[candidate])

        assert isinstance(result, OptimizeResult), (
            "Expected OptimizeResult from optimizer.optimize()"
        )
        assert result.n_candidates == 1
        assert result.improved is True  # candidate (0.8) > baseline (0.5)

    def test_optimizer_trained_model_none_when_file_missing(self, tmp_path, monkeypatch):
        """VoiceSpecOptimizer._trained_model is None when the path points to a nonexistent file."""
        from cce.capture import SqliteCaptureStore
        from cce.optimize import VoiceSpecOptimizer

        nonexistent = str(tmp_path / "absolutely_missing.joblib")
        monkeypatch.setenv("CVC_REWARD_MODEL_PATH", nonexistent)

        db_path = str(tmp_path / "drafter.db")
        store = SqliteCaptureStore(db_path=db_path)

        optimizer = VoiceSpecOptimizer(
            drafter=None, evaluator=None, store=store,
            scorer=lambda v: {"aggregate": 0.5, "grounding": 0.5},
        )

        assert optimizer._trained_model is None

    def test_optimizer_loads_trained_model_when_file_exists(self, tmp_path, monkeypatch):
        """VoiceSpecOptimizer._trained_model is NOT None when a valid model file exists."""
        from cce.capture import SqliteCaptureStore
        from cce.optimize import VoiceSpecOptimizer
        from cce.reward_model import RewardModel

        # Build and save a minimal model.
        pairs = _build_pairs(5, 5)
        model = RewardModel()
        model.train(pairs)
        model_path = str(tmp_path / "reward_model.joblib")
        model.save(model_path)

        monkeypatch.setenv("CVC_REWARD_MODEL_PATH", model_path)

        db_path = str(tmp_path / "drafter.db")
        store = SqliteCaptureStore(db_path=db_path)

        optimizer = VoiceSpecOptimizer(
            drafter=None, evaluator=None, store=store,
            scorer=lambda v: {"aggregate": 0.5, "grounding": 0.5},
        )

        # When the file exists, the trained model should be loaded.
        assert optimizer._trained_model is not None

    def test_optimizer_result_identical_to_pre_c1_when_no_model(
        self, tmp_path, monkeypatch
    ):
        """Optimizer result is identical to pre-C1 behavior when no model file exists."""
        from cce.capture import SqliteCaptureStore
        from cce.optimize import VoiceSpecOptimizer

        # Ensure no model file exists.
        monkeypatch.setenv("CVC_REWARD_MODEL_PATH", str(tmp_path / "ghost.joblib"))

        db_path = str(tmp_path / "drafter.db")
        store = SqliteCaptureStore(db_path=db_path)

        scores = {"baseline": 0.4, "cand_a": 0.7, "cand_b": 0.3}

        def scorer(voice):
            label = getattr(voice, "label", "baseline")
            s = scores.get(label, 0.5)
            return {"aggregate": s, "grounding": 0.6}

        optimizer = VoiceSpecOptimizer(
            drafter=None, evaluator=None, store=store, scorer=scorer
        )

        class _V:
            def __init__(self, label):
                self.label = label

            def system_prompt(self):
                return self.label

            def exemplars(self, brief, k=4):
                return []

        baseline = _V("baseline")
        candidates = [_V("cand_a"), _V("cand_b")]

        winner, result = optimizer.optimize([], baseline, candidates=candidates)

        # cand_a (0.7) should win over baseline (0.4).
        assert result.improved is True
        assert result.winning_score == pytest.approx(0.7, abs=1e-6)
        assert result.baseline_score == pytest.approx(0.4, abs=1e-6)
        assert result.n_candidates == 2
        assert winner.label == "cand_a"
