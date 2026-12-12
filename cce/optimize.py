"""VoiceSpecOptimizer — eval-gated voice-spec optimizer.

Generates a small both-axes grid of candidate voice specs (varying exemplar
count and guide framing), drafts a fixed brief-set per candidate via
DrafterEngine, scores each draft with AxisEvaluator, and selects the
candidate that:

  1. Improves the aggregate eval score compared to the baseline.
  2. Does NOT regress the grounding axis (regression-safe pattern).

Optimization runs are persisted to the eval_runs table in drafter.db with
kind="optimize_run".  The scorer can be injected for deterministic tests.

When a SqliteCaptureStore has real edit-reward pairs (brief→draft→final→reward
tuples recorded from live use), the optimizer can blend the synthetic-eval
score with the mean of those real rewards via *reward_blend_alpha*.  When no
reward pairs exist the behaviour is identical to the pure-synthetic path.

Public API
----------
_CandidateVoice           — VoiceSpec variant with modified exemplar count / framing.
_generate_candidates()    — Produce a default both-axes grid from a base voice spec.
OptimizeResult            — Lightweight result container.
VoiceSpecOptimizer        — The optimizer class.
load_optimize_runs()      — Load the latest optimization run records (for CLI report).
"""

import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

import cce.config as _cfg
from cce.contracts import Brief


# ---------------------------------------------------------------------------
# Fixed brief-set used by the default scorer
# ---------------------------------------------------------------------------

_DEFAULT_BRIEFS: list[Brief] = [
    Brief(
        id="optimizer-brief-001",
        kind="optimize",
        topic="CVC portfolio construction and strategic fit",
        params={},
    ),
    Brief(
        id="optimizer-brief-002",
        kind="optimize",
        topic="corporate venture capital innovation thesis and differentiation",
        params={},
    ),
    Brief(
        id="optimizer-brief-003",
        kind="optimize",
        topic="deep tech investment diligence practitioner framework",
        params={},
    ),
]


# ---------------------------------------------------------------------------
# Candidate voice spec
# ---------------------------------------------------------------------------

class _CandidateVoice:
    """A VoiceSpec variant with modified exemplar count and guide framing.

    Wraps a base VoiceSpec and overrides:
    - exemplar count (capped at *exemplar_k*)
    - system prompt (prepends a framing prefix to the base guide)

    Parameters
    ----------
    base_voice:
        The baseline VoiceSpec to wrap.
    exemplar_k:
        Maximum number of exemplars to return from exemplars().
    guide_prefix:
        A framing prefix prepended to the base system prompt.
    label:
        Human-readable label for logging / debugging.
    """

    def __init__(
        self,
        base_voice,
        exemplar_k: int,
        guide_prefix: str,
        label: str = "",
    ) -> None:
        self._base = base_voice
        self._exemplar_k = exemplar_k
        self._guide_prefix = guide_prefix
        self.label = label

    def system_prompt(self) -> str:
        base_guide = self._base.system_prompt() if self._base is not None else ""
        if self._guide_prefix:
            return f"{self._guide_prefix}\n\n{base_guide}"
        return base_guide

    def exemplars(self, brief, k: int = 4) -> list:
        if self._base is None:
            return []
        return self._base.exemplars(brief, k=min(k, self._exemplar_k))


# Guide framing prefixes for the both-axes grid.
_GUIDE_FRAMINGS: dict[str, str] = {
    "concise": (
        "Be concise and precise. Lead with the key insight. "
        "Keep each point tightly evidence-grounded."
    ),
    "detailed": (
        "Be thorough and comprehensive. Include supporting evidence and context "
        "for each claim. Connect findings explicitly."
    ),
}

# Default grid dimensions.
_DEFAULT_EXEMPLAR_COUNTS: tuple[int, ...] = (3, 5, 8)
_DEFAULT_GUIDE_FRAMINGS: tuple[str, ...] = ("concise", "detailed")


def _generate_candidates(
    base_voice,
    exemplar_counts: tuple[int, ...] = _DEFAULT_EXEMPLAR_COUNTS,
    guide_framings: tuple[str, ...] = _DEFAULT_GUIDE_FRAMINGS,
) -> list:
    """Generate a small both-axes grid of candidate voice specs.

    Parameters
    ----------
    base_voice:
        The baseline VoiceSpec to wrap.
    exemplar_counts:
        Exemplar-count axis values.  Default: (3, 5, 8).
    guide_framings:
        Guide-framing axis values.  Default: ("concise", "detailed").

    Returns
    -------
    list[_CandidateVoice]
        One candidate per (exemplar_count, guide_framing) pair.
    """
    candidates = []
    for k in exemplar_counts:
        for framing in guide_framings:
            prefix = _GUIDE_FRAMINGS.get(framing, "")
            label = f"k={k},framing={framing}"
            candidates.append(_CandidateVoice(base_voice, k, prefix, label=label))
    return candidates


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

class OptimizeResult:
    """Lightweight result of an optimization run.

    Attributes
    ----------
    run_id:
        UUID of the eval_runs row that was persisted.
    baseline_score:
        Aggregate score of the baseline voice spec (blended if alpha > 0).
    winning_score:
        Aggregate score of the winning (best) candidate (blended if alpha > 0).
    n_candidates:
        Number of candidates evaluated.
    improved:
        True if the winner beats the baseline.
    real_rewards_used:
        True if real edit-reward pairs were blended into the score.
    mean_real_reward:
        Mean of the real reward values used in blending, or None.
    """

    def __init__(
        self,
        run_id: str,
        baseline_score: float,
        winning_score: float,
        n_candidates: int,
        improved: bool,
        real_rewards_used: bool = False,
        mean_real_reward: Optional[float] = None,
    ) -> None:
        self.run_id = run_id
        self.baseline_score = baseline_score
        self.winning_score = winning_score
        self.n_candidates = n_candidates
        self.improved = improved
        self.real_rewards_used = real_rewards_used
        self.mean_real_reward = mean_real_reward

    def __repr__(self) -> str:  # pragma: no cover
        extra = ""
        if self.real_rewards_used:
            extra = f", mean_reward={self.mean_real_reward:.3f}"
        return (
            f"OptimizeResult(run_id={self.run_id!r},"
            f" baseline={self.baseline_score:.3f},"
            f" winning={self.winning_score:.3f},"
            f" improved={self.improved}"
            f"{extra})"
        )


# ---------------------------------------------------------------------------
# VoiceSpecOptimizer
# ---------------------------------------------------------------------------

class VoiceSpecOptimizer:
    """Eval-gated voice-spec optimizer.

    Generates a grid of candidate voice specs, scores each via DrafterEngine +
    AxisEvaluator, and returns the candidate that most improves the aggregate
    eval score without regressing the grounding axis.

    When *reward_blend_alpha* > 0 and the store contains real edit-reward pairs
    (brief→draft→final→reward tuples), the optimizer blends each candidate's
    synthetic-eval aggregate with the mean of those real rewards:

        blended_aggregate = (1 - alpha) * synthetic_aggregate + alpha * mean_real_reward

    The grounding axis is kept from the pure synthetic score for the
    regression-safety guard (not blended), preserving grounding integrity.

    When no reward pairs exist in the store the path degrades gracefully to
    pure synthetic scoring regardless of the alpha value.

    Parameters
    ----------
    drafter:
        DrafterEngine instance.  Used by the default scorer to draft fixed
        briefs.  May be None when *scorer* is injected (tests).
    evaluator:
        AxisEvaluator instance.  Used by the default scorer.  May be None
        when *scorer* is injected.
    store:
        SqliteCaptureStore instance.  Used to persist optimization runs and
        (when reward_blend_alpha > 0) to load real reward pairs.
    briefs:
        Fixed brief-set for the default scorer.  Defaults to _DEFAULT_BRIEFS.
    scorer:
        Optional callable ``scorer(voice) -> dict`` with keys ``"aggregate"``
        (float) and ``"grounding"`` (float).  When provided, the default
        DrafterEngine-based scorer is bypassed — useful for deterministic
        tests.
    reward_blend_alpha:
        Blending weight for real edit rewards.  0.0 (default) = pure synthetic
        eval; 1.0 = fully determined by mean real reward; values in between
        blend the two signals.  Ignored when no reward pairs exist.
    trained_likeness_alpha:
        Blending weight for the trained reward model's ``predict()`` output
        in the default scorer.  0.0 (default) = not active.  Only applied
        when a trained model is loaded and the default scorer is used.
    trained_likeness_path:
        Path to a joblib-persisted RewardModel.  When ``None`` the optimizer
        checks ``CVC_REWARD_MODEL_PATH`` env var (or the default path).
        The model is loaded silently at construction; if the file does not
        exist or loading fails the optimizer behaves exactly as today
        (graceful no-op).
    """

    def __init__(
        self,
        drafter: Any,
        evaluator: Any,
        store: Any,
        briefs: Optional[list] = None,
        scorer: Optional[Callable] = None,
        reward_blend_alpha: float = 0.0,
        trained_likeness_alpha: float = 0.0,
        trained_likeness_path: Optional[str] = None,
    ) -> None:
        self._drafter = drafter
        self._evaluator = evaluator
        self._store = store
        self._briefs = briefs if briefs is not None else _DEFAULT_BRIEFS
        self._scorer = scorer
        self._reward_blend_alpha = float(reward_blend_alpha)
        self._trained_likeness_alpha = float(trained_likeness_alpha)

        # Optional trained-likeness model.  Load silently; any failure is a
        # graceful no-op so the optimizer always behaves at minimum as today.
        self._trained_model = None
        _model_path = trained_likeness_path
        if _model_path is None:
            _model_path = os.environ.get(
                "CVC_REWARD_MODEL_PATH",
                str(Path("~/.cvc-drafter/reward_model.joblib").expanduser()),
            )
        try:
            _p = Path(_model_path).expanduser()
            if _p.exists():
                from cce.reward_model import RewardModel  # noqa: PLC0415
                self._trained_model = RewardModel.load(_p)
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def score_voice(self, voice) -> dict:
        """Score a voice spec and return ``{"aggregate": float, "grounding": float}``.

        Delegates to the injected scorer when present; otherwise uses the
        default DrafterEngine-based scorer.  Does NOT apply reward blending —
        blending is applied in optimize() after raw scoring.
        """
        if self._scorer is not None:
            return self._scorer(voice)
        return self._default_score(voice)

    def optimize(
        self,
        frozen_gold: list,
        baseline_voice,
        candidates: Optional[list] = None,
    ) -> tuple:
        """Run the optimization loop.

        Parameters
        ----------
        frozen_gold:
            Frozen gold set (from freeze_gold / load_frozen_gold).  Used as
            regression-safety reference; may be an empty list when the
            default scorer is injected (tests).
        baseline_voice:
            Current voice spec (VoiceSpec protocol).
        candidates:
            Optional explicit candidate list.  If None, generates the default
            both-axes grid via _generate_candidates(baseline_voice).

        Returns
        -------
        tuple[voice_spec, OptimizeResult]
            voice_spec: the winning candidate (or baseline if no improvement
                        was found that satisfied the regression-safety guard).
            result:     OptimizeResult describing the run.
        """
        if candidates is None:
            candidates = _generate_candidates(baseline_voice)

        # Load real reward signal when blending is requested.
        mean_real_reward: Optional[float] = None
        if self._reward_blend_alpha > 0:
            mean_real_reward = self._load_real_reward_mean()

        # Score baseline (with blend if rewards present).
        raw_baseline = self.score_voice(baseline_voice)
        baseline_result = self._blend_score(raw_baseline, mean_real_reward)
        baseline_agg = float(baseline_result.get("aggregate", 0.0))
        baseline_grounding = float(baseline_result.get("grounding", 0.0))

        best_voice = baseline_voice
        best_agg = baseline_agg

        candidate_results: list[dict] = []

        for candidate in candidates:
            raw_result = self.score_voice(candidate)
            result = self._blend_score(raw_result, mean_real_reward)
            candidate_agg = float(result.get("aggregate", 0.0))
            candidate_grounding = float(result.get("grounding", 0.0))

            candidate_results.append(
                {
                    "aggregate": candidate_agg,
                    "grounding": candidate_grounding,
                }
            )

            # Accept if: improves aggregate AND does NOT regress grounding.
            if candidate_agg > best_agg and candidate_grounding >= baseline_grounding:
                best_voice = candidate
                best_agg = candidate_agg

        improved = best_agg > baseline_agg
        real_rewards_used = mean_real_reward is not None

        # Persist the run.
        run_id = self._persist_run(
            baseline_agg=baseline_agg,
            baseline_grounding=baseline_grounding,
            winning_agg=best_agg,
            candidate_results=candidate_results,
            real_rewards_used=real_rewards_used,
            mean_real_reward=mean_real_reward,
        )

        opt_result = OptimizeResult(
            run_id=run_id,
            baseline_score=baseline_agg,
            winning_score=best_agg,
            n_candidates=len(candidates),
            improved=improved,
            real_rewards_used=real_rewards_used,
            mean_real_reward=mean_real_reward,
        )

        return best_voice, opt_result

    # ------------------------------------------------------------------
    # Reward-signal helpers
    # ------------------------------------------------------------------

    def _load_real_reward_mean(self) -> Optional[float]:
        """Compute mean real reward from all pairs() in the store.

        Returns None when no pairs with a reward record exist.
        """
        values: list[float] = []
        for _, _, _, reward in self._store.pairs():
            if reward is not None:
                values.append(float(reward.value))
        if not values:
            return None
        return sum(values) / len(values)

    def _blend_score(self, score_dict: dict, mean_real_reward: Optional[float]) -> dict:
        """Blend a synthetic score dict with the mean real reward.

        Only blends the ``"aggregate"`` key.  The ``"grounding"`` key is
        preserved unchanged so the regression-safety guard operates on the
        pure synthetic grounding score.

        When *mean_real_reward* is None (no reward data) or
        ``reward_blend_alpha`` is 0, the original dict is returned unchanged.
        """
        if mean_real_reward is None or self._reward_blend_alpha <= 0:
            return score_dict
        alpha = self._reward_blend_alpha
        blended_agg = (
            (1.0 - alpha) * float(score_dict.get("aggregate", 0.0))
            + alpha * mean_real_reward
        )
        return {
            "aggregate": blended_agg,
            "grounding": score_dict.get("grounding", 0.0),
        }

    # ------------------------------------------------------------------
    # Default scorer (DrafterEngine-based)
    # ------------------------------------------------------------------

    def _default_score(self, voice) -> dict:
        """Draft each fixed brief with *voice* and aggregate AxisEvaluator scores.

        When ``trained_likeness_alpha > 0`` and a trained RewardModel is loaded,
        the per-draft ``predict()`` scores are averaged and blended into the
        aggregate:

            blended_aggregate = (1 - alpha) * synthetic_aggregate
                                + alpha * mean_trained_likeness

        The grounding axis is NOT blended so the regression-safety guard
        operates on the pure synthetic score.

        When no trained model is present or alpha is 0 the method is
        identical to its pre-C1 behavior (graceful no-op).

        Returns
        -------
        dict with keys "aggregate" (mean of all 5-axis scores, optionally
        blended) and "grounding" (mean grounding axis score) across all briefs.
        """
        if self._drafter is None or self._evaluator is None:
            raise RuntimeError(
                "VoiceSpecOptimizer: drafter and evaluator must be set when "
                "no custom scorer is injected."
            )

        aggregates: list[float] = []
        groundings: list[float] = []
        likeness_scores: list[float] = []

        for brief in self._briefs:
            try:
                draft = self._drafter.draft(brief)
                eval_score = self._evaluator.evaluate(draft, draft.evidence, voice)
                agg = (
                    sum(eval_score.axes.values()) / len(eval_score.axes)
                    if eval_score.axes
                    else 0.0
                )
                aggregates.append(agg)
                groundings.append(float(eval_score.axes.get("grounding", 0.5)))
                # Optional trained-likeness signal (C1 reward model).
                if self._trained_model is not None:
                    try:
                        likeness_scores.append(
                            self._trained_model.predict(draft.content)
                        )
                    except Exception:
                        pass
            except Exception:
                # Non-fatal: skip this brief if drafting or scoring fails.
                pass

        if not aggregates:
            return {"aggregate": 0.0, "grounding": 0.0}

        mean_agg = sum(aggregates) / len(aggregates)

        # Blend trained-likeness into the aggregate when available and active.
        if (
            self._trained_model is not None
            and likeness_scores
            and self._trained_likeness_alpha > 0
        ):
            mean_likeness = sum(likeness_scores) / len(likeness_scores)
            mean_agg = (
                (1.0 - self._trained_likeness_alpha) * mean_agg
                + self._trained_likeness_alpha * mean_likeness
            )

        return {
            "aggregate": mean_agg,
            "grounding": sum(groundings) / len(groundings),
        }

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def _persist_run(
        self,
        baseline_agg: float,
        baseline_grounding: float,
        winning_agg: float,
        candidate_results: list,
        real_rewards_used: bool = False,
        mean_real_reward: Optional[float] = None,
    ) -> str:
        """Persist an optimize_run row to the eval_runs table.

        Returns
        -------
        str
            The UUID run_id of the persisted row.
        """
        run_id = str(uuid.uuid4())
        now = datetime.now(timezone.utc).isoformat()
        metrics: dict = {
            "baseline_aggregate": baseline_agg,
            "baseline_grounding": baseline_grounding,
            "winning_aggregate": winning_agg,
            "n_candidates": len(candidate_results),
            "candidates": candidate_results,
            "real_rewards_used": real_rewards_used,
        }
        if mean_real_reward is not None:
            metrics["mean_real_reward"] = mean_real_reward

        with self._store._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO eval_runs"
                " (id, kind, target_id, axes_json, metrics_json, judge_model, created_at)"
                " VALUES (?,?,?,?,?,?,?)",
                (
                    run_id,
                    "optimize_run",
                    "",
                    json.dumps({}),
                    json.dumps(metrics),
                    _cfg.LLM_MODEL,
                    now,
                ),
            )

        return run_id


# ---------------------------------------------------------------------------
# Module-level utility for the optimize-report CLI subcommand
# ---------------------------------------------------------------------------

def load_optimize_runs(store: Any, limit: int = 5) -> list[dict]:
    """Load the latest optimization run records from the eval_runs table.

    Parameters
    ----------
    store:
        SqliteCaptureStore instance.
    limit:
        Maximum number of runs to return (most recent first).

    Returns
    -------
    list[dict]
        Each dict has keys: ``"id"``, ``"metrics"`` (parsed JSON dict),
        ``"created_at"`` (ISO timestamp string).
    """
    with store._connect() as conn:
        rows = conn.execute(
            "SELECT id, metrics_json, created_at FROM eval_runs"
            " WHERE kind='optimize_run'"
            " ORDER BY created_at DESC"
            " LIMIT ?",
            (limit,),
        ).fetchall()

    return [
        {
            "id": row["id"],
            "metrics": json.loads(row["metrics_json"] or "{}"),
            "created_at": row["created_at"],
        }
        for row in rows
    ]
