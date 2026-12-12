"""Configuration via os.environ.get("CVC_*", default).

All path values have ~ expanded via pathlib.Path.expanduser().
"""
import os
from pathlib import Path


def _expand(path: str) -> str:
    return str(Path(path).expanduser())


FIRM_NAME = os.environ.get("FIRM_NAME", "Example Ventures")  # whose voice is mined/drafted
BASE = _expand(os.environ.get("CVC_BASE", "~/content-library"))
DRAFTER_DB = _expand(os.environ.get("CVC_DRAFTER_DB", "~/.cvc-drafter/drafter.db"))
REWARD_MODEL_PATH = _expand(os.environ.get("CVC_REWARD_MODEL_PATH", "~/.cvc-drafter/reward_model.joblib"))
LIKENESS_MODEL_PATH = _expand(os.environ.get("CVC_LIKENESS_MODEL_PATH", "~/.cvc-drafter/likeness_model.joblib"))
LLM_BACKEND = os.environ.get("CVC_LLM_BACKEND", "ollama")   # ollama | mock | anthropic
LLM_MODEL = os.environ.get("CVC_LLM_MODEL", "llama3.1:8b")
OLLAMA_HOST = os.environ.get("CVC_OLLAMA_HOST", "http://localhost:11434")
OLLAMA_TIMEOUT = int(os.environ.get("CVC_OLLAMA_TIMEOUT", "300"))  # seconds; LLM generation is slow

# ---------------------------------------------------------------------------
# Per-axis eval thresholds — minimum acceptable score for each axis.
# Module-level constants capture the defaults at import time.
# Use get_thresholds() at call-time when env-overridability is needed.
# ---------------------------------------------------------------------------

EVAL_GROUNDING_MIN = float(os.environ.get("CVC_EVAL_GROUNDING_MIN", "0.3"))
EVAL_RELEVANCE_MIN = float(os.environ.get("CVC_EVAL_RELEVANCE_MIN", "0.3"))
EVAL_VOICE_MIN = float(os.environ.get("CVC_EVAL_VOICE_MIN", "0.3"))
EVAL_INSIGHT_MIN = float(os.environ.get("CVC_EVAL_INSIGHT_MIN", "0.3"))
EVAL_COHERENCE_MIN = float(os.environ.get("CVC_EVAL_COHERENCE_MIN", "0.3"))


def get_thresholds() -> dict:
    """Return per-axis eval thresholds, reading env vars fresh at each call.

    Env-overridable keys
    --------------------
    CVC_EVAL_GROUNDING_MIN  (default 0.3)
    CVC_EVAL_RELEVANCE_MIN  (default 0.3)
    CVC_EVAL_VOICE_MIN      (default 0.3)
    CVC_EVAL_INSIGHT_MIN    (default 0.3)
    CVC_EVAL_COHERENCE_MIN  (default 0.3)

    Returns
    -------
    dict[str, float]
        Keys match the 5 AxisEvaluator axes.
    """
    return {
        "grounding": float(os.environ.get("CVC_EVAL_GROUNDING_MIN", "0.3")),
        "relevance": float(os.environ.get("CVC_EVAL_RELEVANCE_MIN", "0.3")),
        "voice":     float(os.environ.get("CVC_EVAL_VOICE_MIN",     "0.3")),
        "insight":   float(os.environ.get("CVC_EVAL_INSIGHT_MIN",   "0.3")),
        "coherence": float(os.environ.get("CVC_EVAL_COHERENCE_MIN", "0.3")),
    }
