"""VoiceStyler — C2, the voice styler (prompted now; fine-tune-ready scaffold).

Rewrites a grounded draft into the firm's voice. Where C1's LikenessModel
*measures* voice (the judge), the styler *generates* it (the artist).

Two honest layers:
  1. Prompted styler (works today): rewrite via the LLM + voice exemplars, and
     accept the rewrite ONLY if the trained likeness model scores it more
     firm-like (restyle_gated). Voice can only go up, never down.
  2. Fine-tune scaffold: export_finetune_data() writes the CORRECT training pairs
     (generic -> real firm, of the SAME content, via SyntheticGenerator's
     voice degradation) as instruction JSONL — ready for a local LoRA when infra
     (mlx_lm / peft) and more data are available. Not run here.
"""

import json
import os
from pathlib import Path
from typing import Optional

import cce.config as _cfg
from cce.contracts import Brief


def load_likeness_model(path: Optional[str] = None):
    """Load a trained LikenessModel if one exists, else return None."""
    try:
        from cce.reward_model import LikenessModel
        p = path or os.environ.get("CVC_LIKENESS_MODEL_PATH") or _cfg.LIKENESS_MODEL_PATH
        p = os.path.expanduser(p)
        if p and os.path.exists(p):
            return LikenessModel.load(p)
    except Exception:
        pass
    return None


class VoiceStyler:
    """Rewrite text into the firm's voice, optionally gated by the likeness model."""

    def __init__(self, generator, voice=None, likeness_model=None) -> None:
        self._gen = generator
        self._voice = voice
        self._lm = likeness_model

    # ------------------------------------------------------------------
    def restyle(self, text: str) -> str:
        """LLM rewrite of *text* into the firm's voice, preserving facts."""
        system = (
            self._voice.system_prompt() if self._voice
            else "Write in the firm's voice: lead with the finding, no hedging, plain English."
        )
        few_shot = ""
        if self._voice is not None:
            try:
                dummy = Brief(id="styler", kind="style", topic=text[:100], params={})
                exs = self._voice.exemplars(dummy, k=3)
                if exs:
                    few_shot = "\n\nExamples of the target voice:\n" + "\n---\n".join(
                        (e.text if hasattr(e, "text") else str(e)) for e in exs
                    )
            except Exception:
                few_shot = ""
        user = (
            "Rewrite the passage below in the firm's voice. PRESERVE every fact, "
            "number, and [N] citation exactly — change only voice and phrasing. Lead with "
            f"the finding, no hedging, plain English, short sentences.{few_shot}\n\n"
            f"Passage:\n{text}\n\nRewrite:"
        )
        return self._gen.generate(system, [{"role": "user", "content": user}]).strip()

    # ------------------------------------------------------------------
    def restyle_gated(self, text: str) -> dict:
        """Rewrite, then keep it ONLY if the likeness model scores it higher.

        Returns a dict: {text, gated, improved, before, after}. When no likeness
        model is available, returns the rewrite ungated (improved=None).
        """
        rewrite = self.restyle(text)
        if self._lm is None:
            return {"text": rewrite, "gated": False, "improved": None,
                    "before": None, "after": None}
        try:
            before = self._lm.predict_likeness(text)
            after = self._lm.predict_likeness(rewrite)
        except Exception:
            return {"text": rewrite, "gated": False, "improved": None,
                    "before": None, "after": None}
        improved = after > before
        return {
            "text": rewrite if improved else text,
            "gated": True,
            "improved": improved,
            "before": float(before),
            "after": float(after),
        }


# ----------------------------------------------------------------------
# Fine-tune scaffold — export the CORRECT (generic -> real) styler pairs.
# ----------------------------------------------------------------------

def export_finetune_data(
    generator,
    out_path: str,
    passages: Optional[list] = None,
    db_path: Optional[str] = None,
    n: int = 20,
) -> int:
    """Write instruction-JSONL styler training pairs (generic -> house voice).

    For each real corpus passage (the target voice), produce a voice-DEGRADED
    generic version via SyntheticGenerator; the pair (generic -> real) of the
    SAME content is the right supervision for a voice styler. Writes one JSON
    object per line: {"instruction", "input"(generic), "output"(real)}.

    Returns the number of pairs written. (Generation is live; a LoRA run on this
    file is a deferred follow-up requiring mlx_lm / peft.)
    """
    from cce.synthetic import SyntheticGenerator

    if passages is None:
        passages = _load_real_passages(db_path, n)
    passages = [p for p in passages if str(p).strip()][:n]

    synth = SyntheticGenerator(generator)
    rows = []
    for p in passages:
        text = p if isinstance(p, str) else getattr(p, "text", str(p))
        try:
            pair = synth.degrade(text, "voice")
        except Exception:
            continue
        if pair.negative and pair.positive:
            rows.append({
                "instruction": "Rewrite the passage in the firm's voice.",
                "input": pair.negative,    # generic / off-voice
                "output": pair.positive,   # the real firm text
            })

    out = Path(out_path).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return len(rows)


def _load_real_passages(db_path: Optional[str], n: int) -> list:
    """Pull real corpus 'final' texts from drafter.db as voice targets."""
    import sqlite3
    resolved = os.path.expanduser(
        db_path or os.environ.get("CVC_DRAFTER_DB", _cfg.DRAFTER_DB)
    )
    try:
        conn = sqlite3.connect(resolved)
        rows = conn.execute(
            "SELECT content FROM finals WHERE content IS NOT NULL LIMIT ?", (n,)
        ).fetchall()
        conn.close()
        return [r[0] for r in rows]
    except Exception:
        return []
