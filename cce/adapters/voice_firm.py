"""FirmVoice — VoiceSpec implementation for the configured firm (FIRM_NAME).

Loads a voice guide from cce/voice/firm_voice.md and an exemplar pool
from cce/voice/exemplars.jsonl.  exemplars(brief, k) selects the k most
similar exemplars to the brief topic using MiniLM cosine similarity (reusing
scripts/semantic._try_sentence_transformers()).  Falls back to first-k if
embeddings are unavailable.

Implements the VoiceSpec protocol.
"""

import json
import os
import sys

# Resolve the default voice directory relative to this file.
_VOICE_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "voice",
)

# Insert scripts/ on sys.path so `from semantic import ...` resolves to
# scripts/semantic.py — same technique as mcp_server.py and cvc_retriever.py.
_SCRIPTS_DIR = os.path.join(
    os.path.dirname(  # repo root
        os.path.dirname(  # cce/
            os.path.dirname(os.path.abspath(__file__))  # cce/adapters/
        )
    ),
    "scripts",
)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)


class FirmVoice:
    """Voice guide + exemplar selector for the configured firm.

    Parameters
    ----------
    voice_dir:
        Override the directory that contains firm_voice.md and
        exemplars.jsonl.  Useful for tests pointing at fixture directories.
    """

    def __init__(self, voice_dir: str | None = None) -> None:
        self._voice_dir = voice_dir or _VOICE_DIR
        self._guide: str = ""
        self._pool: list = []            # list[Exemplar]
        self._embed_model = None
        self._np = None
        self._pool_embeddings = None

        self._init_embeddings()
        self._load_guide()
        self._load_pool()

    # ------------------------------------------------------------------
    # Initialisation helpers
    # ------------------------------------------------------------------

    def _init_embeddings(self) -> None:
        """Try to load the MiniLM model via scripts/semantic._try_sentence_transformers."""
        try:
            from semantic import _try_sentence_transformers  # noqa: PLC0415
            name, model, np = _try_sentence_transformers()
            if name is not None:
                self._embed_model = model
                self._np = np
        except Exception:
            pass

    def _load_guide(self) -> None:
        guide_path = os.path.join(self._voice_dir, "firm_voice.md")
        try:
            with open(guide_path, encoding="utf-8") as fh:
                self._guide = fh.read().strip()
        except FileNotFoundError:
            self._guide = (
                "Write in the firm's house voice: practitioner-to-practitioner, "
                "data-driven, evidence-forward. "
                "Reference sources inline with [N] markers."
            )

    def _load_pool(self) -> None:
        from cce.contracts import Exemplar  # local import to avoid circular

        exemplars_path = os.path.join(self._voice_dir, "exemplars.jsonl")
        try:
            with open(exemplars_path, encoding="utf-8") as fh:
                self._pool = [
                    Exemplar(**json.loads(line.strip()))
                    for line in fh
                    if line.strip()
                ]
        except FileNotFoundError:
            self._pool = []

        # Pre-compute pool embeddings once so exemplars() calls are fast.
        if self._embed_model is not None and self._pool:
            texts = [e.text for e in self._pool]
            self._pool_embeddings = self._embed_model.encode(
                texts, convert_to_numpy=True
            )

    # ------------------------------------------------------------------
    # VoiceSpec protocol
    # ------------------------------------------------------------------

    def system_prompt(self) -> str:
        """Assemble the system prompt from the guide + a few exemplars."""
        parts = [self._guide]
        if self._pool:
            sample = self._pool[:3]
            examples = "\n\n".join(
                f"[{e.source_citation}]\n{e.text}" for e in sample
            )
            parts.append(f"\n\n## Exemplars\n\n{examples}")
        return "".join(parts)

    def exemplars(self, brief, k: int = 4) -> list:
        """Return up to *k* exemplars ranked by MiniLM similarity to *brief.topic*.

        Falls back to the first *k* exemplars in pool order when embeddings are
        unavailable.

        Parameters
        ----------
        brief:
            A contracts.Brief (only .topic is used).
        k:
            Maximum number of exemplars to return.

        Returns
        -------
        list[Exemplar]
        """
        if not self._pool:
            return []

        limit = min(k, len(self._pool))

        if self._embed_model is None or self._pool_embeddings is None:
            # Embeddings unavailable — fall back to first k in pool order.
            return list(self._pool[:limit])

        np = self._np
        query_emb = self._embed_model.encode([brief.topic], convert_to_numpy=True)[0]

        # Cosine similarity between query and every pool embedding.
        pool_embs = self._pool_embeddings
        query_norm = float(np.linalg.norm(query_emb))
        pool_norms = np.linalg.norm(pool_embs, axis=1)
        pool_norms = np.where(pool_norms == 0, 1e-9, pool_norms)
        denom = pool_norms * (query_norm if query_norm > 0 else 1e-9)
        sims = (pool_embs @ query_emb) / denom

        top_idx = sims.argsort()[::-1][:limit]
        return [self._pool[int(i)] for i in top_idx]
