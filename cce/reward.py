"""TypedEditReward — sentence-level edit classification and reward computation.

Aligns draft.content vs final.content at sentence level using a difflib
SequenceMatcher (with optional MiniLM semantic alignment when the model is
available).  Each changed/added span is classified into one of:

    cosmetic    — punctuation, whitespace, capitalisation only
    stylistic   — tone, word-choice, phrasing
    structural  — reordering, removal of whole sentences
    factual     — numbers, entities, or facts changed
    additive    — brand-new sentences added

Classification uses a deterministic heuristic that is always applied, making
it safe to use with MockGenerator (mock backend) and in offline tests.  An
optional LLM call is attempted for non-mock backends to improve accuracy.

Reward.value is a scalar in [0,1]: few/cosmetic edits → high; factual/heavy
edits → low.  Reward.components contains all 5 buckets (counts).
Reward.attribution maps edit types to pipeline stages.
"""

import difflib
import os
import re
import sys

import cce.config as _cfg
from cce.contracts import Draft, Final, Reward


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_ALL_TYPES = ["cosmetic", "stylistic", "structural", "factual", "additive"]

# Per-edit-type weights used to deduct from the base score of 1.0.
# Higher weight = heavier penalty (more signal that the draft needed work).
_WEIGHTS: dict[str, float] = {
    "cosmetic":   0.0,    # purely cosmetic edits don't lower quality signal
    "stylistic":  0.10,   # tone/word-choice edits: minor deduction
    "structural": 0.25,   # sentence removed/reordered: notable
    "factual":    0.50,   # fact/number changed: strong signal
    "additive":   0.05,   # new sentence added: slight deduction
}


# ---------------------------------------------------------------------------
# Sentence splitting
# ---------------------------------------------------------------------------

def _split_sentences(text: str) -> list[str]:
    """Split *text* into non-empty sentences on . ! ? or newlines."""
    parts = re.split(r"[.!?\n]+", text)
    return [p.strip() for p in parts if p.strip()]


# ---------------------------------------------------------------------------
# Heuristic edit classifier (deterministic — no LLM required)
# ---------------------------------------------------------------------------

def _heuristic_classify(old_sent: str, new_sent: str) -> str:
    """Classify the edit from *old_sent* to *new_sent* using fast rules.

    Rules (checked in order of priority):
    1. Word-list identical after lowercasing → cosmetic (punc/cap only)
    2. Digit/number set differs → factual
    3. Capitalised name set differs → factual (entity change)
    4. Word-list similarity ratio > 0.85 → cosmetic
    5. Word-list similarity ratio > 0.50 → stylistic
    6. Otherwise → structural
    """
    old_words = re.findall(r"\b\w+\b", old_sent.lower())
    new_words = re.findall(r"\b\w+\b", new_sent.lower())

    # Rule 1: same word sequence → only punctuation/capitalisation changed
    if old_words == new_words:
        return "cosmetic"

    # Rule 2: number/digit set changed (use bare \d+ to catch "500s", "1990s", etc.)
    old_nums = set(re.findall(r"\d+", old_sent))
    new_nums = set(re.findall(r"\d+", new_sent))
    if old_nums != new_nums:
        return "factual"

    # Rule 3: capitalised proper-name set changed (brand/entity)
    _name_pat = r"\b[A-Z][A-Za-z]+\b"
    old_names = set(re.findall(_name_pat, old_sent))
    new_names = set(re.findall(_name_pat, new_sent))
    if old_names != new_names:
        return "factual"

    # Rules 4–6: word-level similarity ratio
    ratio = difflib.SequenceMatcher(None, old_words, new_words).ratio()
    if ratio > 0.85:
        return "cosmetic"
    if ratio > 0.50:
        return "stylistic"
    return "structural"


# ---------------------------------------------------------------------------
# TypedEditReward
# ---------------------------------------------------------------------------

class TypedEditReward:
    """Compute a typed-edit Reward from a (draft, final) pair.

    Parameters
    ----------
    generator:
        Any object implementing the Generator protocol.  Used for optional
        LLM-based classification on non-mock backends.  With
        ``CVC_LLM_BACKEND=mock`` (the test default) only the deterministic
        heuristic is used, so the mock generator's hash output never
        influences classification.
    """

    def __init__(self, generator) -> None:
        self._generator = generator
        self._embed_model = None
        self._np = None
        self._init_embeddings()

    # ------------------------------------------------------------------
    # Embedding initialisation (optional — falls back to difflib)
    # ------------------------------------------------------------------

    def _init_embeddings(self) -> None:
        """Try to load the shared MiniLM model via scripts/semantic.py."""
        _scripts_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "scripts",
        )
        if _scripts_dir not in sys.path:
            sys.path.insert(0, _scripts_dir)
        try:
            from semantic import _try_sentence_transformers  # noqa: PLC0415
            name, model, np_mod = _try_sentence_transformers()
            if name is not None:
                self._embed_model = model
                self._np = np_mod
        except Exception:
            pass  # embeddings unavailable — difflib alignment will be used

    # ------------------------------------------------------------------
    # RewardFn protocol
    # ------------------------------------------------------------------

    def score(self, draft: Draft, final: Final) -> Reward:
        """Compute a typed-edit Reward from a draft/final pair.

        Returns
        -------
        Reward
            ``value`` in [0,1] (1.0 = unchanged / cosmetic only).
            ``components`` always has all 5 buckets populated (as counts).
            ``attribution`` maps edit types to responsible pipeline stages.
            ``method`` is "typed_edit_reward".
        """
        draft_sents = _split_sentences(draft.content)
        final_sents = _split_sentences(final.content)

        # Initialise all 5 buckets to 0 — always a full vector
        components: dict[str, int] = {k: 0 for k in _ALL_TYPES}

        # Align at sentence level using SequenceMatcher
        matcher = difflib.SequenceMatcher(
            None, draft_sents, final_sents, autojunk=False
        )
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag == "equal":
                continue
            elif tag == "insert":
                # Pure additions in the final (no corresponding draft sentence)
                components["additive"] += j2 - j1
            elif tag == "delete":
                # Draft sentences absent from the final
                components["structural"] += i2 - i1
            elif tag == "replace":
                old_block = draft_sents[i1:i2]
                new_block = final_sents[j1:j2]
                max_k = max(len(old_block), len(new_block))
                for k in range(max_k):
                    if k < len(old_block) and k < len(new_block):
                        edit_type = self._classify(old_block[k], new_block[k])
                        components[edit_type] += 1
                    elif k < len(old_block):
                        # Draft sentence has no corresponding final sentence
                        components["structural"] += 1
                    else:
                        # Final has extra sentences not in draft
                        components["additive"] += 1

        # Compute scalar value: start at 1.0, deduct proportional to edits
        n = max(len(draft_sents), 1)
        total_weight = sum(components[k] * _WEIGHTS[k] for k in _ALL_TYPES)
        value = max(0.0, min(1.0, 1.0 - total_weight / n))

        # Build attribution: map edit types to pipeline stages
        attribution = self._build_attribution(components, draft)

        return Reward(
            brief_id=draft.brief_id,
            draft_id=draft.id,
            value=value,
            components=components,
            attribution=attribution,
            method="typed_edit_reward",
        )

    # ------------------------------------------------------------------
    # Edit classification
    # ------------------------------------------------------------------

    def _classify(self, old_sent: str, new_sent: str) -> str:
        """Classify the edit from *old_sent* to *new_sent*.

        Always applies the deterministic heuristic.  On non-mock backends,
        also attempts an LLM classification and uses that if parseable.
        """
        # LLM classification (non-mock backends only; may return None)
        if _cfg.LLM_BACKEND != "mock":
            llm_result = self._llm_classify(old_sent, new_sent)
            if llm_result is not None:
                return llm_result

        return _heuristic_classify(old_sent, new_sent)

    def _llm_classify(self, old_sent: str, new_sent: str) -> str | None:
        """Ask the generator to classify the edit; return None if unparseable."""
        system = (
            "Classify this sentence edit with exactly one word: "
            "cosmetic, stylistic, structural, factual, or additive. "
            "cosmetic=punctuation/capitalisation only; "
            "stylistic=tone/word-choice; "
            "structural=reordering/deletion; "
            "factual=numbers/entities/facts changed; "
            "additive=wholly new content."
        )
        messages = [
            {
                "role": "user",
                "content": f"Original: {old_sent}\nRevised: {new_sent}",
            }
        ]
        try:
            response = self._generator.generate(system, messages).lower().strip()
            for edit_type in _ALL_TYPES:
                if edit_type in response:
                    return edit_type
        except Exception:
            pass
        return None

    # ------------------------------------------------------------------
    # Attribution
    # ------------------------------------------------------------------

    @staticmethod
    def _build_attribution(components: dict[str, int], draft: Draft) -> dict:
        """Map edit types to the pipeline stage most likely responsible."""
        attribution: dict[str, str] = {}
        if components.get("factual", 0) > 0:
            # Factual corrections → the retriever surfaced wrong/missing evidence
            attribution["factual"] = "retriever"
        if components.get("structural", 0) > 0:
            # Structural edits → the generator mis-structured the output
            attribution["structural"] = "generator"
        if components.get("stylistic", 0) > 0:
            # Stylistic edits → voice spec didn't capture the right tone
            attribution["stylistic"] = "voice"
        if components.get("additive", 0) > 0:
            # Additive edits → generator missed content that should be included
            attribution["additive"] = "generator"
        if components.get("cosmetic", 0) > 0:
            # Cosmetic fixes → editor polishing
            attribution["cosmetic"] = "editor"
        return attribution
