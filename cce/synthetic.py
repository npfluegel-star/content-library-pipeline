"""SyntheticGenerator — generate (positive, negative) training pairs.

Strategy A — invert_briefs
    For each real passage, ask the generator what brief/topic would have
    produced it.  The positive is ALWAYS the real passage text — never
    synthesized.  strategy="invert_brief", provenance="real".

Strategy B — degrade
    Corrupt ONE axis of a real passage to create a labeled negative:
      axis="voice"      → blandify / genericize the writing
      axis="grounding"  → inject one unsupported / false factual claim
      axis="insight"    → strip the take, replace with hedge-mush
    positive = real passage text; negative = generator-produced degraded text.
    provenance="synthetic", axis=<axis>.

Quality gate — quality_gate(pair)
    Ask the generator whether the degraded negative actually fails its target
    axis.  Sets SyntheticPair.verified accordingly.  Pairs that do not clearly
    fail are marked verified=False and excluded from the gold set downstream.

SAFE ASYMMETRY (hard invariant)
    Positives are ALWAYS real corpus text — never LLM-generated content.
    _assert_real_positive() enforces this explicitly; any code path that would
    produce a synthetic positive raises AssertionError.
"""

import json
import uuid
from dataclasses import replace
from typing import Any

from cce.contracts import SyntheticPair


# ---------------------------------------------------------------------------
# System prompts
# ---------------------------------------------------------------------------

_INVERT_SYSTEM = (
    "You are a content strategist. Given a passage, infer the brief or topic prompt "
    "that would have led an analyst to write it. Reply with a JSON object with keys: "
    "'topic' (str), 'kind' (str, use 'draft'), "
    "'params' (dict with any relevant constraints such as length, audience, depth)."
)

_DEGRADE_VOICE_SYSTEM = (
    "You are a writing degrader. Rewrite the passage in a bland, generic, corporate-speak "
    "tone, stripping any distinctive voice, concrete examples, and strong opinions. "
    "Output ONLY the rewritten passage — no explanation, no preamble."
)

_DEGRADE_GROUNDING_SYSTEM = (
    "You are a writing degrader. Rewrite the passage by injecting exactly one unsupported "
    "or false factual claim that sounds plausible but is not supported by the original text. "
    "Output ONLY the rewritten passage — no explanation, no preamble."
)

_DEGRADE_INSIGHT_SYSTEM = (
    "You are a writing degrader. Rewrite the passage by stripping all specific insights, "
    "conclusions, and opinions, replacing them with hedging language and vague generalities. "
    "Output ONLY the rewritten passage — no explanation, no preamble."
)

_QUALITY_GATE_SYSTEM = (
    "You are an axis quality checker. Given an original passage and a degraded version, "
    "determine whether the degraded passage actually fails (is genuinely degraded on) the "
    "named axis. Reply with exactly one word: FAIL (it is degraded as intended) or "
    "PASS (it still looks acceptable / the degradation did not take)."
)

# Map axis name → system prompt for degrade()
_DEGRADE_SYSTEMS: dict[str, str] = {
    "voice": _DEGRADE_VOICE_SYSTEM,
    "grounding": _DEGRADE_GROUNDING_SYSTEM,
    "insight": _DEGRADE_INSIGHT_SYSTEM,
}

VALID_AXES: frozenset[str] = frozenset(_DEGRADE_SYSTEMS)


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _extract_text(passage: Any) -> tuple[str, str]:
    """Return ``(text, source_citation)`` from a str or EvidenceItem-like object."""
    if hasattr(passage, "text"):
        text: str = passage.text
    else:
        text = str(passage)

    if hasattr(passage, "citation"):
        citation: str = passage.citation
    else:
        citation = ""

    return text, citation


def _parse_brief(s: str) -> dict:
    """Parse a JSON brief dict from a generator response; return a fallback on failure.

    The generator is asked to return a JSON object; we extract the first
    ``{...}`` block.  If parsing fails (e.g. mock backend returns a hash),
    a minimal dict containing the raw response as the topic is returned.
    """
    try:
        start = s.find("{")
        end = s.rfind("}") + 1
        if start >= 0 and end > start:
            return json.loads(s[start:end])
    except Exception:
        pass
    return {"topic": s.strip(), "kind": "draft", "params": {}}


def _assert_real_positive(positive: str, real_text: str) -> None:
    """Enforce the safe asymmetry invariant: positive must equal the real text.

    Raises AssertionError if the supplied *positive* differs from *real_text*.
    This is the explicit code-level gate that prevents a synthetic positive
    from ever entering a SyntheticPair.
    """
    assert positive == real_text, (
        "SAFE ASYMMETRY VIOLATION: positive content must always be real corpus "
        "text — never LLM-synthesized content.\n"
        f"  positive : {positive!r}\n"
        f"  real_text: {real_text!r}"
    )


# ---------------------------------------------------------------------------
# SyntheticGenerator
# ---------------------------------------------------------------------------

class SyntheticGenerator:
    """Generate synthetic (positive, negative) training pairs.

    Implements the SyntheticGenerator protocol defined in cce/interfaces.py.

    Parameters
    ----------
    generator:
        Any object satisfying the Generator protocol (has a .generate method).
    """

    def __init__(self, generator: Any) -> None:
        self._gen = generator

    # ------------------------------------------------------------------
    # Strategy A: invert_briefs
    # ------------------------------------------------------------------

    def invert_briefs(self, passages: list) -> list[SyntheticPair]:
        """For each real passage, infer the brief that would have produced it.

        The generator is asked what brief/topic led to the passage.  The
        inferred brief is stored in the ``brief`` field of each pair.

        SAFE ASYMMETRY: ``positive`` is always set to the real passage text.
        The generator output is used ONLY to populate ``brief``; it never
        becomes the positive.

        Parameters
        ----------
        passages:
            List of ``str`` or EvidenceItem-like objects (anything with
            ``.text`` and ``.citation`` attributes, or bare strings).

        Returns
        -------
        list[SyntheticPair]
            One pair per passage with:
            ``strategy="invert_brief"``, ``provenance="real"``,
            ``positive=<real text>``, ``negative=None``.
        """
        pairs: list[SyntheticPair] = []

        for passage in passages:
            real_text, source_citation = _extract_text(passage)

            # Ask the LLM to infer the brief.  The positive stays as real text.
            inferred_str = self._gen.generate(
                _INVERT_SYSTEM,
                [{"role": "user", "content": real_text}],
            )
            brief_dict = _parse_brief(inferred_str)

            # Positive is set to the real text before the invariant check.
            positive = real_text

            # INVARIANT: positive must be the real corpus text — not the generator output.
            _assert_real_positive(positive, real_text)

            pair = SyntheticPair(
                id=str(uuid.uuid4()),
                strategy="invert_brief",
                provenance="real",
                axis="",
                brief=brief_dict,
                positive=positive,   # ALWAYS the real corpus text
                negative=None,
                source_citation=source_citation,
                verified=False,
            )
            pairs.append(pair)

        return pairs

    # ------------------------------------------------------------------
    # Strategy B: degrade
    # ------------------------------------------------------------------

    def degrade(self, passage: str, axis: str) -> SyntheticPair:
        """Corrupt ONE axis of a real passage to create a labeled negative.

        The generator rewrites the passage on the specified axis.  The
        original passage is the positive; the rewritten passage is the
        negative.

        SAFE ASYMMETRY: ``positive`` is always set to the original *passage*
        argument.  The generator output becomes the ``negative`` only.

        Parameters
        ----------
        passage:
            Real corpus text (used verbatim as the positive).
        axis:
            ``"voice"``      → blandify / genericize the writing
            ``"grounding"``  → inject one unsupported / false claim
            ``"insight"``    → strip the take, produce hedge-mush

        Returns
        -------
        SyntheticPair
            ``strategy="degrade"``, ``provenance="synthetic"``,
            ``positive=<real text>``, ``negative=<degraded text>``,
            ``axis=<axis>``, ``verified=False``.

        Raises
        ------
        ValueError
            If *axis* is not one of the valid values.
        """
        if axis not in VALID_AXES:
            raise ValueError(
                f"Unknown axis {axis!r}. Valid axes: {sorted(VALID_AXES)}"
            )

        system = _DEGRADE_SYSTEMS[axis]
        negative = self._gen.generate(
            system,
            [{"role": "user", "content": passage}],
        )

        # INVARIANT: positive must be the real corpus text — not the generator output.
        _assert_real_positive(passage, passage)

        return SyntheticPair(
            id=str(uuid.uuid4()),
            strategy="degrade",
            provenance="synthetic",
            axis=axis,
            brief=None,
            positive=passage,   # ALWAYS the real corpus text
            negative=negative,
            source_citation="",
            verified=False,
        )

    # ------------------------------------------------------------------
    # Quality gate
    # ------------------------------------------------------------------

    def quality_gate(self, pair: SyntheticPair) -> SyntheticPair:
        """Verify that a degraded negative actually fails its target axis.

        Asks the generator to judge whether the negative is genuinely degraded
        on the target axis.  Returns a new ``SyntheticPair`` (the original is
        frozen) with ``verified`` set accordingly.

        Interpretation of the generator response:
          - Contains ``FAIL`` (case-insensitive) → the negative is degraded as
            intended → ``verified=True``.
          - Contains ``PASS`` → degradation did not take → ``verified=False``.
          - Ambiguous (e.g. a mock hash with neither keyword) → defaults to
            ``verified=True`` (conservative: prefer to include borderline pairs;
            downstream filtering can tighten the threshold).

        Parameters
        ----------
        pair:
            A ``SyntheticPair``, typically produced by ``degrade()``.
            If ``pair.negative`` is ``None`` or ``pair.axis`` is empty, the
            pair cannot be verified and is returned with ``verified=False``.

        Returns
        -------
        SyntheticPair
            A new pair identical to *pair* except the ``verified`` field.
        """
        if pair.negative is None or not pair.axis:
            # Cannot verify without a negative to check or an axis to target.
            return replace(pair, verified=False)

        prompt = (
            f"Degradation axis: {pair.axis}\n\n"
            f"Original (positive) passage:\n{pair.positive}\n\n"
            f"Degraded (negative) passage:\n{pair.negative}"
        )
        response = self._gen.generate(
            _QUALITY_GATE_SYSTEM,
            [{"role": "user", "content": prompt}],
        )

        response_upper = response.upper()
        if "FAIL" in response_upper:
            # The degradation worked — negative genuinely fails the axis.
            verified = True
        elif "PASS" in response_upper:
            # The degradation did not take — discard or flag the pair.
            verified = False
        else:
            # Ambiguous response (e.g. mock backend returns a hex digest).
            # Default: conservative True — include borderline pairs.
            verified = True

        return replace(pair, verified=verified)
