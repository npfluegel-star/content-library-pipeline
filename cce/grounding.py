"""MiniLMGroundingChecker — per-claim grounding verification.

For each (claim_text, [evidence_idx]) tuple in a Draft, computes cosine
similarity between the claim and its cited evidence using the same MiniLM
model used by scripts/semantic.py.

Verdict logic
-------------
- sim >= HIGH_SIM (0.5) : "supported"   — skip LLM call
- sim <= LOW_SIM  (0.1) : "unsupported" — skip LLM call
- otherwise             : call Generator "does evidence support claim?" →
                          parse response for yes/no, fall back to "uncertain"

Returns a contracts.GroundingReport with per-claim verdicts and an overall
score (fraction of claims that are "supported").

Evidence-text cleaning
----------------------
Slide-deck corpus pages often contain number-runs and chart labels such as
"33%\n42%\n47%\n2024\n50%" that depress claim-vs-evidence cosine similarity
because these tokens are semantically dissimilar to any prose claim.

clean_evidence_text() strips lines with insufficient alphabetic content so
that MiniLM (and the word-overlap fallback) operate on meaningful prose
rather than chart noise.
"""

import os
import sys

# Insert scripts/ on sys.path so `from semantic import ...` resolves to
# scripts/semantic.py — same pattern as cvc_retriever.py.
_SCRIPTS_DIR = os.path.join(
    os.path.dirname(  # repo root
        os.path.dirname(os.path.abspath(__file__))  # cce/
    ),
    "scripts",
)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)


_HIGH_SIM = 0.5   # above this → "supported" without LLM
_LOW_SIM = 0.1    # below this → "unsupported" without LLM

# ---------------------------------------------------------------------------
# Evidence-text cleaner constants
# ---------------------------------------------------------------------------

# A line must have at least this many alphabetic characters to be retained.
_CLEAN_MIN_ALPHA_LEN = 5
# A line must be at least this fraction alphabetic characters to be retained.
_CLEAN_MIN_ALPHA_FRAC = 0.40


def clean_evidence_text(text: str) -> str:
    """Strip chart-noise and number-runs from evidence text.

    Slide-deck pages often contain lines like ``33%\\n42%\\n47%\\n2024\\n50%``
    that add noise to cosine similarity.  This function retains only lines
    with sufficient alphabetic content (prose sentences), discarding
    number-only / chart-label lines.

    Parameters
    ----------
    text:
        Raw evidence text, potentially containing number-runs and chart noise.

    Returns
    -------
    str
        Cleaned text with qualifying prose lines joined by a single space.
        If **all** lines are filtered (pure number-soup), the original text
        is returned unchanged so evidence is never silently emptied.
    """
    if not text:
        return text

    kept: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        alpha_chars = sum(1 for c in stripped if c.isalpha())
        total_chars = len(stripped)
        if (
            alpha_chars >= _CLEAN_MIN_ALPHA_LEN
            and alpha_chars / total_chars >= _CLEAN_MIN_ALPHA_FRAC
        ):
            kept.append(stripped)

    if not kept:
        # Graceful degradation: every line was noise — return original unchanged.
        return text.strip()

    return " ".join(kept)


class MiniLMGroundingChecker:
    """Check whether each draft claim is supported by its cited evidence.

    Parameters
    ----------
    generator:
        Optional Generator used to verify borderline claims.  When None or
        when the generator returns an uninterpretable response, borderline
        claims are marked "uncertain".
    """

    def __init__(self, generator=None) -> None:
        self._generator = generator
        self._embed_model = None
        self._np = None
        self._init_embeddings()

    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------

    def _init_embeddings(self) -> None:
        """Load the MiniLM model via scripts/semantic._try_sentence_transformers."""
        try:
            from semantic import _try_sentence_transformers  # noqa: PLC0415
            name, model, np = _try_sentence_transformers()
            if name is not None:
                self._embed_model = model
                self._np = np
        except Exception:
            pass

    # ------------------------------------------------------------------
    # GroundingChecker protocol
    # ------------------------------------------------------------------

    def check(self, draft, evidence: list) -> object:
        """Check all claims in *draft* against *evidence*.

        Parameters
        ----------
        draft:
            A contracts.Draft.  Only .claims is used.
        evidence:
            The list of EvidenceItem used to produce the draft.

        Returns
        -------
        contracts.GroundingReport
        """
        from cce.contracts import GroundingReport  # local import

        verdicts: list[dict] = []

        for claim_text, ev_indices in draft.claims:
            cited = [evidence[i] for i in ev_indices if i < len(evidence)]

            if not cited:
                verdicts.append(
                    {"claim": claim_text, "verdict": "uncertain", "score": 0.0}
                )
                continue

            score = self._compute_sim(claim_text, cited)

            if score >= _HIGH_SIM:
                verdict = "supported"
            elif score <= _LOW_SIM:
                verdict = "unsupported"
            else:
                # Borderline — ask the generator.
                verdict = self._llm_verify(claim_text, cited)

            verdicts.append({"claim": claim_text, "verdict": verdict, "score": score})

        if verdicts:
            supported = sum(1 for v in verdicts if v["verdict"] == "supported")
            overall = supported / len(verdicts)
        else:
            overall = 1.0

        return GroundingReport(overall=overall, verdicts=verdicts)

    # ------------------------------------------------------------------
    # Similarity helpers
    # ------------------------------------------------------------------

    def _compute_sim(self, claim_text: str, cited_evidence: list) -> float:
        """Return the maximum cosine similarity between claim and any cited chunk."""
        if self._embed_model is not None:
            return self._minilm_sim(claim_text, cited_evidence)
        return self._word_overlap_sim(claim_text, cited_evidence)

    def _minilm_sim(self, claim_text: str, cited_evidence: list) -> float:
        """MiniLM cosine similarity — best match across cited evidence items.

        Evidence texts are cleaned via clean_evidence_text() before encoding
        so that number-runs and chart-noise lines do not dilute the similarity
        score against a meaningful prose claim.
        """
        np = self._np
        texts = [claim_text] + [clean_evidence_text(ev.text) for ev in cited_evidence]
        embeddings = self._embed_model.encode(texts, convert_to_numpy=True)

        claim_emb = embeddings[0]
        ev_embs = embeddings[1:]

        claim_norm = float(np.linalg.norm(claim_emb))
        if claim_norm == 0:
            return 0.0

        best = 0.0
        for ev_emb in ev_embs:
            ev_norm = float(np.linalg.norm(ev_emb))
            if ev_norm == 0:
                continue
            sim = float(np.dot(claim_emb, ev_emb)) / (claim_norm * ev_norm)
            if sim > best:
                best = sim
        return best

    def _word_overlap_sim(self, claim_text: str, cited_evidence: list) -> float:
        """Jaccard token overlap — fallback when sentence-transformers unavailable.

        Evidence texts are cleaned via clean_evidence_text() before tokenising
        so that number-runs and chart-noise lines do not artificially reduce
        the overlap score for prose-matching claims.
        """
        import re

        claim_tokens = set(re.findall(r"\b\w+\b", claim_text.lower()))
        best = 0.0
        for ev in cited_evidence:
            cleaned = clean_evidence_text(ev.text)
            ev_tokens = set(re.findall(r"\b\w+\b", cleaned.lower()))
            union = claim_tokens | ev_tokens
            if not union:
                continue
            sim = len(claim_tokens & ev_tokens) / len(union)
            if sim > best:
                best = sim
        return best

    # ------------------------------------------------------------------
    # LLM verification
    # ------------------------------------------------------------------

    def _llm_verify(self, claim_text: str, cited_evidence: list) -> str:
        """Ask the generator whether the evidence supports the claim.

        Returns "supported", "unsupported", or "uncertain".
        """
        if self._generator is None:
            return "uncertain"

        ev_text = "\n".join(ev.text for ev in cited_evidence)
        system = (
            "You are a fact-checking assistant. "
            "Answer with exactly one word: 'yes', 'no', or 'uncertain'. "
            "Does the evidence support the claim?"
        )
        messages = [
            {
                "role": "user",
                "content": f"Claim: {claim_text}\n\nEvidence:\n{ev_text}",
            }
        ]
        response = self._generator.generate(system, messages).lower()

        if "yes" in response or (
            "support" in response and "not" not in response and "un" not in response
        ):
            return "supported"
        if "no" in response or "not support" in response or "unsupport" in response:
            return "unsupported"
        return "uncertain"
