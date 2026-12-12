"""AnalystEngine — D1, the 'Reason' rung of the Say -> Reason -> Judge -> Foresee ladder.

Where DrafterEngine writes a descriptive section about a topic, AnalystEngine takes
and DEFENDS a position on a question: it leads with a stance, makes the grounded case,
steelmans the counter-view, and lands a conclusion.

It subclasses DrafterEngine to reuse gather/dedupe/claim-extraction/capture, overriding
only the structure and compose prompts to argue rather than summarize.
"""

import uuid

from cce.contracts import Brief, Draft, EvidenceItem
from cce.engine import DrafterEngine


class AnalystEngine(DrafterEngine):
    """Turn a question into a defended position (claim -> case -> counter -> conclusion)."""

    def take_position(self, question: str) -> Draft:
        """Build a position brief for *question* and run the full pipeline.

        Returns a contracts.Draft whose content is a defended position, with
        kind='position' on the persisted brief.
        """
        brief = Brief(
            id=str(uuid.uuid4()),
            kind="position",
            topic=question,
            params={},
        )
        return self.draft(brief)

    # ------------------------------------------------------------------
    # Structure — an argument outline, not a neutral summary.
    # ------------------------------------------------------------------

    def _structure(self, brief: Brief, evidence: list[EvidenceItem]) -> list[dict]:
        if not evidence:
            return [{"text": brief.topic, "evidence_indices": []}]

        ev_summary = "\n".join(
            f"[{i}] {ev.citation}: {ev.text[:150]}"
            for i, ev in enumerate(evidence)
        )
        system = self._voice.system_prompt()
        messages = [
            {
                "role": "user",
                "content": (
                    f"Question: {brief.topic}\n\n"
                    f"Evidence:\n{ev_summary}\n\n"
                    "Outline a DEFENDED POSITION (take a side — not a neutral summary), "
                    "in four parts, each citing evidence with [N] markers:\n"
                    "1. POSITION — the clear stance we take.\n"
                    "2. THE CASE — 2-3 grounded reasons that support it.\n"
                    "3. THE COUNTER — the strongest opposing view, stated fairly (steelman).\n"
                    "4. WHERE WE LAND — the conclusion that survives the counter."
                ),
            }
        ]
        response = self._generator.generate(system, messages)
        return self._parse_outline(response, len(evidence))

    # ------------------------------------------------------------------
    # Compose — argue the position in voice.
    # ------------------------------------------------------------------

    def _compose(
        self,
        brief: Brief,
        evidence: list[EvidenceItem],
        outline: list[dict],
    ) -> tuple[str, list]:
        ev_summary = "\n".join(
            f"[{i}] {ev.citation}: {ev.text[:200]}"
            for i, ev in enumerate(evidence)
        )
        outline_text = "\n".join(f"- {p['text']}" for p in outline)
        system = self._voice.system_prompt()
        messages = [
            {
                "role": "user",
                "content": (
                    f"Question: {brief.topic}\n\n"
                    f"Argument outline:\n{outline_text}\n\n"
                    f"Evidence:\n{ev_summary}\n\n"
                    "Write a DEFENDED POSITION in the firm's voice. Lead with the stance "
                    "(no hedging); make the case with cited evidence [N]; steelman the strongest "
                    "counter-view honestly; close with where we land. Every factual claim cites "
                    "at least one [N]."
                ),
            }
        ]
        content = self._generator.generate(system, messages)
        claims = self._extract_claims(content, evidence)
        return content, claims
