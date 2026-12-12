"""DrafterEngine — the core CCE drafting pipeline.

draft(brief) -> Draft:
  1. gather   — expand brief.topic into 2-3 sub-queries, retrieve each via
                the Retriever, deduplicate evidence by (source_path, page_no).
  2. structure — one Generator call to produce an outline whose points
                reference evidence indices.
  3. compose   — one Generator call to produce the voiced passage with
                inline citations; extract (claim_text, [evidence_idx]) tuples.

Returns a contracts.Draft.  If *grounding* is provided it is stored on the
engine and can be called by the caller; it is not invoked inside draft() to
keep the draft step lightweight.
"""

import re
import uuid

import cce.config as _cfg
from cce.contracts import Brief, Draft, EvidenceItem


class DrafterEngine:
    """Orchestrates gather → structure → compose for a single draft.

    Parameters
    ----------
    retriever:
        Implements the Retriever protocol.
    voice:
        Implements the VoiceSpec protocol.
    generator:
        Implements the Generator protocol.
    grounding:
        Optional GroundingChecker.  Stored but not invoked by draft() —
        the caller decides when to run it.
    capture:
        Optional CaptureStore.  If None (the default), a SqliteCaptureStore
        is created lazily on first use, writing to CVC_DRAFTER_DB.
    """

    def __init__(
        self,
        retriever,
        voice,
        generator,
        grounding=None,
        capture=None,
    ) -> None:
        self._retriever = retriever
        self._voice = voice
        self._generator = generator
        self._grounding = grounding
        self._capture = capture  # None → lazy-create SqliteCaptureStore on first use

    def _get_capture(self):
        """Return the capture store, creating a default one if not set."""
        if self._capture is None:
            from cce.capture import SqliteCaptureStore
            self._capture = SqliteCaptureStore()
        return self._capture

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def draft(self, brief: Brief) -> Draft:
        """Run the full gather → structure → compose pipeline.

        Persists the brief and draft to the CaptureStore (auto-created at
        CVC_DRAFTER_DB when no capture was provided to __init__).

        Parameters
        ----------
        brief:
            The Brief to draft.

        Returns
        -------
        Draft
            A Draft with non-empty content, at least one claim, and the
            deduplicated evidence used.
        """
        evidence = self._gather(brief)
        outline = self._structure(brief, evidence)
        content, claims = self._compose(brief, evidence, outline)

        drft = Draft(
            id=str(uuid.uuid4()),
            brief_id=brief.id,
            content=content,
            model=_cfg.LLM_MODEL,
            claims=claims,
            evidence=evidence,
        )

        capture = self._get_capture()
        capture.save_brief(brief)
        capture.save_draft(drft)

        return drft

    def record_final(self, brief: Brief, draft: Draft, final_text: str):
        """Score the human-edited final text and persist final + reward.

        Parameters
        ----------
        brief:
            The originating Brief.
        draft:
            The Draft that was edited.
        final_text:
            The human-edited content.

        Returns
        -------
        Reward
            A fully-populated Reward vector.
        """
        from cce.contracts import Final
        from cce.reward import TypedEditReward

        final = Final(
            id=str(uuid.uuid4()),
            brief_id=brief.id,
            draft_id=draft.id,
            content=final_text,
            edited_by="user",
        )

        reward_fn = TypedEditReward(self._generator)
        reward = reward_fn.score(draft, final)

        capture = self._get_capture()
        capture.save_final(final, reward)

        return reward

    # ------------------------------------------------------------------
    # Gather
    # ------------------------------------------------------------------

    def _gather(self, brief: Brief) -> list[EvidenceItem]:
        """Expand brief topic to sub-queries, retrieve, and deduplicate."""
        sub_queries = self._expand_topic(brief.topic)

        all_items: list[EvidenceItem] = []
        for query in sub_queries:
            items = self._retriever.retrieve(query, limit=4)
            all_items.extend(items)

        return self._dedupe(all_items)

    def _expand_topic(self, topic: str) -> list[str]:
        """Use the generator to expand topic into 2-3 sub-queries.

        Falls back to simple topic variations when the generator output
        cannot be parsed (e.g. MockGenerator returns a hash).
        """
        system = (
            "Generate exactly 3 distinct sub-queries that together cover the "
            "given topic. Output ONLY the sub-queries, one per line, no "
            "numbering, bullets, or extra text."
        )
        messages = [{"role": "user", "content": f"Topic: {topic}"}]
        response = self._generator.generate(system, messages)

        lines = [l.strip() for l in response.strip().splitlines() if l.strip()]
        # Filter out mock-output artefacts like "[mock:abcd1234]".
        valid_lines = [l for l in lines if not re.match(r"^\[mock:", l)]

        if valid_lines:
            return valid_lines[:3]

        # Fallback: simple variations on the original topic.
        return [topic, f"{topic} trends and data", f"{topic} best practices"]

    # ------------------------------------------------------------------
    # Structure
    # ------------------------------------------------------------------

    def _structure(self, brief: Brief, evidence: list[EvidenceItem]) -> list[dict]:
        """Generate an outline whose points reference evidence indices."""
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
                    f"Topic: {brief.topic}\n\n"
                    f"Evidence:\n{ev_summary}\n\n"
                    "Write a 3-point outline for a report section. "
                    "Each point must cite evidence using [N] index markers."
                ),
            }
        ]
        response = self._generator.generate(system, messages)
        return self._parse_outline(response, len(evidence))

    def _parse_outline(self, response: str, n_evidence: int) -> list[dict]:
        """Parse an LLM outline response into a list of point dicts.

        Each dict has 'text' and 'evidence_indices' (list of ints).
        Falls back to a single generic point if parsing yields nothing.
        """
        lines = [l.strip() for l in response.strip().splitlines() if l.strip()]
        points: list[dict] = []
        for line in lines:
            indices = [
                int(m)
                for m in re.findall(r"\[(\d+)\]", line)
                if int(m) < n_evidence
            ]
            points.append({"text": line, "evidence_indices": indices})

        if not points:
            fallback_indices = list(range(min(n_evidence, 3)))
            points = [{"text": response, "evidence_indices": fallback_indices}]

        return points

    # ------------------------------------------------------------------
    # Compose
    # ------------------------------------------------------------------

    def _compose(
        self,
        brief: Brief,
        evidence: list[EvidenceItem],
        outline: list[dict],
    ) -> tuple[str, list]:
        """Produce a voiced passage and extract (claim, [evidence_idx]) pairs."""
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
                    f"Topic: {brief.topic}\n\n"
                    f"Outline:\n{outline_text}\n\n"
                    f"Evidence:\n{ev_summary}\n\n"
                    "Write a voiced report section based on the outline. "
                    "Cite evidence inline using [N] markers. "
                    "Every factual claim must have at least one citation."
                ),
            }
        ]
        content = self._generator.generate(system, messages)
        claims = self._extract_claims(content, evidence)
        return content, claims

    def _extract_claims(
        self, content: str, evidence: list[EvidenceItem]
    ) -> list[tuple[str, list[int]]]:
        """Extract (claim_text, [evidence_idx]) tuples from *content*.

        Looks for sentences that contain [N] citation markers.  Falls back to
        a single generic claim citing evidence[0] when no citations are found
        (which happens with MockGenerator output).
        """
        claims: list[tuple[str, list[int]]] = []

        # Split on sentence-ending punctuation.
        for sentence in re.split(r"[.!?]+", content):
            sentence = sentence.strip()
            if not sentence:
                continue
            indices = [
                int(m)
                for m in re.findall(r"\[(\d+)\]", sentence)
                if int(m) < len(evidence)
            ]
            if indices:
                # Strip citation markers from the claim text.
                claim_text = re.sub(r"\[\d+\]", "", sentence).strip()
                if claim_text:
                    claims.append((claim_text, indices))

        # Fallback: ensure at least one claim exists when evidence is available.
        if not claims and evidence:
            claim_text = re.sub(r"\[\d+\]", "", content).strip()
            if not claim_text:
                claim_text = "Content derived from retrieved evidence"
            claims = [(claim_text[:200], [0])]

        return claims

    # ------------------------------------------------------------------
    # Deduplication
    # ------------------------------------------------------------------

    @staticmethod
    def _dedupe(items: list[EvidenceItem]) -> list[EvidenceItem]:
        """Deduplicate by (source_path, page_no), keeping highest-score item."""
        index: dict[tuple, int] = {}
        result: list[EvidenceItem] = []
        for item in items:
            key = (item.source_path, item.page_no)
            if key not in index:
                index[key] = len(result)
                result.append(item)
            elif item.score > result[index[key]].score:
                result[index[key]] = item
        return result
