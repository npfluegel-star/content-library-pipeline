"""cce/backfill.py — bootstrap drafter.db for reward-model training (Cycle B).

Two public functions:

  backfill_rewards(base, generator, n, store, passages) -> int
      Invert real corpus passages to briefs, draft each, score as reward,
      persist brief+draft+final+reward to the capture store.
      Returns the count persisted.

  backfill_eval_labels(base, generator, n, store, topics) -> int
      Draft n topic sections, evaluate on all 5 axes, persist eval_runs rows
      with kind="backfill_eval".  Returns the count persisted.

All parameters that touch external state (generator, store, passages, topics)
are injectable so tests can run deterministically with MockGenerator and
fixture data — no live model, no real corpus required.
"""

import json
import uuid
from datetime import datetime, timezone
from typing import Any

import cce.config as _cfg
from cce.contracts import Brief, Draft, EvidenceItem, Final
from cce.capture import SqliteCaptureStore
from cce.engine import DrafterEngine
from cce.eval import AxisEvaluator
from cce.reward import TypedEditReward
from cce.synthetic import SyntheticGenerator


# ---------------------------------------------------------------------------
# Built-in CVC topic list for backfill_eval_labels
# ---------------------------------------------------------------------------

_DEFAULT_TOPICS = [
    "corporate venture capital strategy and portfolio construction",
    "deep tech innovation investment thesis",
    "climate innovation and strategic CVC partnerships",
    "CVC program maturity and governance",
    "founder-CVC alignment and co-development value",
]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

class _BackfillRetriever:
    """Minimal retriever backed by a fixed list of EvidenceItems.

    Allows DrafterEngine to operate without the real corpus.  Returns the
    provided items for every query (up to *limit*).
    """

    def __init__(self, items: list) -> None:
        self._items = list(items)

    def retrieve(self, query: str, *, limit: int = 8) -> list:
        return list(self._items[:limit])


class _BackfillVoice:
    """Minimal VoiceSpec for backfill — no file I/O required."""

    def system_prompt(self) -> str:
        return (
            "Write in the firm's house voice: practitioner-to-practitioner, "
            "data-driven, evidence-forward. Reference sources inline with [N] markers."
        )

    def exemplars(self, brief: Brief, k: int = 5) -> list:
        return []


class _NullCapture:
    """No-op CaptureStore — prevents DrafterEngine from double-persisting.

    Passed as the ``capture`` argument to DrafterEngine so that
    DrafterEngine.draft() does not write to the store internally;
    backfill_rewards controls all persistence explicitly.
    """

    def save_brief(self, brief) -> None:
        pass

    def save_draft(self, draft, grounding=None) -> None:
        pass

    def save_final(self, final, reward=None) -> None:
        pass

    def pairs(self):
        return iter([])


def _extract_text(passage: Any) -> str:
    """Extract a text string from a passage of any supported type."""
    if isinstance(passage, str):
        return passage
    if isinstance(passage, dict):
        return passage.get("text", "")
    if hasattr(passage, "text"):
        return passage.text
    return str(passage)


def _passage_to_evidence(passage: Any, idx: int = 0) -> EvidenceItem:
    """Wrap a passage in a minimal EvidenceItem for use by the retriever.

    Plain strings and dicts are handled explicitly so that built-in string
    methods (str.title, str.section, etc.) are never mistaken for data attrs.
    """
    text = _extract_text(passage)
    source_path = f"corpus/passage_{idx}"
    title = "Corpus"
    section = "Passage"
    year = ""
    page_no = str(idx)
    score = 1.0

    if isinstance(passage, dict):
        # dicts from build_exemplar_pool have "text" and "source_citation"
        src = passage.get("source_path", "")
        if src:
            source_path = src
        t = passage.get("title", "")
        if t and isinstance(t, str):
            title = t
        sec = passage.get("section", "")
        if sec:
            section = sec
        year = passage.get("year", year) or year
        pno = passage.get("page_no", "")
        if pno:
            page_no = str(pno)
        sc = passage.get("score", None)
        if sc is not None:
            score = float(sc)
    elif not isinstance(passage, str):
        # EvidenceItem or other dataclass-like object — safe to access fields
        src = getattr(passage, "source_path", "")
        if src:
            source_path = src
        t = getattr(passage, "title", "")
        if t and isinstance(t, str):
            title = t
        sec = getattr(passage, "section", "")
        if sec:
            section = sec
        yr = getattr(passage, "year", "")
        if isinstance(yr, str):
            year = yr
        pno = getattr(passage, "page_no", "")
        if pno:
            page_no = str(pno)
        sc = getattr(passage, "score", None)
        if sc is not None:
            score = float(sc)
    # plain str: use defaults (no attributes to extract)

    return EvidenceItem(
        text=text,
        source_path=source_path,
        title=title,
        section=section,
        year=year,
        page_no=page_no,
        score=score,
    )


def _build_brief_from_pair(pair) -> Brief:
    """Build a contracts.Brief from a SyntheticPair's inferred brief dict.

    SyntheticPair.brief is a dict with keys ``topic``, ``kind``, ``params``
    (produced by SyntheticGenerator.invert_briefs).  A fresh UUID is assigned
    as the Brief's id.
    """
    brief_dict = pair.brief or {}
    topic = brief_dict.get("topic", "") or "corporate venture capital"
    # Ensure topic is a plain string (mock output may be a raw hash string)
    if not isinstance(topic, str):
        topic = str(topic)
    return Brief(
        id=str(uuid.uuid4()),
        kind=brief_dict.get("kind", "draft") or "draft",
        topic=topic,
        params=brief_dict.get("params", {}) or {},
    )


def _save_eval_run(store, draft_id: str, axes: dict) -> None:
    """Insert a backfill_eval row into the eval_runs table of *store*."""
    run_id = str(uuid.uuid4())
    now = datetime.now(timezone.utc).isoformat()
    with store._connect() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO eval_runs"
            " (id, kind, target_id, axes_json, metrics_json, judge_model, created_at)"
            " VALUES (?,?,?,?,?,?,?)",
            (
                run_id,
                "backfill_eval",
                draft_id,
                json.dumps(axes),
                json.dumps({}),
                _cfg.LLM_MODEL,
                now,
            ),
        )


# ---------------------------------------------------------------------------
# B2: backfill_rewards
# ---------------------------------------------------------------------------

def backfill_rewards(
    base: str | None = None,
    generator: Any = None,
    n: int = 20,
    store: Any = None,
    passages: list | None = None,
) -> int:
    """Bootstrap drafter.db with (brief, draft, final, reward) tuples.

    For each of up to *n* real corpus passages:

    1. Invert the passage to a brief via SyntheticGenerator.invert_briefs().
    2. Draft a section via DrafterEngine.draft(brief).
    3. Build a Final whose content is the **real** passage (not the draft).
    4. Score the typed-edit reward comparing draft → real passage.
    5. Persist brief + draft + final + reward to the capture store.

    Safe asymmetry is preserved: the positive corpus text becomes the Final,
    not the draft.

    Parameters
    ----------
    base:
        CVC library root.  Consulted only when *passages* is None.
    generator:
        Generator instance.  Defaults to ``make_generator()`` (reads env).
    n:
        Maximum number of passages to process.
    store:
        SqliteCaptureStore instance.  If None, a default one is created
        using ``CVC_DRAFTER_DB``.
    passages:
        Pre-loaded passage list (str, EvidenceItem, or dict with ``"text"``
        key).  When provided the corpus retriever is skipped — useful for
        injecting fixture data in tests.

    Returns
    -------
    int
        Number of (brief, draft, final, reward) tuples persisted.
    """
    from cce.llm import make_generator  # noqa: PLC0415

    if generator is None:
        generator = make_generator()

    if store is None:
        store = SqliteCaptureStore()

    # Load passages from corpus when not injected.
    if passages is None:
        from cce.voicemine import _load_passages, build_exemplar_pool  # noqa: PLC0415
        raw = _load_passages(base or _cfg.BASE)
        pool = build_exemplar_pool(raw, k=n)
        passages = pool  # list of dicts with "text" key

    passages = list(passages)[:n]

    if not passages:
        return 0

    syn = SyntheticGenerator(generator)
    reward_fn = TypedEditReward(generator)

    # Build a retriever backed by the passages so the engine has evidence.
    evidence_items = [_passage_to_evidence(p, i) for i, p in enumerate(passages)]
    retriever = _BackfillRetriever(evidence_items)
    voice = _BackfillVoice()

    # _NullCapture prevents DrafterEngine from writing to the store itself;
    # we control all persistence explicitly below.
    engine = DrafterEngine(retriever, voice, generator, capture=_NullCapture())

    count = 0
    for passage in passages:
        real_text = _extract_text(passage)
        if not real_text.strip():
            continue

        # Step 1: infer the brief that would have produced this passage.
        pairs = syn.invert_briefs([real_text])
        if not pairs:
            continue
        pair = pairs[0]

        # Step 2: build a contracts.Brief from the inferred brief dict.
        brief = _build_brief_from_pair(pair)

        # Step 3: draft a section for this brief.
        draft = engine.draft(brief)

        # Step 4: build Final whose content is the REAL passage.
        final = Final(
            id=str(uuid.uuid4()),
            brief_id=brief.id,
            draft_id=draft.id,
            content=real_text,
            edited_by="backfill",
        )

        # Step 5: score reward (compares draft against real passage).
        reward = reward_fn.score(draft, final)

        # Step 6: persist all four artifacts.
        store.save_brief(brief)
        store.save_draft(draft)
        store.save_final(final, reward)

        count += 1

    return count


# ---------------------------------------------------------------------------
# B3: backfill_eval_labels
# ---------------------------------------------------------------------------

def backfill_eval_labels(
    base: str | None = None,
    generator: Any = None,
    n: int = 20,
    store: Any = None,
    topics: list | None = None,
) -> int:
    """Bootstrap eval_runs with 5-axis evaluations of drafted sections.

    For each of up to *n* topics, drafts a section and runs AxisEvaluator
    to produce scores on all 5 axes (grounding, relevance, voice, insight,
    coherence).  Persists an eval_runs row with ``kind="backfill_eval"``
    and the axes dict in ``axes_json``.

    Parameters
    ----------
    base:
        CVC library root (not consulted when topics are injected).
    generator:
        Generator instance.  Defaults to ``make_generator()`` (reads env).
    n:
        Maximum number of topics to process.
    store:
        SqliteCaptureStore instance.  If None, a default one is created
        using ``CVC_DRAFTER_DB``.
    topics:
        List of topic strings.  If None, ``_DEFAULT_TOPICS`` is used.

    Returns
    -------
    int
        Number of eval_runs rows persisted.
    """
    from cce.llm import make_generator  # noqa: PLC0415

    if generator is None:
        generator = make_generator()

    if store is None:
        store = SqliteCaptureStore()

    if topics is None:
        topics = _DEFAULT_TOPICS

    topics = list(topics)[:n]

    evaluator = AxisEvaluator(generator)
    voice = _BackfillVoice()

    # Empty retriever: engine produces a draft even without corpus evidence.
    retriever = _BackfillRetriever([])
    engine = DrafterEngine(retriever, voice, generator, capture=_NullCapture())

    count = 0
    for topic in topics:
        brief = Brief(
            id=str(uuid.uuid4()),
            kind="draft",
            topic=topic,
            params={},
        )

        draft = engine.draft(brief)

        # Evaluate on all 5 axes using the draft's own evidence list.
        eval_score = evaluator.evaluate(draft, draft.evidence, voice)

        # Persist an eval_runs row with the 5 axes.
        _save_eval_run(store, draft_id=draft.id, axes=eval_score.axes)
        count += 1

    return count
