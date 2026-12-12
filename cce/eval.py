"""AxisEvaluator — 5-axis LLM judge with deterministic heuristic scorers.

Axes
----
grounding   Mean cosine similarity of each draft claim vs its cited evidence
            (MiniLM if available, Jaccard fallback).
relevance   Overlap between draft vocabulary and evidence vocabulary.
voice       Cosine similarity of draft text to voice exemplars.
insight     Structural heuristic: assertion-density (non-hedge sentences).
coherence   Structural heuristic: sentence-length variance (lower = more
            coherent) and presence of connective transitions.

The LLM judge augments these when a real backend is present; the heuristics
make mock-backend tests meaningful — a real positive scores higher than its
degraded negative on the targeted axis.

Classes
-------
AxisEvaluator(generator)
    evaluate(draft, evidence, voice) -> EvalScore

build_gold(base, generator) -> list[dict]
    Corpus positives + synthetic negatives with known labels.

JudgeCalibration
    score(gold, evaluator) -> dict  (agreement / ECE / Brier)
    Persists an eval_runs row (kind="judge_calibration") to SqliteCaptureStore.
"""

import math
import os
import re
import sys
import uuid
from datetime import datetime, timezone
from typing import Any

import cce.config as _cfg

# Insert scripts/ on sys.path so sentence-transformer helpers are reachable.
_SCRIPTS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "scripts",
)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)


# ---------------------------------------------------------------------------
# Embedding helper (shared MiniLM — load once)
# ---------------------------------------------------------------------------

_embed_model = None
_np = None
_embeddings_tried = False


def _init_embeddings():
    global _embed_model, _np, _embeddings_tried
    if _embeddings_tried:
        return
    _embeddings_tried = True
    try:
        from semantic import _try_sentence_transformers  # noqa: PLC0415
        name, model, np_mod = _try_sentence_transformers()
        if name is not None:
            _embed_model = model
            _np = np_mod
    except Exception:
        pass


def _cosine(a, b, np_mod) -> float:
    """Cosine similarity between two numpy 1-D arrays."""
    na = float(np_mod.linalg.norm(a))
    nb = float(np_mod.linalg.norm(b))
    if na == 0 or nb == 0:
        return 0.0
    return float(np_mod.dot(a, b)) / (na * nb)


def _embed_texts(texts: list[str]):
    """Return numpy matrix of embeddings, or None if model unavailable."""
    _init_embeddings()
    if _embed_model is None or not texts:
        return None
    return _embed_model.encode(texts, convert_to_numpy=True)


# ---------------------------------------------------------------------------
# Jaccard fallback
# ---------------------------------------------------------------------------

def _jaccard(a: str, b: str) -> float:
    ta = set(re.findall(r"\b\w+\b", a.lower()))
    tb = set(re.findall(r"\b\w+\b", b.lower()))
    if not ta and not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


# ---------------------------------------------------------------------------
# Individual heuristic scorers
# ---------------------------------------------------------------------------

_HEDGE_WORDS = {
    "maybe", "perhaps", "might", "could", "possibly", "possible", "generally",
    "often", "sometimes", "tend", "tends", "suggest", "suggests",
    "appear", "appears", "seem", "seems", "likely", "unlikely",
    "however", "although", "despite", "nevertheless", "nonetheless",
    "various", "potential", "potentially", "typically", "usually", "may",
    "considerations", "aspects", "factors", "circumstances", "relevant",
}

_CONNECTIVES = {
    "therefore", "thus", "hence", "consequently", "because", "since",
    "however", "moreover", "furthermore", "additionally", "finally",
    "first", "second", "third", "also", "additionally",
}


def _score_grounding(draft, evidence: list) -> float:
    """Mean max-cosine of each claim text vs its cited evidence.

    Falls back to Jaccard when MiniLM is unavailable.
    """
    if not draft.claims or not evidence:
        return 0.5

    scores = []
    _init_embeddings()

    for claim_text, ev_indices in draft.claims:
        cited = [evidence[i] for i in ev_indices if i < len(evidence)]
        if not cited:
            scores.append(0.0)
            continue

        if _embed_model is not None:
            texts = [claim_text] + [ev.text for ev in cited]
            embs = _embed_model.encode(texts, convert_to_numpy=True)
            claim_emb = embs[0]
            best = max(max(0.0, _cosine(claim_emb, embs[j + 1], _np)) for j in range(len(cited)))
        else:
            best = max(_jaccard(claim_text, ev.text) for ev in cited)

        scores.append(min(1.0, max(0.0, best)))

    return sum(scores) / len(scores)


def _score_relevance(draft, evidence: list) -> float:
    """Vocabulary overlap between draft content and all evidence texts."""
    if not evidence:
        return 0.5
    all_ev = " ".join(ev.text for ev in evidence)
    return _jaccard(draft.content, all_ev)


_LIKENESS_MODEL = None
_LIKENESS_TRIED = False


def _get_likeness_model():
    """Lazily load a trained LikenessModel from CVC_LIKENESS_MODEL_PATH, once.

    Returns None when no model file exists — callers then fall back to the
    heuristic. This is the LV2 fix: a trained real-vs-draft classifier replaces
    the blind embedding-cosine voice axis when one has been trained.
    """
    global _LIKENESS_MODEL, _LIKENESS_TRIED
    if _LIKENESS_TRIED:
        return _LIKENESS_MODEL
    _LIKENESS_TRIED = True
    try:
        import os as _os
        from cce.reward_model import LikenessModel  # lazy: avoid circular import
        path = _os.environ.get("CVC_LIKENESS_MODEL_PATH") or _cfg.LIKENESS_MODEL_PATH
        if path and _os.path.exists(_os.path.expanduser(path)):
            _LIKENESS_MODEL = LikenessModel.load(_os.path.expanduser(path))
    except Exception:
        _LIKENESS_MODEL = None
    return _LIKENESS_MODEL


def _score_voice(draft, voice) -> float:
    """Voice score.

    Prefers a trained firm-likeness classifier (the LV2 fix) when one
    exists at CVC_LIKENESS_MODEL_PATH; otherwise falls back to embedding-cosine
    similarity of the draft to the voice exemplars (Jaccard if MiniLM absent).
    """
    # Trained likeness model overrides the (blind) heuristic when present.
    lm = _get_likeness_model()
    if lm is not None:
        try:
            return min(1.0, max(0.0, lm.predict_likeness(draft.content)))
        except Exception:
            pass

    from cce.contracts import Brief as _Brief  # avoid circular at module load
    # Build a minimal brief to call exemplars()
    dummy_brief = _Brief(id="x", kind="eval", topic=draft.content[:100], params={})
    exemplars = voice.exemplars(dummy_brief, k=5)
    if not exemplars:
        return 0.5

    ex_texts = [e.text if hasattr(e, "text") else str(e) for e in exemplars]

    _init_embeddings()
    if _embed_model is not None:
        embs = _embed_model.encode([draft.content] + ex_texts, convert_to_numpy=True)
        draft_emb = embs[0]
        ex_embs = embs[1:]
        best = max(_cosine(draft_emb, ex_embs[i], _np) for i in range(len(ex_texts)))
        return min(1.0, max(0.0, best))
    else:
        all_ex = " ".join(ex_texts)
        return _jaccard(draft.content, all_ex)


def _score_insight(draft) -> float:
    """Assertion-density: fraction of sentences that contain zero hedge/vague words.

    Higher = more opinionated/insightful.  A sentence must be completely free of
    the hedge word vocabulary to count as an assertive, insightful sentence.
    """
    sentences = [s.strip() for s in re.split(r"[.!?\n]+", draft.content) if s.strip()]
    if not sentences:
        return 0.5
    non_hedge = 0
    for s in sentences:
        words = set(re.findall(r"\b\w+\b", s.lower()))
        if not words & _HEDGE_WORDS:  # zero hedge words → assertive
            non_hedge += 1
    return non_hedge / len(sentences)


def _score_coherence(draft) -> float:
    """Structural coherence: connective presence + low sentence-length variance.

    Score is in [0, 1]:
    - 0.5 base
    + 0.1 per connective found (capped at +0.3)
    - 0.1 if sentence-length variance is very high (all sentences wildly different)
    """
    sentences = [s.strip() for s in re.split(r"[.!?\n]+", draft.content) if s.strip()]
    if not sentences:
        return 0.5

    # Connective presence
    all_words = set(re.findall(r"\b\w+\b", draft.content.lower()))
    connective_count = len(all_words & _CONNECTIVES)
    connective_bonus = min(0.3, connective_count * 0.1)

    # Sentence-length variance penalty
    lens = [len(re.findall(r"\b\w+\b", s)) for s in sentences]
    if len(lens) > 1:
        mean_len = sum(lens) / len(lens)
        variance = sum((l - mean_len) ** 2 for l in lens) / len(lens)
        # Penalise very high variance (> 100 word^2)
        variance_penalty = 0.1 if variance > 100 else 0.0
    else:
        variance_penalty = 0.0

    return min(1.0, max(0.0, 0.5 + connective_bonus - variance_penalty))


# ---------------------------------------------------------------------------
# AxisEvaluator
# ---------------------------------------------------------------------------

class AxisEvaluator:
    """5-axis evaluator implementing the Evaluator protocol.

    Parameters
    ----------
    generator:
        Any object implementing the Generator protocol.  Used for optional
        LLM judge augmentation on non-mock backends.  The heuristic scorers
        always run and produce meaningful scores with any backend.
    """

    AXES = ("grounding", "relevance", "voice", "insight", "coherence")

    def __init__(self, generator: Any) -> None:
        self._generator = generator

    # ------------------------------------------------------------------
    # Evaluator protocol
    # ------------------------------------------------------------------

    def evaluate(self, draft, evidence: list, voice) -> object:
        """Evaluate *draft* on all 5 axes.

        Parameters
        ----------
        draft:
            contracts.Draft
        evidence:
            list[EvidenceItem]
        voice:
            VoiceSpec

        Returns
        -------
        contracts.EvalScore
            axes = {grounding, relevance, voice, insight, coherence} (floats in [0,1])
            rationale = {axis: str, ...}
        """
        from cce.contracts import EvalScore

        g = _score_grounding(draft, evidence)
        r = _score_relevance(draft, evidence)
        v = _score_voice(draft, voice)
        i = _score_insight(draft)
        c = _score_coherence(draft)

        axes = {
            "grounding": min(1.0, max(0.0, g)),
            "relevance": min(1.0, max(0.0, r)),
            "voice": min(1.0, max(0.0, v)),
            "insight": min(1.0, max(0.0, i)),
            "coherence": min(1.0, max(0.0, c)),
        }

        # LLM augmentation for non-mock backends
        if _cfg.LLM_BACKEND != "mock":
            axes = self._llm_augment(draft, evidence, voice, axes)

        rationale = {ax: self._rationale(ax, axes[ax]) for ax in self.AXES}

        return EvalScore(axes=axes, rationale=rationale)

    # ------------------------------------------------------------------
    # LLM augmentation (non-mock only)
    # ------------------------------------------------------------------

    def _llm_augment(self, draft, evidence, voice, base_axes: dict) -> dict:
        """Ask the LLM for per-axis scores and blend with heuristic scores."""
        ev_text = "\n".join(f"[{i}] {ev.text[:150]}" for i, ev in enumerate(evidence))
        system = (
            "You are a writing quality evaluator. Score the draft on each axis "
            "from 0.0 to 1.0. Reply with exactly 5 lines in this format:\n"
            "grounding: <float>\nrelevance: <float>\nvoice: <float>\n"
            "insight: <float>\ncoherence: <float>"
        )
        user = (
            f"Draft:\n{draft.content[:800]}\n\n"
            f"Evidence:\n{ev_text[:1000]}"
        )
        try:
            response = self._generator.generate(system, [{"role": "user", "content": user}])
            llm_scores = self._parse_llm_scores(response)
            # Blend: 50% heuristic + 50% LLM when both are available
            blended = {}
            for ax in self.AXES:
                if ax in llm_scores:
                    blended[ax] = 0.5 * base_axes[ax] + 0.5 * llm_scores[ax]
                else:
                    blended[ax] = base_axes[ax]
            return blended
        except Exception:
            return base_axes

    @staticmethod
    def _parse_llm_scores(response: str) -> dict:
        """Parse axis scores from the LLM response."""
        scores = {}
        pattern = re.compile(
            r"(grounding|relevance|voice|insight|coherence)\s*[:=]\s*([0-9.]+)",
            re.IGNORECASE,
        )
        for m in pattern.finditer(response):
            try:
                scores[m.group(1).lower()] = max(0.0, min(1.0, float(m.group(2))))
            except ValueError:
                pass
        return scores

    @staticmethod
    def _rationale(axis: str, score: float) -> str:
        tier = "strong" if score >= 0.6 else ("moderate" if score >= 0.35 else "weak")
        return f"{axis}={score:.3f} ({tier})"


# ---------------------------------------------------------------------------
# build_gold
# ---------------------------------------------------------------------------

def build_gold(base: str | None = None, generator=None) -> list[dict]:
    """Build a gold evaluation set.

    Returns a list of dicts, each with:
        "label"    : "positive" or "negative"
        "axis"     : axis the negative fails (or "" for positives)
        "positive" : real passage text
        "negative" : degraded text or None
        "pair"     : the SyntheticPair object

    Parameters
    ----------
    base:
        CVC library root.  Defaults to CVC_BASE.  Ignored when the retriever
        is unavailable (test environments without the real library).
    generator:
        Generator instance.  Defaults to make_generator().
    """
    from cce.llm import make_generator
    from cce.synthetic import SyntheticGenerator

    if generator is None:
        generator = make_generator()

    syn = SyntheticGenerator(generator)

    passages = _load_passages_for_gold(base or _cfg.BASE)

    if not passages:
        # Fallback: use a small hard-coded set so tests work without the library
        passages = _FALLBACK_PASSAGES

    gold: list[dict] = []

    for passage_text in passages:
        # Positive: real passage
        pos_pair = syn.invert_briefs([passage_text])[0]
        gold.append({
            "label": "positive",
            "axis": "",
            "positive": pos_pair.positive,
            "negative": None,
            "pair": pos_pair,
        })

        # Negatives: one per degradable axis
        for axis in ("voice", "grounding", "insight"):
            neg_pair = syn.degrade(passage_text, axis)
            neg_pair = syn.quality_gate(neg_pair)
            gold.append({
                "label": "negative",
                "axis": axis,
                "positive": neg_pair.positive,
                "negative": neg_pair.negative,
                "pair": neg_pair,
            })

    return gold


def _load_passages_for_gold(base: str) -> list[str]:
    """Load a small set of passages from the CVC library."""
    try:
        from cce.adapters.cvc_retriever import CVCRetriever  # noqa: PLC0415
        retriever = CVCRetriever(base=base)
        items = retriever.retrieve("corporate venture capital strategy", limit=5)
        return [item.text for item in items if item.text.strip()]
    except Exception:
        return []


# Hard-coded fallback when the real library is absent (for offline tests)
_FALLBACK_PASSAGES = [
    (
        "Corporate venture capital has matured into a central pillar of enterprise "
        "innovation strategy, yet structural tensions between financial return and "
        "strategic value remain largely unresolved across the industry."
    ),
    (
        "Portfolio construction in CVC differs fundamentally from traditional VC "
        "in alignment and time horizon. A company that exits below return threshold "
        "but delivers five years of co-development value is, by most CVC mandates, "
        "a success."
    ),
    (
        "The most durable CVC programs treat their corporate parent not as a "
        "constraint but as the single most differentiated asset on the cap table: "
        "distribution reach, procurement relationships, and domain credibility that "
        "no financial VC can replicate."
    ),
]


# ---------------------------------------------------------------------------
# JudgeCalibration
# ---------------------------------------------------------------------------

class JudgeCalibration:
    """Calibrate the AxisEvaluator against a gold set.

    Computes:
        agreement   fraction of items where the judge's binary prediction
                    matches the known label (positive=1, negative=0)
        ECE         Expected Calibration Error (10-bin)
        Brier       Brier score (mean squared error of probability vs label)

    Persists an eval_runs row (kind="judge_calibration") to SqliteCaptureStore.

    Parameters
    ----------
    evaluator:
        An AxisEvaluator instance.
    voice:
        A VoiceSpec instance (used to call evaluator.evaluate).
    store:
        SqliteCaptureStore instance.  If None, a default one is created.
    """

    def __init__(self, evaluator: AxisEvaluator, voice, store=None) -> None:
        self._evaluator = evaluator
        self._voice = voice
        self._store = store

    def _get_store(self):
        if self._store is None:
            from cce.capture import SqliteCaptureStore
            self._store = SqliteCaptureStore()
        return self._store

    def score(self, gold: list[dict]) -> dict:
        """Score all gold items and compute calibration metrics.

        Parameters
        ----------
        gold:
            Output of build_gold().

        Returns
        -------
        dict with keys:
            agreement  float in [0,1]
            ece        float >= 0
            brier      float in [0,1]
            n          int (number of items scored)
        """
        from cce.contracts import Draft, EvidenceItem  # noqa: PLC0415

        predictions = []   # (prob, label_int)  — label 1=positive, 0=negative
        correct = 0

        for item in gold:
            label = 1 if item["label"] == "positive" else 0
            text = item["positive"] if label == 1 else (item["negative"] or item["positive"])

            # Wrap the passage in a minimal Draft for evaluate()
            draft = Draft(
                id=str(uuid.uuid4()),
                brief_id="gold",
                content=text,
                model="gold",
                claims=[(text[:200], [0])],
                evidence=[EvidenceItem(
                    text=item["positive"],
                    source_path="gold",
                    title="Gold",
                    section="Gold",
                    year="",
                    page_no="0",
                    score=1.0,
                )],
            )
            evidence = draft.evidence

            eval_score = self._evaluator.evaluate(draft, evidence, self._voice)
            axis = item.get("axis") or "grounding"
            if not axis:
                axis = "grounding"

            # Use the targeted axis score as the probability
            prob = eval_score.axes.get(axis, 0.5)

            # Binary prediction: prob >= 0.5 → positive
            predicted = 1 if prob >= 0.5 else 0
            if predicted == label:
                correct += 1

            predictions.append((prob, label))

        n = len(predictions)
        if n == 0:
            metrics = {"agreement": 0.0, "ece": 0.0, "brier": 0.0, "n": 0}
        else:
            agreement = correct / n
            ece = _compute_ece(predictions)
            brier = _compute_brier(predictions)
            metrics = {
                "agreement": agreement,
                "ece": ece,
                "brier": brier,
                "n": n,
            }

        # Persist to eval_runs
        store = self._get_store()
        _save_eval_run(store, kind="judge_calibration", metrics=metrics)

        return metrics


# ---------------------------------------------------------------------------
# Calibration metric helpers
# ---------------------------------------------------------------------------

def _compute_ece(predictions: list[tuple[float, int]], n_bins: int = 10) -> float:
    """Expected Calibration Error (uniform-width bins)."""
    if not predictions:
        return 0.0
    bins = [[] for _ in range(n_bins)]
    for prob, label in predictions:
        idx = min(int(prob * n_bins), n_bins - 1)
        bins[idx].append((prob, label))

    ece = 0.0
    n = len(predictions)
    for b in bins:
        if not b:
            continue
        mean_conf = sum(p for p, _ in b) / len(b)
        mean_acc = sum(l for _, l in b) / len(b)
        ece += (len(b) / n) * abs(mean_conf - mean_acc)
    return ece


def _compute_brier(predictions: list[tuple[float, int]]) -> float:
    """Brier score: mean squared error of probability vs binary label."""
    if not predictions:
        return 0.0
    return sum((p - l) ** 2 for p, l in predictions) / len(predictions)


def _save_eval_run(store, kind: str, metrics: dict) -> None:
    """Insert an eval_runs row into the capture store."""
    import json
    run_id = str(uuid.uuid4())
    now = datetime.now(timezone.utc).isoformat()
    with store._connect() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO eval_runs"
            " (id, kind, target_id, axes_json, metrics_json, judge_model, created_at)"
            " VALUES (?,?,?,?,?,?,?)",
            (
                run_id,
                kind,
                "",
                json.dumps({}),
                json.dumps(metrics),
                _cfg.LLM_MODEL,
                now,
            ),
        )


# ---------------------------------------------------------------------------
# eval_gold — frozen gold set persistence
# ---------------------------------------------------------------------------

_DDL_EVAL_GOLD = (
    "CREATE TABLE IF NOT EXISTS eval_gold ("
    "    id            TEXT PRIMARY KEY,"
    "    version       TEXT,"
    "    label         TEXT,"
    "    axis          TEXT,"
    "    positive_text TEXT,"
    "    negative_text TEXT,"
    "    created_at    TEXT"
    ");"
)


def _ensure_eval_gold_table(store) -> None:
    """Create the eval_gold table in the store's database if it does not exist."""
    with store._connect() as conn:
        conn.execute(_DDL_EVAL_GOLD)


def freeze_gold(gold: list[dict], store, version: str | None = None) -> str:
    """Persist a versioned gold set to the eval_gold table.

    Parameters
    ----------
    gold:
        list of dicts from build_gold() — each must have keys:
        ``label``, ``axis``, ``positive``, ``negative``.
    store:
        SqliteCaptureStore instance.
    version:
        Version tag for this frozen set.  Defaults to a UTC timestamp
        plus a short random suffix.  The version is the primary handle
        used by load_frozen_gold().

    Returns
    -------
    str
        The version tag written to the database.
    """
    if version is None:
        now = datetime.now(timezone.utc)
        version = now.strftime("%Y%m%dT%H%M%S") + "-" + str(uuid.uuid4())[:8]

    _ensure_eval_gold_table(store)

    now_str = datetime.now(timezone.utc).isoformat()
    with store._connect() as conn:
        for item in gold:
            conn.execute(
                "INSERT INTO eval_gold"
                " (id, version, label, axis, positive_text, negative_text, created_at)"
                " VALUES (?,?,?,?,?,?,?)",
                (
                    str(uuid.uuid4()),
                    version,
                    item["label"],
                    item.get("axis", ""),
                    item["positive"],
                    item.get("negative"),
                    now_str,
                ),
            )

    return version


def load_frozen_gold(store, version: str | None = None) -> list[dict]:
    """Load a frozen gold set from the eval_gold table.

    Parameters
    ----------
    store:
        SqliteCaptureStore instance.
    version:
        Version tag to filter by.  If None, all rows are returned
        regardless of version.

    Returns
    -------
    list[dict]
        Each dict has keys: ``label``, ``axis``, ``positive``,
        ``negative``, ``pair`` (always None — the SyntheticPair object
        is not persisted).
    """
    _ensure_eval_gold_table(store)

    with store._connect() as conn:
        if version is not None:
            rows = conn.execute(
                "SELECT label, axis, positive_text, negative_text"
                " FROM eval_gold WHERE version=?",
                (version,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT label, axis, positive_text, negative_text FROM eval_gold",
            ).fetchall()

    return [
        {
            "label": row["label"],
            "axis": row["axis"],
            "positive": row["positive_text"],
            "negative": row["negative_text"],
            "pair": None,   # SyntheticPair is not persisted
        }
        for row in rows
    ]


# ---------------------------------------------------------------------------
# eval_report — per-axis positive-vs-negative discrimination
# ---------------------------------------------------------------------------

def eval_report(
    frozen_gold: list[dict],
    evaluator: "AxisEvaluator",
    voice,
) -> dict:
    """Compute per-axis positive-vs-negative discrimination.

    For each axis that has labeled negative examples (``voice``,
    ``grounding``, ``insight``, …), evaluates both the positive text
    and the degraded negative text on that axis and computes:

        discrimination[axis] = mean(positive scores) − mean(negative scores)

    A positive value indicates the evaluator correctly separates real
    passages from their degraded counterparts on that axis.

    Parameters
    ----------
    frozen_gold:
        list of gold dicts — output of build_gold() or load_frozen_gold().
        Each dict requires: ``label``, ``axis``, ``positive``, ``negative``.
    evaluator:
        AxisEvaluator instance.
    voice:
        VoiceSpec instance (used by the voice-axis scorer).

    Returns
    -------
    dict[str, float]
        Keys are axis names for which negatives exist; values are the
        per-axis discrimination scores (positive = correct separation).
    """
    from cce.contracts import Draft, EvidenceItem  # noqa: PLC0415

    # axis → {"pos": [...], "neg": [...]}
    axis_scores: dict[str, dict[str, list[float]]] = {}

    for item in frozen_gold:
        if item["label"] != "negative":
            continue
        axis = item.get("axis", "")
        if not axis:
            continue
        neg_text = item.get("negative")
        if neg_text is None:
            continue

        pos_text = item["positive"]

        if axis not in axis_scores:
            axis_scores[axis] = {"pos": [], "neg": []}

        # Shared evidence: the positive (real) passage text.
        evidence = [
            EvidenceItem(
                text=pos_text,
                source_path="gold",
                title="Gold",
                section="Gold",
                year="",
                page_no="0",
                score=1.0,
            )
        ]

        # Evaluate positive text on the targeted axis.
        pos_draft = Draft(
            id=str(uuid.uuid4()),
            brief_id="gold",
            content=pos_text,
            model="gold",
            claims=[(pos_text[:200], [0])],
            evidence=evidence,
        )
        pos_eval = evaluator.evaluate(pos_draft, evidence, voice)
        axis_scores[axis]["pos"].append(pos_eval.axes.get(axis, 0.5))

        # Evaluate negative text on the targeted axis.
        # For grounding, the negative's claim is checked against the
        # positive evidence — low overlap means a low grounding score.
        neg_draft = Draft(
            id=str(uuid.uuid4()),
            brief_id="gold",
            content=neg_text,
            model="gold",
            claims=[(neg_text[:200], [0])],
            evidence=evidence,
        )
        neg_eval = evaluator.evaluate(neg_draft, evidence, voice)
        axis_scores[axis]["neg"].append(neg_eval.axes.get(axis, 0.5))

    report: dict[str, float] = {}
    for axis, scores in axis_scores.items():
        if scores["pos"] and scores["neg"]:
            mean_pos = sum(scores["pos"]) / len(scores["pos"])
            mean_neg = sum(scores["neg"]) / len(scores["neg"])
            report[axis] = mean_pos - mean_neg

    return report
