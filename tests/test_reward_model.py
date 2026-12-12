"""Tests for cce/reward_model.py — OFFLINE, no real model or live database.

Uses a synthetic labeled dataset where CVC-term-rich texts get HIGH reward
values (0.75–0.95) and generic / boilerplate texts get LOW reward values
(0.05–0.25).  The vocabulary gap is large enough that TfidfVectorizer + Ridge
reliably learns the signal, satisfying the held-out-eval assertions without
any live model or network access.

Test groups
-----------
* Basic train + predict
* held_out_eval beats constant-mean baseline
* featurize returns numpy arrays
* save / load roundtrip (tmp_path)
* export_training_data against a hand-populated temp drafter.db
* Edge cases (empty train, untrained predict, too-few pairs for eval)
"""

import pathlib
import sqlite3
import sys
import uuid

import numpy as np
import pytest

# Make sure the repo root is importable regardless of CWD.
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

from cce.reward_model import RewardModel


# ---------------------------------------------------------------------------
# Synthetic dataset
# ---------------------------------------------------------------------------

# CVC-term-rich texts → HIGH reward values.
_HIGH_TEXTS = [
    "Strategic value through portfolio construction is core to our CVC mandate. All-weather resilience differentiates our program from traditional VC.",
    "Our portfolio companies benefit from direct access to corporate distribution networks and domain expertise unavailable in financial VC.",
    "All-weather CVC programs maintain conviction through market cycles, deploying capital when strategic alignment is highest.",
    "Portfolio construction in CVC differs fundamentally from traditional VC in alignment, time horizon, and co-development value.",
    "Strategic value creation requires patient capital and conviction that corporate resources compound investment returns.",
    "The fund mandate prioritizes strategic value over pure financial returns, aligning portfolio construction with parent goals.",
    "All-weather resilience is built through portfolio diversification anchored to strategic themes, not market momentum.",
    "CVC programs that endure define their mandate clearly: strategic value first, with financial returns as a natural consequence.",
    "Portfolio companies gain access to procurement channels, talent networks, and domain credibility unavailable to pure financial VC.",
    "Strategic conviction in an all-weather CVC program means holding portfolio positions through short-term market dislocations.",
    "Mandate alignment between the CVC arm and corporate parent is the single greatest predictor of portfolio performance.",
    "CVC strategic value is realized at the intersection of innovation scouting and corporate integration capacity.",
    "All-weather programs distinguish themselves by deploying through downturns, capturing strategic value at compressed valuations.",
    "Portfolio construction discipline requires balancing near-term strategic alignment with long-term return profiles.",
    "Resilient CVC programs treat strategic value and financial return as complementary, not competing, objectives.",
]

# Generic / low-signal texts → LOW reward values.
_LOW_TEXTS = [
    "The market has seen various changes over recent years.",
    "There are many factors to consider when making decisions.",
    "Results may vary depending on circumstances and conditions.",
    "General trends indicate shifting patterns in the broader landscape.",
    "Organizations across industries are exploring different approaches.",
    "It is important to evaluate all relevant considerations carefully.",
    "Various stakeholders have expressed interest in multiple outcomes.",
    "The situation is complex and multifaceted, requiring careful analysis.",
    "Different perspectives exist on the matter under consideration.",
    "Outcomes depend on a wide range of external and internal factors.",
    "Teams are working to understand the implications of recent developments.",
    "There is ongoing discussion about the best path forward.",
    "Decisions will be informed by available data and expert input.",
    "Further evaluation is needed before reaching a definitive conclusion.",
    "The landscape continues to evolve as new information becomes available.",
]


def _build_pairs(n_high: int = 15, n_low: int = 15) -> list[tuple[str, float]]:
    """Build a synthetic labeled dataset with a clear vocabulary-value correlation.

    High texts get reward in [0.75, 0.95]; low texts get reward in [0.05, 0.25].
    """
    pairs: list[tuple[str, float]] = []
    for i, text in enumerate(_HIGH_TEXTS[:n_high]):
        value = 0.75 + (i % 5) * 0.05   # cycles: 0.75, 0.80, 0.85, 0.90, 0.95
        pairs.append((text, value))
    for i, text in enumerate(_LOW_TEXTS[:n_low]):
        value = 0.05 + (i % 5) * 0.05   # cycles: 0.05, 0.10, 0.15, 0.20, 0.25
        pairs.append((text, value))
    return pairs


# ---------------------------------------------------------------------------
# Helpers for export_training_data tests
# ---------------------------------------------------------------------------

_DRAFTER_DDL = """
CREATE TABLE IF NOT EXISTS briefs (
    id TEXT PRIMARY KEY, kind TEXT, topic TEXT, params_json TEXT, created_at TEXT
);
CREATE TABLE IF NOT EXISTS drafts (
    id TEXT PRIMARY KEY, brief_id TEXT, content TEXT, model TEXT,
    claims_json TEXT, evidence_json TEXT, grounding_json TEXT, created_at TEXT
);
CREATE TABLE IF NOT EXISTS finals (
    id TEXT PRIMARY KEY, brief_id TEXT, draft_id TEXT, content TEXT,
    edited_by TEXT, created_at TEXT
);
CREATE TABLE IF NOT EXISTS rewards (
    id TEXT PRIMARY KEY, brief_id TEXT, draft_id TEXT, final_id TEXT,
    value REAL, components_json TEXT, attribution_json TEXT, method TEXT, created_at TEXT
);
"""


def _populate_db(db_path: str, rows: list[tuple[str, float]]) -> None:
    """Insert minimal briefs + drafts + finals + rewards into a temp drafter.db."""
    conn = sqlite3.connect(db_path)
    conn.executescript(_DRAFTER_DDL)
    for content, value in rows:
        brief_id = str(uuid.uuid4())
        draft_id = str(uuid.uuid4())
        final_id = str(uuid.uuid4())
        conn.execute(
            "INSERT INTO briefs (id, kind, topic, params_json, created_at)"
            " VALUES (?,?,?,?,?)",
            (brief_id, "draft", "test topic", "{}", "2024-01-01T00:00:00Z"),
        )
        conn.execute(
            "INSERT INTO drafts"
            " (id, brief_id, content, model, claims_json, evidence_json, grounding_json, created_at)"
            " VALUES (?,?,?,?,?,?,?,?)",
            (draft_id, brief_id, content, "mock", "[]", "[]", None, "2024-01-01T00:00:00Z"),
        )
        conn.execute(
            "INSERT INTO finals (id, brief_id, draft_id, content, edited_by, created_at)"
            " VALUES (?,?,?,?,?,?)",
            (final_id, brief_id, draft_id, content, "human", "2024-01-01T00:00:00Z"),
        )
        conn.execute(
            "INSERT INTO rewards"
            " (id, brief_id, draft_id, final_id, value,"
            "  components_json, attribution_json, method, created_at)"
            " VALUES (?,?,?,?,?,?,?,?,?)",
            (
                str(uuid.uuid4()), brief_id, draft_id, final_id, value,
                "{}", "{}", "manual", "2024-01-01T00:00:00Z",
            ),
        )
    conn.commit()
    conn.close()


# ===========================================================================
# Tests: basic train + predict
# ===========================================================================

def test_train_and_predict_returns_float():
    pairs = _build_pairs()
    model = RewardModel()
    model.train(pairs)
    result = model.predict(pairs[0][0])
    assert isinstance(result, float)


def test_predict_high_text_scores_above_low():
    """A CVC-rich text should be predicted higher than a generic text."""
    pairs = _build_pairs()
    model = RewardModel()
    model.train(pairs)
    high_score = model.predict(_HIGH_TEXTS[0])
    low_score = model.predict(_LOW_TEXTS[0])
    assert high_score > low_score, (
        f"Expected high-text ({high_score:.3f}) > low-text ({low_score:.3f})"
    )


def test_predict_all_return_floats():
    """predict() returns a float for every text in the training set."""
    pairs = _build_pairs()
    model = RewardModel()
    model.train(pairs)
    for text, _ in pairs:
        score = model.predict(text)
        assert isinstance(score, float)


def test_train_returns_self():
    """train() supports method chaining by returning self."""
    model = RewardModel()
    result = model.train(_build_pairs())
    assert result is model


# ===========================================================================
# Tests: featurize
# ===========================================================================

def test_featurize_returns_ndarray():
    """featurize() returns a 2-D numpy array after training."""
    pairs = _build_pairs()
    model = RewardModel()
    model.train(pairs)
    X = model.featurize([_HIGH_TEXTS[0]])
    assert isinstance(X, np.ndarray)
    assert X.ndim == 2
    assert X.shape[0] == 1


def test_featurize_batch_shape():
    """featurize() returns correct shape for a batch of texts."""
    pairs = _build_pairs()
    model = RewardModel()
    model.train(pairs)
    texts = [_HIGH_TEXTS[0], _LOW_TEXTS[0], _HIGH_TEXTS[1]]
    X = model.featurize(texts)
    assert X.shape[0] == 3
    assert X.ndim == 2


def test_featurize_high_low_differ():
    """High-value and low-value texts produce different feature vectors."""
    pairs = _build_pairs()
    model = RewardModel()
    model.train(pairs)
    X_high = model.featurize([_HIGH_TEXTS[0]])
    X_low = model.featurize([_LOW_TEXTS[0]])
    # Feature vectors must not be identical
    assert not np.allclose(X_high, X_low)


# ===========================================================================
# Tests: held_out_eval
# ===========================================================================

def test_held_out_eval_returns_dict_with_required_keys():
    pairs = _build_pairs()
    model = RewardModel()
    metrics = model.held_out_eval(pairs)
    assert isinstance(metrics, dict)
    assert "r2" in metrics
    assert "pearson" in metrics
    assert "baseline_r2" in metrics


def test_held_out_eval_metrics_are_floats():
    pairs = _build_pairs()
    model = RewardModel()
    metrics = model.held_out_eval(pairs)
    assert isinstance(metrics["r2"], float)
    assert isinstance(metrics["pearson"], float)
    assert isinstance(metrics["baseline_r2"], float)


def test_held_out_eval_model_beats_constant_baseline():
    """Trained model must beat the constant-mean baseline (R² > baseline or positive Pearson)."""
    pairs = _build_pairs()
    model = RewardModel()
    metrics = model.held_out_eval(pairs)
    model_beats = (
        metrics["r2"] > metrics["baseline_r2"]
        or metrics["pearson"] > 0
    )
    assert model_beats, (
        f"Model did not beat baseline: "
        f"r2={metrics['r2']:.3f}, pearson={metrics['pearson']:.3f}, "
        f"baseline_r2={metrics['baseline_r2']:.3f}"
    )


def test_held_out_eval_baseline_r2_is_float():
    """baseline_r2 is reported as a finite float (value depends on split)."""
    pairs = _build_pairs()
    model = RewardModel()
    metrics = model.held_out_eval(pairs)
    assert isinstance(metrics["baseline_r2"], float)
    assert not (metrics["baseline_r2"] != metrics["baseline_r2"])  # not NaN


def test_held_out_eval_positive_pearson():
    """Pearson correlation between predictions and true values must be positive."""
    pairs = _build_pairs()
    model = RewardModel()
    metrics = model.held_out_eval(pairs)
    assert metrics["pearson"] > 0, (
        f"Expected positive Pearson r, got {metrics['pearson']:.3f}"
    )


# ===========================================================================
# Tests: save + load roundtrip
# ===========================================================================

def test_save_creates_file(tmp_path):
    pairs = _build_pairs()
    model = RewardModel()
    model.train(pairs)
    model_path = tmp_path / "reward_model.joblib"
    model.save(str(model_path))
    assert model_path.exists()


def test_load_roundtrip_scores_match(tmp_path):
    """Loaded model produces the same predictions as the original."""
    pairs = _build_pairs()
    model = RewardModel()
    model.train(pairs)

    model_path = tmp_path / "rm.joblib"
    model.save(str(model_path))
    loaded = RewardModel.load(str(model_path))

    for text, _ in pairs[:6]:
        orig = model.predict(text)
        restored = loaded.predict(text)
        assert abs(orig - restored) < 1e-6, (
            f"Score mismatch after load: {orig:.6f} vs {restored:.6f}"
        )


def test_load_predict_on_unseen_text(tmp_path):
    """Loaded model can score text that was not in the training set."""
    pairs = _build_pairs()
    model = RewardModel()
    model.train(pairs)

    model_path = tmp_path / "rm2.joblib"
    model.save(str(model_path))
    loaded = RewardModel.load(str(model_path))

    new_text = "Strategic value is paramount in all-weather CVC portfolio construction."
    score = loaded.predict(new_text)
    assert isinstance(score, float)


def test_save_load_path_as_pathlib(tmp_path):
    """save() and load() accept pathlib.Path objects."""
    pairs = _build_pairs()
    model = RewardModel()
    model.train(pairs)

    model_path = tmp_path / "rm_path.joblib"
    model.save(model_path)           # pathlib.Path, not str
    loaded = RewardModel.load(model_path)  # pathlib.Path, not str

    score = loaded.predict(_HIGH_TEXTS[0])
    assert isinstance(score, float)


# ===========================================================================
# Tests: export_training_data
# ===========================================================================

def test_export_training_data_via_db_path(tmp_path):
    """export_training_data returns correct pairs from a tmp drafter.db."""
    db_path = str(tmp_path / "drafter.db")
    seed_rows = [
        ("Strategic value through CVC portfolio construction.", 0.90),
        ("Generic filler text without any specific terms.", 0.10),
    ]
    _populate_db(db_path, seed_rows)

    model = RewardModel()
    pairs = model.export_training_data(db_path=db_path)

    assert len(pairs) == 2
    texts_out = {p[0] for p in pairs}
    values_out = {round(p[1], 6) for p in pairs}

    assert "Strategic value through CVC portfolio construction." in texts_out
    assert "Generic filler text without any specific terms." in texts_out
    assert round(0.90, 6) in values_out
    assert round(0.10, 6) in values_out
    for _, v in pairs:
        assert isinstance(v, float)


def test_export_training_data_multiple_rows(tmp_path):
    """export_training_data handles multiple rows correctly."""
    db_path = str(tmp_path / "multi.db")
    seed_rows = [
        (f"Portfolio text {i} with strategic CVC mandate.", 0.8 + i * 0.02)
        for i in range(5)
    ]
    _populate_db(db_path, seed_rows)

    model = RewardModel()
    pairs = model.export_training_data(db_path=db_path)
    assert len(pairs) == 5


def test_export_training_data_via_store(tmp_path):
    """export_training_data works when given an injected SqliteCaptureStore."""
    from cce.capture import SqliteCaptureStore
    from cce.contracts import Brief, Draft, EvidenceItem, Final, Reward

    db_path = str(tmp_path / "store.db")
    store = SqliteCaptureStore(db_path=db_path)

    brief = Brief(id=str(uuid.uuid4()), kind="draft", topic="CVC", params={})
    draft = Draft(
        id=str(uuid.uuid4()),
        brief_id=brief.id,
        content="Strategic value drives our CVC mandate.",
        model="mock",
        claims=[],
        evidence=[],
    )
    final = Final(
        id=str(uuid.uuid4()),
        brief_id=brief.id,
        draft_id=draft.id,
        content=draft.content,
        edited_by="human",
    )
    reward = Reward(
        brief_id=brief.id,
        draft_id=draft.id,
        value=0.85,
        components={},
        attribution={},
        method="manual",
    )
    store.save_brief(brief)
    store.save_draft(draft)
    store.save_final(final, reward)

    model = RewardModel()
    pairs = model.export_training_data(store=store)

    assert len(pairs) == 1
    assert pairs[0][0] == "Strategic value drives our CVC mandate."
    assert abs(pairs[0][1] - 0.85) < 1e-6


def test_export_training_data_empty_db(tmp_path):
    """export_training_data returns [] when there are no rewards rows."""
    from cce.capture import SqliteCaptureStore
    db_path = str(tmp_path / "empty.db")
    SqliteCaptureStore(db_path=db_path)  # initialises schema, no data

    model = RewardModel()
    pairs = model.export_training_data(db_path=db_path)
    assert pairs == []


def test_export_training_data_missing_db(tmp_path):
    """export_training_data returns [] when the file does not exist."""
    model = RewardModel()
    missing = str(tmp_path / "does_not_exist.db")
    pairs = model.export_training_data(db_path=missing)
    assert pairs == []


def test_export_training_data_store_takes_priority(tmp_path):
    """When both store and db_path are given, store wins."""
    from cce.capture import SqliteCaptureStore
    from cce.contracts import Brief, Draft, Final, Reward

    # Populate a store-backed db with 1 row.
    store_db = str(tmp_path / "store.db")
    store = SqliteCaptureStore(db_path=store_db)
    brief = Brief(id=str(uuid.uuid4()), kind="draft", topic="t", params={})
    draft = Draft(id=str(uuid.uuid4()), brief_id=brief.id,
                  content="store text", model="mock", claims=[], evidence=[])
    final = Final(id=str(uuid.uuid4()), brief_id=brief.id,
                  draft_id=draft.id, content="store text", edited_by="human")
    reward = Reward(brief_id=brief.id, draft_id=draft.id,
                    value=0.7, components={}, attribution={}, method="m")
    store.save_brief(brief)
    store.save_draft(draft)
    store.save_final(final, reward)

    # A separate db_path with 2 rows — should be ignored.
    other_db = str(tmp_path / "other.db")
    _populate_db(other_db, [("text A", 0.1), ("text B", 0.2)])

    model = RewardModel()
    pairs = model.export_training_data(store=store, db_path=other_db)
    assert len(pairs) == 1   # store wins
    assert pairs[0][0] == "store text"


# ===========================================================================
# Tests: edge cases
# ===========================================================================

def test_train_empty_pairs_raises():
    model = RewardModel()
    with pytest.raises((ValueError, Exception)):
        model.train([])


def test_predict_before_train_raises():
    model = RewardModel()
    with pytest.raises(RuntimeError):
        model.predict("some draft text")


def test_held_out_eval_too_few_pairs_raises():
    model = RewardModel()
    with pytest.raises((ValueError, Exception)):
        model.held_out_eval([("text", 0.5)])


def test_held_out_eval_minimum_four_pairs():
    """held_out_eval works with exactly 4 pairs."""
    mini_pairs = [
        ("Strategic value CVC portfolio all-weather mandate.", 0.9),
        ("Corporate venture capital drives innovation and strategic value.", 0.8),
        ("Generic text with no relevant content whatsoever.", 0.1),
        ("Some other filler without any CVC terms or signals.", 0.2),
    ]
    model = RewardModel()
    metrics = model.held_out_eval(mini_pairs, test_size=0.5, random_state=0)
    assert "r2" in metrics
    assert "pearson" in metrics
    assert "baseline_r2" in metrics
