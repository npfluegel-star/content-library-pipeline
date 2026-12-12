"""Tests for the LikenessModel (C1 reformulation — the working voice signal).

LV2 proved the heuristic voice axis blind; a real-vs-draft classifier separates
real firm finals (label 1) from model drafts (label 0) cleanly. These tests
run fully offline (MiniLM if present, TF-IDF fallback otherwise).
"""
import sqlite3
import sys
import pathlib

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

from cce.reward_model import LikenessModel
from cce.capture import SqliteCaptureStore

# Distinctive, confident house-style prose (label 1).
FINALS = [
    "A venture arm earns its seat by spotting the parent's next market a year before the strategy team does.",
    "Strategic fit, not headline return, is the case that survives a down year.",
    "Sponsor churn and budget freezes are the two things that quietly end most programs.",
    "Portfolio construction in deep tech demands time horizons traditional VC frameworks never anticipated.",
    "The best programs sit close to the business units yet keep the final investment call for themselves.",
    "Pilots that never reach procurement are the most expensive line item nobody tracks.",
    "Founders remember who opened a door in month three; that memory is the real moat.",
    "Our view: a venture arm is an early-warning system first and a fund second.",
]

# Generic, bland corporate prose (label 0).
DRAFTS = [
    "This document provides a comprehensive overview of corporate venture capital and its role.",
    "Organizations leverage a range of approaches to balance financial returns and strategic objectives.",
    "Multiple factors inform program outcomes across the relevant business units and stakeholders.",
    "The executive summary highlights the main conclusions and actionable recommendations herein.",
    "Companies are increasingly focused on innovation to maintain a competitive advantage in markets.",
    "Stakeholder engagement remains a critical component of long-term value creation efforts.",
    "Our analysis indicates significant opportunities for optimization across the enterprise.",
    "The findings underscore the importance of a robust and scalable operating model going forward.",
]


def test_train_and_predict_returns_probabilities():
    lm = LikenessModel().train(FINALS, DRAFTS)
    p_real = lm.predict_likeness(FINALS[0])
    p_draft = lm.predict_likeness(DRAFTS[0])
    assert 0.0 <= p_real <= 1.0
    assert 0.0 <= p_draft <= 1.0


def test_held_out_auc_separates():
    metrics = LikenessModel().held_out_auc(FINALS, DRAFTS)
    # Real-vs-draft is a well-posed, separable problem — AUC should beat chance.
    assert metrics["auc"] >= 0.6, f"AUC {metrics['auc']} should beat chance"
    assert metrics["n_real"] == len(FINALS)
    assert metrics["n_draft"] == len(DRAFTS)


def test_train_requires_both_classes():
    with pytest.raises(ValueError):
        LikenessModel().train(FINALS, [])


def test_save_load_roundtrip(tmp_path):
    lm = LikenessModel().train(FINALS, DRAFTS)
    p = lm.predict_likeness(FINALS[1])
    path = tmp_path / "lk.joblib"
    lm.save(path)
    lm2 = LikenessModel.load(path)
    assert abs(lm2.predict_likeness(FINALS[1]) - p) < 1e-6


def test_export_real_and_drafts(tmp_path):
    db = tmp_path / "d.db"
    SqliteCaptureStore(db_path=str(db))  # creates schema
    conn = sqlite3.connect(str(db))
    conn.execute("INSERT INTO finals (id, content) VALUES ('f1', ?)", (FINALS[0],))
    conn.execute("INSERT INTO finals (id, content) VALUES ('f2', ?)", (FINALS[1],))
    conn.execute("INSERT INTO drafts (id, content) VALUES ('d1', ?)", (DRAFTS[0],))
    conn.commit()
    conn.close()
    finals, drafts = LikenessModel().export_real_and_drafts(db_path=str(db))
    assert len(finals) == 2
    assert len(drafts) == 1


def test_eval_voice_axis_uses_trained_likeness_model(tmp_path, monkeypatch):
    """When a model exists at CVC_LIKENESS_MODEL_PATH, _score_voice uses it."""
    import cce.eval as ev
    from cce.contracts import Draft

    lm = LikenessModel().train(FINALS, DRAFTS)
    path = tmp_path / "lk.joblib"
    lm.save(path)
    monkeypatch.setenv("CVC_LIKENESS_MODEL_PATH", str(path))
    ev._LIKENESS_MODEL = None
    ev._LIKENESS_TRIED = False

    d = Draft(id="x", brief_id="b", content=FINALS[0], model="m", claims=[], evidence=[])
    score = ev._score_voice(d, voice=None)  # voice unused when a likeness model is present
    assert abs(score - lm.predict_likeness(FINALS[0])) < 1e-6
