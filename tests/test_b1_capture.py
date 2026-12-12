"""Tests for the B1 ergonomic edit-capture loop (draft --out / record-edit).

Offline / mock: seeds a brief+draft directly, writes an edited file with the id
header, and verifies record-edit turns the edit into a (draft→final→reward) pair.
"""
import argparse
import sys
import pathlib

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

from cce.capture import SqliteCaptureStore
from cce.contracts import Brief, Draft, EvidenceItem, GroundingReport
from cce.cli import _cmd_record_edit


def _seed(store):
    brief = Brief(id="b1", kind="draft", topic="CVC strategic value", params={})
    store.save_brief(brief)
    ev = [EvidenceItem(
        text="Strategic value is the core case for corporate venture capital.",
        source_path="s.pdf", title="T", section="S", year="2024", page_no="1", score=0.9,
    )]
    draft = Draft(
        id="d1", brief_id="b1",
        content="Strategic value drives corporate venture capital decisions today.",
        model="mock",
        claims=[("Strategic value drives CVC.", [0])],
        evidence=ev,
    )
    store.save_draft(draft, GroundingReport(overall=0.8, verdicts=[]))
    return brief, draft


def _final_pairs(store):
    return [p for p in store.pairs() if p[2] is not None and p[3] is not None]


def test_record_edit_captures_reward_from_file(tmp_path, monkeypatch):
    monkeypatch.setenv("CVC_LLM_BACKEND", "mock")
    db = str(tmp_path / "d.db")
    monkeypatch.setenv("CVC_DRAFTER_DB", db)
    store = SqliteCaptureStore(db_path=db)
    _brief, draft = _seed(store)

    f = tmp_path / "edit.md"
    f.write_text(
        f"<!-- cce-draft-id: {draft.id} -->\n"
        f"<!-- edit below -->\n\n"
        f"Strategic value drives corporate venture capital decisions in 2024.\n"
    )
    _cmd_record_edit(argparse.Namespace(file=str(f), draft_id=None))

    pairs = _final_pairs(SqliteCaptureStore(db_path=db))
    assert pairs, "record-edit should have persisted a (draft, final, reward) pair"
    brief, d, final, reward = pairs[0]
    assert "2024" in final.content              # the edited text was captured
    assert "<!-- cce-" not in final.content     # the id header was stripped
    assert reward.components                     # a typed reward vector was scored


def test_record_edit_explicit_draft_id_no_header(tmp_path, monkeypatch):
    monkeypatch.setenv("CVC_LLM_BACKEND", "mock")
    db = str(tmp_path / "d.db")
    monkeypatch.setenv("CVC_DRAFTER_DB", db)
    store = SqliteCaptureStore(db_path=db)
    _brief, draft = _seed(store)

    f = tmp_path / "e.md"
    f.write_text("No header here.\n\nA lightly edited final paragraph about CVC.\n")
    _cmd_record_edit(argparse.Namespace(file=str(f), draft_id=draft.id))

    assert _final_pairs(SqliteCaptureStore(db_path=db)), "explicit --draft-id should work"


def test_record_edit_missing_id_errors(tmp_path, monkeypatch):
    monkeypatch.setenv("CVC_LLM_BACKEND", "mock")
    monkeypatch.setenv("CVC_DRAFTER_DB", str(tmp_path / "d.db"))
    f = tmp_path / "e.md"
    f.write_text("No id header and no --draft-id given.\n")
    with pytest.raises(SystemExit):
        _cmd_record_edit(argparse.Namespace(file=str(f), draft_id=None))
