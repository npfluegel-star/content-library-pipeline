"""Tests for T7 — SqliteCaptureStore.

Covers:
  - save_brief / save_draft / save_final round-trip via pairs()
  - drafter.db is independent of library.db
    (deleting or ignoring a library.db does NOT affect drafter.db)
  - pairs() returns correct (brief, draft, final, reward) tuples
  - pairs(kind=...) filters correctly
  - get_brief / get_draft lookup helpers work
"""

import sys
import pathlib
import json
import uuid

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

from cce.contracts import Brief, Draft, EvidenceItem, Final, Reward
from cce.capture import SqliteCaptureStore


# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------

def _make_brief(**kw) -> Brief:
    defaults = dict(id=str(uuid.uuid4()), kind="draft", topic="CVC trends", params={})
    defaults.update(kw)
    return Brief(**defaults)


def _make_evidence() -> list[EvidenceItem]:
    return [
        EvidenceItem(
            text="CVC has grown rapidly.",
            source_path="docs/cvc.pdf",
            title="CVC Overview",
            section="Intro",
            year="2024",
            page_no="1",
            score=0.9,
        )
    ]


def _make_draft(brief_id: str, evidence=None) -> Draft:
    return Draft(
        id=str(uuid.uuid4()),
        brief_id=brief_id,
        content="Corporate venture capital has grown rapidly over the past decade.",
        model="mock",
        claims=[("CVC has grown rapidly", [0])],
        evidence=evidence or _make_evidence(),
    )


def _make_final(brief_id: str, draft_id: str) -> Final:
    return Final(
        id=str(uuid.uuid4()),
        brief_id=brief_id,
        draft_id=draft_id,
        content="Corporate venture capital grew rapidly over the past decade.",
        edited_by="human",
    )


def _make_reward(brief_id: str, draft_id: str) -> Reward:
    return Reward(
        brief_id=brief_id,
        draft_id=draft_id,
        value=0.9,
        components={"cosmetic": 1, "stylistic": 0, "structural": 0, "factual": 0, "additive": 0},
        attribution={"cosmetic": "editor"},
        method="typed_edit_reward",
    )


# ---------------------------------------------------------------------------
# Basic save + read-back
# ---------------------------------------------------------------------------

def test_save_and_pairs_returns_brief_draft(tmp_path):
    """save_brief + save_draft → pairs() yields (brief, draft, None, None)."""
    db_path = str(tmp_path / "drafter.db")
    store = SqliteCaptureStore(db_path=db_path)

    brief = _make_brief(topic="CVC portfolio construction")
    draft = _make_draft(brief.id)

    store.save_brief(brief)
    store.save_draft(draft)

    results = list(store.pairs())
    assert len(results) == 1

    b, d, f, r = results[0]
    assert b.id == brief.id
    assert b.topic == "CVC portfolio construction"
    assert b.kind == "draft"
    assert d.id == draft.id
    assert d.content == draft.content
    assert d.model == "mock"
    assert f is None
    assert r is None


def test_save_full_tuple_via_pairs(tmp_path):
    """Full save_brief + save_draft + save_final(reward) → pairs() yields all 4."""
    db_path = str(tmp_path / "drafter.db")
    store = SqliteCaptureStore(db_path=db_path)

    brief = _make_brief(topic="deep tech CVC strategy")
    draft = _make_draft(brief.id)
    final = _make_final(brief.id, draft.id)
    reward = _make_reward(brief.id, draft.id)

    store.save_brief(brief)
    store.save_draft(draft)
    store.save_final(final, reward)

    results = list(store.pairs())
    assert len(results) == 1

    b, d, f, rw = results[0]
    assert b.id == brief.id
    assert d.id == draft.id
    assert f is not None
    assert f.id == final.id
    assert f.content == final.content
    assert f.edited_by == "human"
    assert rw is not None
    assert abs(rw.value - 0.9) < 1e-6
    assert isinstance(rw.components, dict)
    assert rw.method == "typed_edit_reward"


def test_save_final_without_reward(tmp_path):
    """save_final without a reward stores the final but leaves reward as None."""
    db_path = str(tmp_path / "drafter.db")
    store = SqliteCaptureStore(db_path=db_path)

    brief = _make_brief()
    draft = _make_draft(brief.id)
    final = _make_final(brief.id, draft.id)

    store.save_brief(brief)
    store.save_draft(draft)
    store.save_final(final)

    results = list(store.pairs())
    assert len(results) == 1
    _, _, f, rw = results[0]
    assert f is not None
    assert rw is None


def test_evidence_serialised_and_restored(tmp_path):
    """EvidenceItem list is serialised to JSON and restored correctly."""
    db_path = str(tmp_path / "drafter.db")
    store = SqliteCaptureStore(db_path=db_path)

    ev = EvidenceItem(
        text="Strategic CVC insight.",
        source_path="docs/strat.pdf",
        title="Strategy Doc",
        section="Methods",
        year="2023",
        page_no="42",
        score=0.77,
    )
    brief = _make_brief()
    draft = Draft(
        id=str(uuid.uuid4()),
        brief_id=brief.id,
        content="content",
        model="mock",
        claims=[],
        evidence=[ev],
    )
    store.save_brief(brief)
    store.save_draft(draft)

    _, d, _, _ = list(store.pairs())[0]
    assert len(d.evidence) == 1
    restored = d.evidence[0]
    assert restored.text == ev.text
    assert restored.source_path == ev.source_path
    assert restored.year == ev.year
    assert restored.page_no == ev.page_no
    assert abs(restored.score - ev.score) < 1e-6


def test_claims_serialised_and_restored(tmp_path):
    """Claims list (tuples) survives JSON serialisation round-trip."""
    db_path = str(tmp_path / "drafter.db")
    store = SqliteCaptureStore(db_path=db_path)

    brief = _make_brief()
    claims_in = [("CVC grew quickly", [0]), ("Innovation drove growth", [0, 1])]
    draft = Draft(
        id=str(uuid.uuid4()),
        brief_id=brief.id,
        content="content",
        model="mock",
        claims=claims_in,
        evidence=_make_evidence(),
    )
    store.save_brief(brief)
    store.save_draft(draft)

    _, d, _, _ = list(store.pairs())[0]
    assert len(d.claims) == 2
    assert d.claims[0][0] == "CVC grew quickly"
    assert d.claims[1][1] == [0, 1]


def test_pairs_filters_by_kind(tmp_path):
    """pairs(kind='x') returns only briefs of that kind."""
    db_path = str(tmp_path / "drafter.db")
    store = SqliteCaptureStore(db_path=db_path)

    brief_a = _make_brief(kind="draft", topic="topic A")
    brief_b = _make_brief(kind="summary", topic="topic B")

    draft_a = _make_draft(brief_a.id)
    draft_b = _make_draft(brief_b.id)

    store.save_brief(brief_a)
    store.save_draft(draft_a)
    store.save_brief(brief_b)
    store.save_draft(draft_b)

    draft_pairs = list(store.pairs(kind="draft"))
    assert len(draft_pairs) == 1
    assert draft_pairs[0][0].kind == "draft"

    summary_pairs = list(store.pairs(kind="summary"))
    assert len(summary_pairs) == 1
    assert summary_pairs[0][0].kind == "summary"

    all_pairs = list(store.pairs())
    assert len(all_pairs) == 2


def test_pairs_multiple_drafts_per_brief(tmp_path):
    """A brief with two drafts yields two pairs."""
    db_path = str(tmp_path / "drafter.db")
    store = SqliteCaptureStore(db_path=db_path)

    brief = _make_brief()
    draft1 = _make_draft(brief.id)
    draft2 = _make_draft(brief.id)

    store.save_brief(brief)
    store.save_draft(draft1)
    store.save_draft(draft2)

    results = list(store.pairs())
    assert len(results) == 2
    draft_ids = {d.id for _, d, _, _ in results}
    assert draft1.id in draft_ids
    assert draft2.id in draft_ids


# ---------------------------------------------------------------------------
# get_brief / get_draft helpers
# ---------------------------------------------------------------------------

def test_get_brief_found(tmp_path):
    db_path = str(tmp_path / "drafter.db")
    store = SqliteCaptureStore(db_path=db_path)

    brief = _make_brief(topic="test brief lookup")
    store.save_brief(brief)

    fetched = store.get_brief(brief.id)
    assert fetched is not None
    assert fetched.id == brief.id
    assert fetched.topic == "test brief lookup"


def test_get_brief_not_found(tmp_path):
    db_path = str(tmp_path / "drafter.db")
    store = SqliteCaptureStore(db_path=db_path)
    assert store.get_brief("nonexistent-id") is None


def test_get_draft_found(tmp_path):
    db_path = str(tmp_path / "drafter.db")
    store = SqliteCaptureStore(db_path=db_path)

    brief = _make_brief()
    draft = _make_draft(brief.id)
    store.save_brief(brief)
    store.save_draft(draft)

    fetched = store.get_draft(draft.id)
    assert fetched is not None
    assert fetched.id == draft.id
    assert fetched.content == draft.content


def test_get_draft_not_found(tmp_path):
    db_path = str(tmp_path / "drafter.db")
    store = SqliteCaptureStore(db_path=db_path)
    assert store.get_draft("nonexistent-id") is None


# ---------------------------------------------------------------------------
# Independence from library.db
# ---------------------------------------------------------------------------

def test_drafter_db_independent_of_library_db(tmp_path):
    """drafter.db rows survive deletion or absence of library.db.

    The drafter.db schema lives at CVC_DRAFTER_DB, completely separate
    from $CVC_BASE/db/library.db.  This test proves that:
      1. Records can be saved to drafter.db with no library.db present.
      2. Creating and then deleting a library.db file has no effect on
         the records stored in drafter.db.
    """
    drafter_db = str(tmp_path / "drafter.db")
    store = SqliteCaptureStore(db_path=drafter_db)

    brief = _make_brief(topic="independence test")
    draft = _make_draft(brief.id)
    store.save_brief(brief)
    store.save_draft(draft)

    # Create a fake library.db in a sibling directory (simulating $CVC_BASE/db/)
    lib_dir = tmp_path / "db"
    lib_dir.mkdir()
    library_db = lib_dir / "library.db"
    library_db.write_bytes(b"SQLite format 3\x00")  # fake library.db header

    # Verify records exist before deletion
    results_before = list(store.pairs())
    assert len(results_before) == 1
    assert results_before[0][0].topic == "independence test"

    # Delete the library.db (simulates `make index` rebuilding it)
    library_db.unlink()
    assert not library_db.exists()

    # drafter.db must still contain all records
    results_after = list(store.pairs())
    assert len(results_after) == 1
    assert results_after[0][0].topic == "independence test"
    assert results_after[0][1].id == draft.id


def test_drafter_db_path_is_not_under_cvc_base(tmp_path):
    """drafter.db is created at the specified path, not inside CVC_BASE."""
    drafter_db = str(tmp_path / "drafter.db")
    store = SqliteCaptureStore(db_path=drafter_db)

    import os
    assert os.path.exists(drafter_db)

    # The drafter db path must NOT be under any CVC_BASE default
    import cce.config as cfg
    # cfg.BASE is the library root; drafter.db must be elsewhere
    assert not drafter_db.startswith(cfg.BASE)


def test_empty_store_pairs_returns_nothing(tmp_path):
    """An empty store yields no pairs."""
    db_path = str(tmp_path / "empty.db")
    store = SqliteCaptureStore(db_path=db_path)
    assert list(store.pairs()) == []


def test_idempotent_save_brief(tmp_path):
    """save_brief with the same id twice does not raise (INSERT OR REPLACE)."""
    db_path = str(tmp_path / "drafter.db")
    store = SqliteCaptureStore(db_path=db_path)

    brief = _make_brief(topic="original topic")
    store.save_brief(brief)
    # Re-save with same id — should not raise
    store.save_brief(Brief(id=brief.id, kind="draft", topic="updated topic", params={}))

    fetched = store.get_brief(brief.id)
    assert fetched is not None
    assert fetched.topic == "updated topic"


def test_store_creates_parent_directory(tmp_path):
    """SqliteCaptureStore creates its parent directory on __init__."""
    nested = tmp_path / "nested" / "path" / "drafter.db"
    store = SqliteCaptureStore(db_path=str(nested))
    assert nested.parent.exists()
    assert nested.exists()
