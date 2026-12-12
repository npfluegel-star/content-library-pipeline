"""Tests for T9 — CLI round-trip: draft → record-final → pairs.

Drives the three CLI subcommands end-to-end with:
  - CVC_LLM_BACKEND=mock (no network, no real model)
  - CVC_DRAFTER_DB set to a pytest tmp_path (isolated from real ~/.cvc-drafter/)
  - CVCRetriever patched to return a fixture corpus (no real library needed)
  - FirmVoice patched to avoid voice-file loading (no mined guide needed)

Verifies:
  - draft subcommand persists brief + draft and prints draft_id
  - record-final subcommand persists final + reward
  - pairs subcommand yields the full tuple with all fields populated
  - The pair returned by pairs() matches the brief topic drafted earlier
"""

import re
import sys
import uuid
import pathlib

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

from cce.contracts import EvidenceItem
from cce.cli import main


# ---------------------------------------------------------------------------
# Fake adapters
# ---------------------------------------------------------------------------

_FIXTURE_EVIDENCE = [
    EvidenceItem(
        text="Corporate venture capital has grown rapidly over the past decade.",
        source_path="docs/cvc.pdf",
        title="CVC Overview 2024",
        section="Introduction",
        year="2024",
        page_no="1",
        score=0.9,
    ),
    EvidenceItem(
        text="Silicon Valley leads CVC investment globally.",
        source_path="docs/sv.pdf",
        title="Silicon Valley Report",
        section="Markets",
        year="2023",
        page_no="7",
        score=0.85,
    ),
]


class _FakeRetriever:
    def retrieve(self, query, *, limit=8):
        return _FIXTURE_EVIDENCE[:limit]


class _FakeVoice:
    def system_prompt(self):
        return "Write in the firm's house voice."

    def exemplars(self, brief, k=5):
        return []


# ---------------------------------------------------------------------------
# Test helpers
# ---------------------------------------------------------------------------

def _parse_draft_id(stdout: str) -> str:
    """Extract draft_id from draft subcommand output."""
    m = re.search(r"draft_id:\s*(\S+)", stdout)
    assert m, f"Could not find 'draft_id: <uuid>' in output:\n{stdout}"
    return m.group(1)


# ---------------------------------------------------------------------------
# Round-trip test
# ---------------------------------------------------------------------------

def test_draft_record_final_pairs_roundtrip(tmp_path, monkeypatch, capsys):
    """Full CLI round-trip: draft → record-final → pairs."""
    # -- Environment setup ---------------------------------------------------
    db_path = str(tmp_path / "drafter.db")
    monkeypatch.setenv("CVC_DRAFTER_DB", db_path)
    monkeypatch.setenv("CVC_LLM_BACKEND", "mock")

    # Patch CVCRetriever and FirmVoice so no real library is needed
    import cce.adapters.cvc_retriever as cvc_mod
    import cce.adapters.voice_firm as vc_mod

    monkeypatch.setattr(cvc_mod, "CVCRetriever", lambda *a, **kw: _FakeRetriever())
    monkeypatch.setattr(vc_mod, "FirmVoice", lambda *a, **kw: _FakeVoice())

    topic = "corporate venture capital roundtrip test topic"

    # -- Step 1: draft -------------------------------------------------------
    main(["draft", topic])
    captured = capsys.readouterr()
    assert "draft_id:" in captured.out, (
        f"'draft_id:' not found in draft output:\n{captured.out}"
    )
    draft_id = _parse_draft_id(captured.out)
    assert len(draft_id) > 10, f"draft_id looks too short: {draft_id!r}"

    # Verify brief + draft were persisted
    from cce.capture import SqliteCaptureStore
    store = SqliteCaptureStore(db_path=db_path)
    draft_obj = store.get_draft(draft_id)
    assert draft_obj is not None, f"Draft {draft_id!r} not found in store after 'draft'"
    brief_obj = store.get_brief(draft_obj.brief_id)
    assert brief_obj is not None
    assert brief_obj.topic == topic

    # -- Step 2: record-final ------------------------------------------------
    final_text = (
        "Corporate venture capital has grown rapidly over the past decade. "
        "Silicon Valley leads CVC investment globally."
    )
    main(["record-final", draft_id, final_text])
    captured = capsys.readouterr()
    assert "value=" in captured.out, (
        f"'value=' not found in record-final output:\n{captured.out}"
    )

    # -- Step 3: pairs -------------------------------------------------------
    main(["pairs"])
    captured = capsys.readouterr()

    assert topic in captured.out, (
        f"Topic not found in pairs output:\n{captured.out}"
    )
    assert "value=" in captured.out, (
        f"'value=' not found in pairs output:\n{captured.out}"
    )
    # Verify all fields present in output
    assert "brief_id:" in captured.out
    assert "draft_id:" in captured.out
    assert "final_id:" in captured.out


def test_draft_persists_to_drafter_db(tmp_path, monkeypatch, capsys):
    """draft subcommand writes to CVC_DRAFTER_DB, not the library db."""
    db_path = str(tmp_path / "drafter.db")
    monkeypatch.setenv("CVC_DRAFTER_DB", db_path)
    monkeypatch.setenv("CVC_LLM_BACKEND", "mock")

    import cce.adapters.cvc_retriever as cvc_mod
    import cce.adapters.voice_firm as vc_mod
    monkeypatch.setattr(cvc_mod, "CVCRetriever", lambda *a, **kw: _FakeRetriever())
    monkeypatch.setattr(vc_mod, "FirmVoice", lambda *a, **kw: _FakeVoice())

    main(["draft", "persistence test"])
    capsys.readouterr()

    import os
    assert os.path.exists(db_path), "drafter.db was not created"

    from cce.capture import SqliteCaptureStore
    store = SqliteCaptureStore(db_path=db_path)
    pairs = list(store.pairs())
    assert len(pairs) >= 1
    assert any(b.topic == "persistence test" for b, _, _, _ in pairs)


def test_pairs_empty_when_no_drafts(tmp_path, monkeypatch, capsys):
    """pairs subcommand prints '(no pairs found)' when the store is empty."""
    db_path = str(tmp_path / "empty.db")
    monkeypatch.setenv("CVC_DRAFTER_DB", db_path)

    main(["pairs"])
    captured = capsys.readouterr()
    assert "no pairs found" in captured.out.lower()


def test_record_final_missing_draft_exits(tmp_path, monkeypatch, capsys):
    """record-final with unknown draft_id prints an error and exits non-zero."""
    db_path = str(tmp_path / "drafter.db")
    monkeypatch.setenv("CVC_DRAFTER_DB", db_path)

    # Create an empty store (so the DB file exists but has no records)
    from cce.capture import SqliteCaptureStore
    SqliteCaptureStore(db_path=db_path)

    with pytest.raises(SystemExit) as exc_info:
        main(["record-final", "nonexistent-draft-id", "some final text"])

    assert exc_info.value.code != 0


def test_pairs_kind_filter(tmp_path, monkeypatch, capsys):
    """pairs --kind filters by brief kind."""
    db_path = str(tmp_path / "drafter.db")
    monkeypatch.setenv("CVC_DRAFTER_DB", db_path)
    monkeypatch.setenv("CVC_LLM_BACKEND", "mock")

    import cce.adapters.cvc_retriever as cvc_mod
    import cce.adapters.voice_firm as vc_mod
    monkeypatch.setattr(cvc_mod, "CVCRetriever", lambda *a, **kw: _FakeRetriever())
    monkeypatch.setattr(vc_mod, "FirmVoice", lambda *a, **kw: _FakeVoice())

    # Draft creates brief with kind="draft"
    main(["draft", "topic for kind filter test"])
    capsys.readouterr()

    # pairs --kind draft should find it
    main(["pairs", "--kind", "draft"])
    out = capsys.readouterr().out
    assert "topic for kind filter test" in out

    # pairs --kind summary should not find it
    main(["pairs", "--kind", "summary"])
    out = capsys.readouterr().out
    assert "topic for kind filter test" not in out


def test_reward_components_in_pairs_output(tmp_path, monkeypatch, capsys):
    """pairs output contains the reward components after record-final."""
    db_path = str(tmp_path / "drafter.db")
    monkeypatch.setenv("CVC_DRAFTER_DB", db_path)
    monkeypatch.setenv("CVC_LLM_BACKEND", "mock")

    import cce.adapters.cvc_retriever as cvc_mod
    import cce.adapters.voice_firm as vc_mod
    monkeypatch.setattr(cvc_mod, "CVCRetriever", lambda *a, **kw: _FakeRetriever())
    monkeypatch.setattr(vc_mod, "FirmVoice", lambda *a, **kw: _FakeVoice())

    main(["draft", "reward components test topic"])
    out = capsys.readouterr().out
    draft_id = _parse_draft_id(out)

    main(["record-final", draft_id, "Edited final text with minor change."])
    capsys.readouterr()

    main(["pairs"])
    pairs_out = capsys.readouterr().out

    # Should contain reward info
    assert "value=" in pairs_out
    assert "components=" in pairs_out

    # Verify the store has all 4 fields
    from cce.capture import SqliteCaptureStore
    store = SqliteCaptureStore(db_path=db_path)
    results = list(store.pairs())
    assert len(results) >= 1
    brief, draft, final, reward = results[0]
    assert brief is not None
    assert draft is not None
    assert final is not None
    assert reward is not None
    assert isinstance(reward.components, dict)
    assert len(reward.components) == 5
    assert 0.0 <= reward.value <= 1.0
