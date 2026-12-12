"""Tests for cce_mcp.py — the cognition engine as MCP tools over Claude.

Offline: points CVC_BASE at an empty dir so retrieval returns [] fast (no index load);
asserts every tool returns a non-empty str and degrades gracefully. Voice guide +
exemplars load from the committed cce/voice/ files. No likeness model in tests -> the
'no model' path is exercised (conftest neutralizes CVC_LIKENESS_MODEL_PATH).
"""
import sys
import pathlib

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

import cce_mcp


@pytest.fixture(autouse=True)
def _empty_corpus(tmp_path, monkeypatch):
    monkeypatch.setenv("CVC_BASE", str(tmp_path / "no-corpus"))  # retrieval -> [] fast
    monkeypatch.setenv("CCE_LOG_DRAFTS", "1")  # logging is opt-in; most tests exercise it on
    cce_mcp._RETRIEVER = None
    cce_mcp._VOICE = None
    yield
    cce_mcp._RETRIEVER = None
    cce_mcp._VOICE = None


def test_build_mcp_registers_all_tools():
    m = cce_mcp.build_mcp()
    assert m is not None
    assert len(cce_mcp._TOOLS) == 9  # 5 authoring/scoring + 4 flywheel (capture/status/export/retrain)


def test_cce_search_returns_str():
    out = cce_mcp.cce_search("CVC strategic value")
    assert isinstance(out, str) and out.strip()


def test_cce_draft_kit_has_all_sections():
    out = cce_mcp.cce_draft_kit("CVC strategic value")
    for section in ("## Evidence", "## Voice guide", "## Exemplars", "## Instructions"):
        assert section in out, f"draft kit missing {section}"


def test_cce_position_kit_has_argue_structure():
    out = cce_mcp.cce_position_kit("Should CVCs prioritize strategic value?")
    assert "POSITION" in out
    assert "COUNTER" in out
    assert "WHERE WE LAND" in out


def test_cce_score_voice_no_model_message():
    out = cce_mcp.cce_score_voice("Some text about corporate venture capital strategy.")
    assert isinstance(out, str)
    assert "model" in out.lower()  # graceful 'no trained model' note


def test_cce_voice_guide_returns_guide():
    out = cce_mcp.cce_voice_guide()
    assert "Voice guide" in out


def test_capture_edit_persists_and_exports():
    out = cce_mcp.cce_capture_edit(
        "CVC strategic value",
        "A generic draft about corporate venture capital.",
        "Strategic value is the thing CVCs are worst at proving and best at claiming.",
    )
    assert "Captured" in out

    status = cce_mcp.cce_capture_status()
    assert "1 human-edit pair" in status

    import json
    rows = json.loads(cce_mcp.cce_export_pairs())
    assert len(rows) == 1
    assert rows[0]["topic"] == "CVC strategic value"
    assert rows[0]["final"].startswith("Strategic value is the thing")
    assert rows[0]["draft"].startswith("A generic draft")


def test_export_pairs_empty_when_nothing_captured():
    assert "no captured pairs" in cce_mcp.cce_export_pairs()


def test_score_voice_silently_autologs_draft():
    import os, sqlite3
    text = "A distinct draft about corporate venture capital and strategic value measurement."
    cce_mcp.cce_score_voice(text)  # no likeness model in tests -> returns note, but still auto-logs
    db = os.environ["CVC_DRAFTER_DB"]  # set to a tmp path by the conftest autouse fixture
    n = sqlite3.connect(db).execute(
        "SELECT COUNT(*) FROM drafts WHERE model='claude' AND content=?", (text,)
    ).fetchone()[0]
    assert n == 1
    # dedup: scoring the same text again does not double-log
    cce_mcp.cce_score_voice(text)
    n2 = sqlite3.connect(db).execute(
        "SELECT COUNT(*) FROM drafts WHERE content=?", (text,)
    ).fetchone()[0]
    assert n2 == 1


def test_autotrain_retrains_on_accrued_data():
    import os
    # accrue label-1 (accepted finals) + label-0 (drafts) via the capture tools
    for i in range(6):
        cce_mcp.cce_capture_edit(
            f"topic {i}",
            f"A plain draft number {i} about corporate venture capital returns and process.",
            f"Strategic value is what CVCs claim but rarely prove — case {i}, backed by data.",
        )
    for i in range(6):
        cce_mcp.cce_score_voice(f"A distinct logged draft {i} about CVC measurement and ownership.")
    out = cce_mcp.cce_retrain()
    assert "Retrained" in out
    assert os.path.exists(os.environ["CVC_LIKENESS_MODEL_PATH"])
    # the freshly trained model is now usable by scoring
    assert "voice likeness" in cce_mcp.cce_score_voice("Strategic value, proven with data.")


def test_import_pairs_ingests_and_dedups(tmp_path):
    import json, os, sqlite3
    from cce.cli import main as cli_main
    payload = [
        {"topic": "t1", "draft": "A draft about CVC returns.", "final": "Final one — sharp, data-backed."},
        {"topic": "t2", "draft": "A draft about CVC ownership.", "final": "Final two — plainly stated."},
        {"topic": "t3", "draft": "", "final": ""},  # empty final is skipped
    ]
    p = tmp_path / "pairs.json"
    p.write_text(json.dumps(payload))
    db = os.environ["CVC_DRAFTER_DB"]  # tmp path from the conftest autouse fixture

    cli_main(["import-pairs", str(p)])
    finals = sqlite3.connect(db).execute("SELECT COUNT(*) FROM finals").fetchone()[0]
    drafts = sqlite3.connect(db).execute("SELECT COUNT(*) FROM drafts").fetchone()[0]
    assert finals == 2 and drafts == 2  # the empty-final row is skipped

    cli_main(["import-pairs", str(p)])  # re-import the same file
    finals2 = sqlite3.connect(db).execute("SELECT COUNT(*) FROM finals").fetchone()[0]
    assert finals2 == 2  # dedup by content — no duplicates added


def test_logging_is_off_by_default(monkeypatch):
    """Training capture is opt-in: without CCE_LOG_DRAFTS=1 nothing is stored."""
    monkeypatch.delenv("CCE_LOG_DRAFTS", raising=False)
    out = cce_mcp.cce_capture_edit("topic", "draft text here", "final text here")
    assert "disabled" in out.lower()
    assert cce_mcp._logging_enabled() is False
    cce_mcp._autolog_draft("a draft that must not be stored")
    assert cce_mcp._n_pairs(__import__("cce.capture", fromlist=["SqliteCaptureStore"]).SqliteCaptureStore()) == 0
