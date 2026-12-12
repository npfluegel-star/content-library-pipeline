"""Tests for D1 — AnalystEngine (the 'Reason' rung).

Offline / mock: a fixture retriever + MockGenerator. Verifies take_position()
produces a grounded Draft and persists a brief with kind='position'.
"""
import sys
import pathlib

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

from cce.contracts import EvidenceItem, Draft
from cce.analyst import AnalystEngine
from cce.adapters.generator_mock import MockGenerator


class _FakeRetriever:
    def retrieve(self, query, *, limit=8):
        return [
            EvidenceItem(
                text="CVCs that integrate strategic fit outperform purely financial peers.",
                source_path="s1.pdf", title="Annual Survey Report", section="01",
                year="2024", page_no="6", score=0.9,
            ),
            EvidenceItem(
                text="Purely financial CVCs dropped from 58% to 19% over three years.",
                source_path="s2.pdf", title="Annual Survey Report", section="01",
                year="2023", page_no="6", score=0.8,
            ),
        ]


class _FakeVoice:
    def system_prompt(self):
        return "house voice: lead with the finding, no hedging."

    def exemplars(self, brief, k=4):
        return []


def test_take_position_returns_grounded_draft(monkeypatch):
    monkeypatch.setenv("CVC_LLM_BACKEND", "mock")
    eng = AnalystEngine(_FakeRetriever(), _FakeVoice(), MockGenerator())
    d = eng.take_position("Should CVCs prioritize strategic over financial returns?")
    assert isinstance(d, Draft)
    assert d.content.strip()
    assert len(d.evidence) >= 1
    assert len(d.claims) >= 1


def test_position_brief_kind_persisted(tmp_path, monkeypatch):
    monkeypatch.setenv("CVC_LLM_BACKEND", "mock")
    db = str(tmp_path / "d.db")
    monkeypatch.setenv("CVC_DRAFTER_DB", db)
    from cce.capture import SqliteCaptureStore

    store = SqliteCaptureStore(db_path=db)
    eng = AnalystEngine(_FakeRetriever(), _FakeVoice(), MockGenerator(), capture=store)
    eng.take_position("Is strategic value the right primary KPI for CVCs?")

    briefs = [p[0] for p in SqliteCaptureStore(db_path=db).pairs()]
    assert any(b.kind == "position" for b in briefs), "brief should be persisted with kind='position'"


def test_analyst_reuses_drafter_dedupe():
    # Two evidence items with the same (source, page) collapse to one.
    from cce.engine import DrafterEngine
    items = [
        EvidenceItem(text="a", source_path="x.pdf", title="T", section="S", year="2024", page_no="1", score=0.5),
        EvidenceItem(text="b", source_path="x.pdf", title="T", section="S", year="2024", page_no="1", score=0.9),
    ]
    deduped = DrafterEngine._dedupe(items)
    assert len(deduped) == 1
    assert deduped[0].score == 0.9  # keeps the higher-score item
