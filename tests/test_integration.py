"""Tests for T14 — end-to-end integration (mine-voice -> draft -> gen-synth -> build-gold -> eval).

All tests run with MockGenerator (CVC_LLM_BACKEND=mock) and a tmp CVC_DRAFTER_DB.
No live model or network is required.
"""

import os
import sys
import pathlib
import uuid
import tempfile

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

from cce.adapters.generator_mock import MockGenerator
from cce.contracts import Brief, EvidenceItem, Exemplar


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

FIXTURE_PASSAGES = [
    "Corporate venture capital has matured into a central pillar of enterprise "
    "innovation strategy, yet structural tensions between financial return and "
    "strategic value remain largely unresolved across the industry.",
    "Example Ventures approaches portfolio construction as a system problem: "
    "each investment must stand on its own financial merits and strengthen the "
    "aggregate strategic thesis, particularly in deep tech and climate innovation.",
    "The most durable CVC programs treat their corporate parent not as a constraint "
    "but as the single most differentiated asset on the cap table: distribution "
    "reach, procurement relationships, and domain credibility that no financial VC "
    "can replicate.",
    "Diligence in CVC contexts requires evaluating not just the company's standalone "
    "potential but its fit within a larger strategic ecosystem — a bar that most "
    "traditional VC frameworks are not designed to meet.",
    "The fundamental divergence between CVC and traditional VC lies not in deal "
    "mechanics but in time horizon and success criteria.",
]


def _evidence_items():
    return [
        EvidenceItem(
            text=t,
            source_path=f"docs/fixture_{i}.pdf",
            title=f"Fixture Source {i}",
            section="Test",
            year="2024",
            page_no=str(i + 1),
            score=0.9 - i * 0.05,
        )
        for i, t in enumerate(FIXTURE_PASSAGES)
    ]


@pytest.fixture
def tmp_db(tmp_path, monkeypatch):
    """Point CVC_DRAFTER_DB at a fresh temp file."""
    db_path = str(tmp_path / "integration_test.db")
    monkeypatch.setenv("CVC_DRAFTER_DB", db_path)
    return db_path


@pytest.fixture
def mock_gen():
    return MockGenerator()


# ---------------------------------------------------------------------------
# Step 1: mine-voice (voicemine.mine_voice)
# ---------------------------------------------------------------------------

def test_mine_voice_runs_with_passages(tmp_path, mock_gen):
    """mine_voice writes artifacts to a temp voice dir with fixture passages."""
    from cce.voicemine import mine_voice
    voice_dir = str(tmp_path / "voice")
    mine_voice(generator=mock_gen, passages=FIXTURE_PASSAGES, voice_dir=voice_dir)

    guide_path = tmp_path / "voice" / "firm_voice.md"
    exemplars_path = tmp_path / "voice" / "exemplars.jsonl"

    assert guide_path.exists(), "firm_voice.md was not written"
    assert exemplars_path.exists(), "exemplars.jsonl was not written"


def test_mine_voice_guide_has_sections(tmp_path, mock_gen):
    """Mined guide contains the required section headers."""
    from cce.voicemine import mine_voice
    voice_dir = str(tmp_path / "voice")
    mine_voice(generator=mock_gen, passages=FIXTURE_PASSAGES, voice_dir=voice_dir)

    guide = (tmp_path / "voice" / "firm_voice.md").read_text()
    for section in ("LEXICON", "STANCE", "STRUCTURE"):
        assert section in guide.upper(), f"Guide missing section: {section}"


def test_mine_voice_exemplars_non_empty(tmp_path, mock_gen):
    """Exemplars file has at least one entry."""
    from cce.voicemine import mine_voice
    voice_dir = str(tmp_path / "voice")
    mine_voice(generator=mock_gen, passages=FIXTURE_PASSAGES, voice_dir=voice_dir)

    lines = (tmp_path / "voice" / "exemplars.jsonl").read_text().splitlines()
    assert len(lines) >= 1, "exemplars.jsonl is empty"


# ---------------------------------------------------------------------------
# Step 2: draft pipeline via DrafterEngine
# ---------------------------------------------------------------------------

class _FixtureRetriever:
    """Retriever backed by fixture passages."""
    def retrieve(self, query: str, *, limit: int = 8) -> list:
        return _evidence_items()[:limit]


class _FakeVoice:
    def system_prompt(self):
        return "Write in the firm's house voice."

    def exemplars(self, brief, k=5):
        return [Exemplar(text=p, source_citation="Fixture") for p in FIXTURE_PASSAGES[:k]]


def test_draft_engine_produces_draft(tmp_db, mock_gen):
    """DrafterEngine.draft() produces a Draft and persists brief + draft to DB."""
    from cce.capture import SqliteCaptureStore
    from cce.engine import DrafterEngine

    store = SqliteCaptureStore(db_path=tmp_db)
    engine = DrafterEngine(
        retriever=_FixtureRetriever(),
        voice=_FakeVoice(),
        generator=mock_gen,
        capture=store,
    )
    brief = Brief(
        id=str(uuid.uuid4()),
        kind="draft",
        topic="CVC portfolio construction",
        params={},
    )
    draft = engine.draft(brief)

    assert draft.content is not None and len(draft.content) > 0
    assert draft.brief_id == brief.id


def test_draft_persisted_to_db(tmp_db, mock_gen):
    """Brief and Draft rows appear in the DB after engine.draft()."""
    import sqlite3
    from cce.capture import SqliteCaptureStore
    from cce.engine import DrafterEngine

    store = SqliteCaptureStore(db_path=tmp_db)
    engine = DrafterEngine(
        retriever=_FixtureRetriever(),
        voice=_FakeVoice(),
        generator=mock_gen,
        capture=store,
    )
    brief = Brief(id=str(uuid.uuid4()), kind="draft", topic="CVC strategy", params={})
    draft = engine.draft(brief)

    conn = sqlite3.connect(tmp_db)
    brief_count = conn.execute("SELECT COUNT(*) FROM briefs").fetchone()[0]
    draft_count = conn.execute("SELECT COUNT(*) FROM drafts").fetchone()[0]
    conn.close()

    assert brief_count >= 1
    assert draft_count >= 1


# ---------------------------------------------------------------------------
# Step 3: gen-synth (SyntheticGenerator)
# ---------------------------------------------------------------------------

def test_gen_synth_degrade_all_axes(mock_gen):
    """SyntheticGenerator.degrade() works for all three axes."""
    from cce.synthetic import SyntheticGenerator
    syn = SyntheticGenerator(mock_gen)
    for axis in ("voice", "grounding", "insight"):
        pair = syn.degrade(FIXTURE_PASSAGES[0], axis)
        assert pair.axis == axis
        assert pair.positive == FIXTURE_PASSAGES[0]
        assert pair.negative is not None


def test_gen_synth_quality_gate(mock_gen):
    """quality_gate runs without error and returns a SyntheticPair."""
    from cce.synthetic import SyntheticGenerator
    from cce.contracts import SyntheticPair
    syn = SyntheticGenerator(mock_gen)
    pair = syn.degrade(FIXTURE_PASSAGES[1], "voice")
    gated = syn.quality_gate(pair)
    assert isinstance(gated, SyntheticPair)
    assert isinstance(gated.verified, bool)


# ---------------------------------------------------------------------------
# Step 4: build-gold
# ---------------------------------------------------------------------------

def test_build_gold_uses_fallback_when_no_library(mock_gen):
    """build_gold returns items using fallback passages when the library is absent."""
    from cce.eval import build_gold
    # Pass a non-existent base so the retriever falls back
    gold = build_gold(base="/nonexistent/path", generator=mock_gen)
    assert len(gold) > 0
    labels = {item["label"] for item in gold}
    assert "positive" in labels
    assert "negative" in labels


# ---------------------------------------------------------------------------
# Step 5: eval (AxisEvaluator)
# ---------------------------------------------------------------------------

def test_eval_on_gold_set(mock_gen):
    """AxisEvaluator can score every item in the gold set without error."""
    from cce.eval import AxisEvaluator, build_gold
    from cce.contracts import EvalScore

    gold = build_gold(generator=mock_gen)
    evaluator = AxisEvaluator(mock_gen)
    voice = _FakeVoice()

    for item in gold:
        text = item["positive"] if item["label"] == "positive" else (item["negative"] or item["positive"])
        from cce.contracts import Draft
        draft = Draft(
            id=str(uuid.uuid4()),
            brief_id="test",
            content=text,
            model="mock",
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
        score = evaluator.evaluate(draft, draft.evidence, voice)
        assert isinstance(score, EvalScore)
        assert len(score.axes) == 5


# ---------------------------------------------------------------------------
# Step 6: full chain — mine-voice -> draft -> gen-synth -> build-gold -> eval
# ---------------------------------------------------------------------------

def test_full_chain_end_to_end(tmp_path, tmp_db, mock_gen):
    """Full pipeline: mine_voice -> draft -> gen-synth -> build-gold -> eval."""
    # 1. mine-voice
    from cce.voicemine import mine_voice
    voice_dir = str(tmp_path / "voice")
    mine_voice(generator=mock_gen, passages=FIXTURE_PASSAGES, voice_dir=voice_dir)

    # 2. Load mined voice
    from cce.adapters.voice_firm import FirmVoice
    voice = FirmVoice(voice_dir=voice_dir)
    assert voice.system_prompt() is not None

    # 3. draft
    from cce.capture import SqliteCaptureStore
    from cce.engine import DrafterEngine

    store = SqliteCaptureStore(db_path=tmp_db)
    engine = DrafterEngine(
        retriever=_FixtureRetriever(),
        voice=voice,
        generator=mock_gen,
        capture=store,
    )
    brief = Brief(
        id=str(uuid.uuid4()),
        kind="draft",
        topic="CVC deep tech portfolio construction",
        params={},
    )
    draft = engine.draft(brief)
    assert draft.content

    # 4. gen-synth
    from cce.synthetic import SyntheticGenerator
    syn = SyntheticGenerator(mock_gen)
    pairs = []
    for axis in ("voice", "grounding", "insight"):
        pair = syn.degrade(FIXTURE_PASSAGES[0], axis)
        gated = syn.quality_gate(pair)
        pairs.append(gated)
    assert len(pairs) == 3

    # 5. build-gold
    from cce.eval import build_gold
    gold = build_gold(generator=mock_gen)
    assert len(gold) > 0

    # 6. eval
    from cce.eval import AxisEvaluator
    from cce.contracts import EvalScore
    evaluator = AxisEvaluator(mock_gen)
    score = evaluator.evaluate(draft, draft.evidence, voice)
    assert isinstance(score, EvalScore)
    for ax in ("grounding", "relevance", "voice", "insight", "coherence"):
        assert ax in score.axes
        assert 0.0 <= score.axes[ax] <= 1.0


# ---------------------------------------------------------------------------
# CLI subcommand wiring
# ---------------------------------------------------------------------------

def test_cli_mine_voice_subcommand_registered():
    """'mine-voice' subcommand is registered in the CLI parser."""
    from cce.cli import _build_parser
    parser = _build_parser()
    # If 'mine-voice' is missing, parse_args will raise SystemExit
    try:
        # We can't actually run it (needs library), just verify it's registered
        choices = list(parser._subparsers._group_actions[0].choices.keys())
        assert "mine-voice" in choices, f"mine-voice not in subcommands: {choices}"
    except Exception as e:
        pytest.fail(f"mine-voice subcommand not registered: {e}")


def test_cli_gen_synth_subcommand_registered():
    """'gen-synth' subcommand is registered in the CLI parser."""
    from cce.cli import _build_parser
    parser = _build_parser()
    choices = list(parser._subparsers._group_actions[0].choices.keys())
    assert "gen-synth" in choices, f"gen-synth not in subcommands: {choices}"


def test_cli_build_gold_subcommand_registered():
    """'build-gold' subcommand is registered in the CLI parser."""
    from cce.cli import _build_parser
    parser = _build_parser()
    choices = list(parser._subparsers._group_actions[0].choices.keys())
    assert "build-gold" in choices, f"build-gold not in subcommands: {choices}"


def test_cli_eval_subcommand_registered():
    """'eval' subcommand is registered in the CLI parser."""
    from cce.cli import _build_parser
    parser = _build_parser()
    choices = list(parser._subparsers._group_actions[0].choices.keys())
    assert "eval" in choices, f"eval not in subcommands: {choices}"


def test_cli_eval_judge_subcommand_registered():
    """'eval-judge' subcommand is registered in the CLI parser."""
    from cce.cli import _build_parser
    parser = _build_parser()
    choices = list(parser._subparsers._group_actions[0].choices.keys())
    assert "eval-judge" in choices, f"eval-judge not in subcommands: {choices}"


def test_cli_existing_subcommands_still_present():
    """Existing subcommands draft, record-final, pairs are still present."""
    from cce.cli import _build_parser
    parser = _build_parser()
    choices = list(parser._subparsers._group_actions[0].choices.keys())
    for cmd in ("draft", "record-final", "pairs"):
        assert cmd in choices, f"Existing subcommand '{cmd}' was removed"
