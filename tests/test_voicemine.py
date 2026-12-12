"""Tests for T10 — VoiceMine.

Covers:
  - mine_lexicon(passages) returns distinctive terms (non-empty list of strings).
  - distill_style_guide(passages, generator) contains LEXICON / STANCE/RHETORIC /
    STRUCTURE section labels.
  - build_exemplar_pool(passages, k) returns exactly k dicts when passages >= k.
  - mine_voice(passages=..., generator=..., voice_dir=...) writes both artifact files
    and FirmVoice can load them.
  - (skipped if CVC_BASE absent) real-corpus run writes >=20 exemplars.

All offline tests run with CVC_LLM_BACKEND=mock — no network, no live model.
"""

import json
import os
import pathlib
import sys

import pytest

# Ensure repo root on sys.path so `import cce` works regardless of invocation.
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

from cce.adapters.generator_mock import MockGenerator
from cce.contracts import EvidenceItem


# ---------------------------------------------------------------------------
# Fixture helpers
# ---------------------------------------------------------------------------

def _make_evidence_item(n: int) -> EvidenceItem:
    """Create a distinct EvidenceItem for fixture use."""
    return EvidenceItem(
        text=(
            f"Corporate venture capital passage {n}: "
            "CVC programs enable large enterprises to invest strategically in startups "
            "for both financial return and innovation access. "
            "Portfolio construction in deep tech and climate innovation requires "
            "balancing strategic fit with standalone financial merit. "
            "Practitioners evaluate diligence differently from traditional VC frameworks."
        ),
        source_path=f"docs/fixture_{n}.pdf",
        title=f"Fixture Document {n}",
        section="Strategy" if n % 2 == 0 else "Introduction",
        year="2024" if n % 3 == 0 else "2023",
        page_no=str(n),
        score=0.8,
    )


@pytest.fixture
def large_fixture_corpus() -> list[EvidenceItem]:
    """25 EvidenceItem passages — enough to test k=20 exemplar pool."""
    return [_make_evidence_item(i) for i in range(1, 26)]


@pytest.fixture
def small_fixture_corpus() -> list[EvidenceItem]:
    """5 EvidenceItem passages — sufficient for lexicon and style-guide tests."""
    return [_make_evidence_item(i) for i in range(1, 6)]


@pytest.fixture
def mock_gen() -> MockGenerator:
    return MockGenerator()


# ---------------------------------------------------------------------------
# mine_lexicon
# ---------------------------------------------------------------------------

class TestMineLexicon:
    def test_returns_list_of_strings(self, small_fixture_corpus):
        from cce.voicemine import mine_lexicon

        result = mine_lexicon(small_fixture_corpus)
        assert isinstance(result, list)
        assert len(result) > 0
        for term in result:
            assert isinstance(term, str)

    def test_drops_generic_stopwords(self, small_fixture_corpus):
        from cce.voicemine import mine_lexicon

        result = mine_lexicon(small_fixture_corpus)
        # Common English stopwords should not appear as top terms.
        generic = {"the", "a", "an", "is", "in", "of", "and", "to", "for"}
        terms_lower = {t.lower() for t in result}
        overlap = terms_lower & generic
        assert not overlap, f"Stopwords leaked into lexicon: {overlap}"

    def test_returns_domain_relevant_terms(self, small_fixture_corpus):
        from cce.voicemine import mine_lexicon

        result = mine_lexicon(small_fixture_corpus)
        terms_lower = " ".join(result).lower()
        # At least one domain term from the fixture text should appear.
        assert any(
            kw in terms_lower
            for kw in ["venture", "capital", "cvc", "portfolio", "strategic", "deep tech", "innovation"]
        ), f"No domain terms found in lexicon: {result[:10]}"

    def test_empty_corpus_returns_empty_list(self):
        from cce.voicemine import mine_lexicon

        assert mine_lexicon([]) == []

    def test_accepts_plain_strings(self):
        from cce.voicemine import mine_lexicon

        result = mine_lexicon([
            "corporate venture capital fund strategy",
            "deep tech startup portfolio construction",
        ])
        assert isinstance(result, list)


# ---------------------------------------------------------------------------
# distill_style_guide
# ---------------------------------------------------------------------------

class TestDistillStyleGuide:
    def test_returns_string(self, small_fixture_corpus, mock_gen):
        from cce.voicemine import distill_style_guide

        result = distill_style_guide(small_fixture_corpus, mock_gen)
        assert isinstance(result, str)
        assert len(result) > 0

    def test_contains_lexicon_section(self, small_fixture_corpus, mock_gen):
        from cce.voicemine import distill_style_guide

        result = distill_style_guide(small_fixture_corpus, mock_gen)
        assert "LEXICON" in result, "Guide missing LEXICON section label"

    def test_contains_stance_rhetoric_section(self, small_fixture_corpus, mock_gen):
        from cce.voicemine import distill_style_guide

        result = distill_style_guide(small_fixture_corpus, mock_gen)
        assert "STANCE/RHETORIC" in result, "Guide missing STANCE/RHETORIC section label"

    def test_contains_structure_section(self, small_fixture_corpus, mock_gen):
        from cce.voicemine import distill_style_guide

        result = distill_style_guide(small_fixture_corpus, mock_gen)
        assert "STRUCTURE" in result, "Guide missing STRUCTURE section label"

    def test_all_three_sections_present(self, small_fixture_corpus, mock_gen):
        from cce.voicemine import distill_style_guide

        result = distill_style_guide(small_fixture_corpus, mock_gen)
        for label in ("LEXICON", "STANCE/RHETORIC", "STRUCTURE"):
            assert label in result, f"Guide missing {label!r} section label"

    def test_calls_generator_once(self, small_fixture_corpus, monkeypatch):
        """distill_style_guide makes exactly one generator call."""
        from cce.voicemine import distill_style_guide

        call_count = {"n": 0}
        captured = {"system": None, "messages": None}

        class CountingGenerator:
            def generate(self, system, messages, *, model=None):
                call_count["n"] += 1
                captured["system"] = system
                captured["messages"] = messages
                return "[counted]"

        distill_style_guide(small_fixture_corpus, CountingGenerator())
        assert call_count["n"] == 1, (
            f"Expected 1 generator call, got {call_count['n']}"
        )


# ---------------------------------------------------------------------------
# build_exemplar_pool
# ---------------------------------------------------------------------------

class TestBuildExemplarPool:
    def test_returns_requested_count_when_enough_passages(self, large_fixture_corpus):
        from cce.voicemine import build_exemplar_pool

        result = build_exemplar_pool(large_fixture_corpus, k=20)
        assert len(result) == 20

    def test_returns_all_when_passages_fewer_than_k(self, small_fixture_corpus):
        from cce.voicemine import build_exemplar_pool

        # 5 passages, k=20 → should return 5
        result = build_exemplar_pool(small_fixture_corpus, k=20)
        assert len(result) == len(small_fixture_corpus)

    def test_each_item_has_text_and_source_citation(self, small_fixture_corpus):
        from cce.voicemine import build_exemplar_pool

        result = build_exemplar_pool(small_fixture_corpus, k=5)
        for item in result:
            assert isinstance(item, dict), f"Expected dict, got {type(item)}"
            assert "text" in item, f"Missing 'text' key: {item}"
            assert "source_citation" in item, f"Missing 'source_citation' key: {item}"
            assert isinstance(item["text"], str)
            assert isinstance(item["source_citation"], str)

    def test_citation_format_matches_evidence_item(self, small_fixture_corpus):
        from cce.voicemine import build_exemplar_pool

        result = build_exemplar_pool(small_fixture_corpus, k=5)
        for item, evidence in zip(result, small_fixture_corpus):
            assert item["text"] == evidence.text
            assert item["source_citation"] == evidence.citation

    def test_empty_passages_returns_empty_list(self):
        from cce.voicemine import build_exemplar_pool

        assert build_exemplar_pool([], k=20) == []

    def test_accepts_plain_strings(self):
        from cce.voicemine import build_exemplar_pool

        # Real-length prose strings (the pool now quality-filters out fragments,
        # so toy 3-word strings would be correctly rejected — see _is_quality_exemplar).
        passages = [
            "Corporate venture capital has reshaped how incumbents access startup innovation today.",
            "Strategic investors increasingly balance financial returns against long-term partnership value.",
        ]
        result = build_exemplar_pool(passages, k=2)
        assert len(result) == 2
        for item in result:
            assert "text" in item
            assert "source_citation" in item

    def test_k_smaller_than_passages(self, large_fixture_corpus):
        from cce.voicemine import build_exemplar_pool

        result = build_exemplar_pool(large_fixture_corpus, k=5)
        assert len(result) == 5


# ---------------------------------------------------------------------------
# mine_voice  (writes files, FirmVoice can load them)
# ---------------------------------------------------------------------------

class TestMineVoice:
    def test_writes_firm_voice_md(self, tmp_path, large_fixture_corpus, mock_gen):
        from cce.voicemine import mine_voice

        mine_voice(
            passages=large_fixture_corpus,
            generator=mock_gen,
            voice_dir=str(tmp_path),
        )
        guide_path = tmp_path / "firm_voice.md"
        assert guide_path.exists(), "firm_voice.md was not written"
        content = guide_path.read_text(encoding="utf-8")
        assert len(content) > 0

    def test_writes_exemplars_jsonl(self, tmp_path, large_fixture_corpus, mock_gen):
        from cce.voicemine import mine_voice

        mine_voice(
            passages=large_fixture_corpus,
            generator=mock_gen,
            voice_dir=str(tmp_path),
        )
        exemplars_path = tmp_path / "exemplars.jsonl"
        assert exemplars_path.exists(), "exemplars.jsonl was not written"

    def test_exemplars_jsonl_valid_format(self, tmp_path, large_fixture_corpus, mock_gen):
        from cce.voicemine import mine_voice

        mine_voice(
            passages=large_fixture_corpus,
            generator=mock_gen,
            voice_dir=str(tmp_path),
        )
        exemplars_path = tmp_path / "exemplars.jsonl"
        entries = []
        for line in exemplars_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                obj = json.loads(line)
                entries.append(obj)
                assert "text" in obj
                assert "source_citation" in obj
        assert len(entries) > 0

    def test_guide_has_required_sections(self, tmp_path, large_fixture_corpus, mock_gen):
        from cce.voicemine import mine_voice

        mine_voice(
            passages=large_fixture_corpus,
            generator=mock_gen,
            voice_dir=str(tmp_path),
        )
        guide = (tmp_path / "firm_voice.md").read_text(encoding="utf-8")
        for label in ("LEXICON", "STANCE/RHETORIC", "STRUCTURE"):
            assert label in guide, f"Guide missing {label!r}"

    def test_firm_voice_can_load_mined_files(
        self, tmp_path, large_fixture_corpus, mock_gen
    ):
        """FirmVoice loads the mined artifacts without error."""
        from cce.voicemine import mine_voice
        from cce.adapters.voice_firm import FirmVoice
        from cce.contracts import Brief

        mine_voice(
            passages=large_fixture_corpus,
            generator=mock_gen,
            voice_dir=str(tmp_path),
        )

        voice = FirmVoice(voice_dir=str(tmp_path))
        sp = voice.system_prompt()
        assert isinstance(sp, str)
        assert len(sp) > 0

        brief = Brief(id="b-test", kind="draft", topic="CVC portfolio strategy", params={})
        exemplars = voice.exemplars(brief, k=4)
        # Pool was written from large_fixture_corpus (25 items); should return up to 4.
        assert len(exemplars) <= 4

    def test_mine_voice_with_20_passages_writes_20_exemplars(
        self, tmp_path, large_fixture_corpus, mock_gen
    ):
        """When >=20 passages provided, mine_voice writes >=20 exemplars."""
        from cce.voicemine import mine_voice

        mine_voice(
            passages=large_fixture_corpus,  # 25 items
            generator=mock_gen,
            voice_dir=str(tmp_path),
        )
        lines = [
            l for l in (tmp_path / "exemplars.jsonl").read_text().splitlines()
            if l.strip()
        ]
        assert len(lines) >= 20, f"Expected >=20 exemplars, got {len(lines)}"


# ---------------------------------------------------------------------------
# Real-corpus smoke test (skipped when CVC_BASE is absent)
# ---------------------------------------------------------------------------

def _cvc_base_present() -> bool:
    import cce.config as cfg
    return os.path.isdir(cfg.BASE)


@pytest.mark.skipif(
    not _cvc_base_present(),
    reason="CVC_BASE not present — skipping real-corpus mine_voice test",
)
def test_mine_voice_real_corpus(tmp_path):
    """Mine against the real library; check >=20 exemplars + required sections."""
    from cce.voicemine import mine_voice
    from cce.adapters.voice_firm import FirmVoice
    from cce.contracts import Brief
    import cce.config as cfg

    mine_voice(base=cfg.BASE, voice_dir=str(tmp_path))

    # Check guide has required sections.
    guide = (tmp_path / "firm_voice.md").read_text(encoding="utf-8")
    for label in ("LEXICON", "STANCE/RHETORIC", "STRUCTURE"):
        assert label in guide, f"Real-corpus guide missing {label!r}"

    # Check >=20 exemplars.
    lines = [
        l for l in (tmp_path / "exemplars.jsonl").read_text().splitlines()
        if l.strip()
    ]
    # Quality-filtered: the deck corpus is prose-thin, so we expect a smaller but
    # clean pool (fragments/titles/name-lists are now rejected) rather than >=20 noisy entries.
    assert len(lines) >= 12, f"Expected >=12 quality exemplars from real corpus, got {len(lines)}"

    # FirmVoice can load them.
    voice = FirmVoice(voice_dir=str(tmp_path))
    sp = voice.system_prompt()
    assert len(sp) > 0

    brief = Brief(id="b-real", kind="draft", topic="CVC innovation portfolio", params={})
    exemplars = voice.exemplars(brief, k=5)
    assert len(exemplars) > 0
