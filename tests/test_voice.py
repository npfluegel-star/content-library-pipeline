"""Tests for T4 — FirmVoice (VoiceSpec).

Covers:
  - system_prompt() returns a non-empty string.
  - exemplars(brief, k) returns up to k items; each is a contracts.Exemplar.
  - exemplars() falls back to first-k when embeddings unavailable (monkeypatched).
  - exemplars() ranks by MiniLM similarity when embeddings available — a CVC
    query returns CVC exemplars ahead of an unrelated one.
"""

import json
import sys
import pathlib

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

from cce.contracts import Brief, Exemplar


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def voice_dir(tmp_path):
    """A temp voice dir with a guide + 3 exemplars (2 CVC, 1 cooking)."""
    (tmp_path / "firm_voice.md").write_text(
        "# Test Voice Guide\n\nPractitioner, data-driven, direct."
    )
    entries = [
        {
            "text": "The kitchen is the heart of the home where delicious pasta is prepared.",
            "source_citation": "Cooking | Home Guide | p.1",
        },
        {
            "text": (
                "Corporate venture capital enables large companies to invest "
                "strategically in startups for both financial and strategic returns."
            ),
            "source_citation": "Strategy | CVC Overview | p.5",
        },
        {
            "text": (
                "CVC portfolio construction requires balancing financial returns "
                "with strategic fit — a bar traditional VC rarely applies."
            ),
            "source_citation": "Portfolio | CVC Handbook | p.10",
        },
    ]
    with (tmp_path / "exemplars.jsonl").open("w") as fh:
        for e in entries:
            json.dump(e, fh)
            fh.write("\n")
    return str(tmp_path)


@pytest.fixture
def sample_brief():
    return Brief(id="b1", kind="draft", topic="corporate venture capital strategy", params={})


# ---------------------------------------------------------------------------
# system_prompt — non-empty
# ---------------------------------------------------------------------------

def test_system_prompt_nonempty(voice_dir, sample_brief):
    """system_prompt() returns a non-empty string."""
    from cce.adapters.voice_firm import FirmVoice

    voice = FirmVoice(voice_dir=voice_dir)
    sp = voice.system_prompt()
    assert isinstance(sp, str)
    assert len(sp) > 0


def test_system_prompt_contains_guide_text(voice_dir):
    """system_prompt() includes text from the guide file."""
    from cce.adapters.voice_firm import FirmVoice

    voice = FirmVoice(voice_dir=voice_dir)
    sp = voice.system_prompt()
    assert "Practitioner" in sp or "practitioner" in sp or "Test Voice Guide" in sp


def test_system_prompt_with_default_voice_dir():
    """Default voice dir (cce/voice/) is non-empty — the real guide file exists."""
    from cce.adapters.voice_firm import FirmVoice

    voice = FirmVoice()
    sp = voice.system_prompt()
    assert isinstance(sp, str)
    assert len(sp) > 0


# ---------------------------------------------------------------------------
# exemplars — count and type
# ---------------------------------------------------------------------------

def test_exemplars_returns_up_to_k(voice_dir, sample_brief):
    """exemplars(brief, k) returns at most k items."""
    from cce.adapters.voice_firm import FirmVoice

    voice = FirmVoice(voice_dir=voice_dir)

    result_k2 = voice.exemplars(sample_brief, k=2)
    assert len(result_k2) <= 2

    result_k10 = voice.exemplars(sample_brief, k=10)
    # Pool has 3 items; requesting 10 should return at most 3.
    assert len(result_k10) <= 3


def test_exemplars_returns_exemplar_instances(voice_dir, sample_brief):
    """Each returned item is a contracts.Exemplar."""
    from cce.adapters.voice_firm import FirmVoice

    voice = FirmVoice(voice_dir=voice_dir)
    results = voice.exemplars(sample_brief, k=3)
    for ex in results:
        assert isinstance(ex, Exemplar)
        assert isinstance(ex.text, str)
        assert isinstance(ex.source_citation, str)


def test_exemplars_empty_pool(tmp_path, sample_brief):
    """When exemplars.jsonl is absent, exemplars() returns []."""
    from cce.adapters.voice_firm import FirmVoice

    # Only a guide, no exemplars.jsonl.
    (tmp_path / "firm_voice.md").write_text("# Guide")
    voice = FirmVoice(voice_dir=str(tmp_path))
    assert voice.exemplars(sample_brief, k=4) == []


def test_exemplars_exact_count(voice_dir, sample_brief):
    """Pool has 3 items; requesting k=3 returns exactly 3."""
    from cce.adapters.voice_firm import FirmVoice

    voice = FirmVoice(voice_dir=voice_dir)
    results = voice.exemplars(sample_brief, k=3)
    assert len(results) == 3


# ---------------------------------------------------------------------------
# exemplars — fallback when embeddings unavailable
# ---------------------------------------------------------------------------

def test_exemplars_fallback_first_k(voice_dir, sample_brief, monkeypatch):
    """When _embed_model is None, exemplars() returns the first k items."""
    from cce.adapters.voice_firm import FirmVoice

    voice = FirmVoice(voice_dir=voice_dir)
    # Force the embedding model off to trigger the fallback path.
    monkeypatch.setattr(voice, "_embed_model", None)
    monkeypatch.setattr(voice, "_pool_embeddings", None)

    results = voice.exemplars(sample_brief, k=2)
    assert len(results) == 2
    # Fallback returns items in pool order — first two entries.
    assert results[0].source_citation == "Cooking | Home Guide | p.1"
    assert results[1].source_citation == "Strategy | CVC Overview | p.5"


# ---------------------------------------------------------------------------
# exemplars — similarity-ranked on a fixture (requires sentence-transformers)
# ---------------------------------------------------------------------------

def _has_embeddings() -> bool:
    try:
        import sys, os
        scripts_dir = str(
            pathlib.Path(__file__).parent.parent / "scripts"
        )
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        from semantic import _try_sentence_transformers
        name, _, _ = _try_sentence_transformers()
        return name is not None
    except Exception:
        return False


@pytest.mark.skipif(
    not _has_embeddings(),
    reason="sentence-transformers not available — skipping similarity-ranking test",
)
def test_exemplars_similarity_ranked(voice_dir):
    """A CVC query should rank CVC exemplars above the cooking exemplar."""
    from cce.adapters.voice_firm import FirmVoice

    voice = FirmVoice(voice_dir=voice_dir)
    cvc_brief = Brief(
        id="b-cvc",
        kind="draft",
        topic="corporate venture capital investment strategy and portfolio",
        params={},
    )
    # Pool: [cooking, CVC strategy, CVC portfolio]; k=2 → top-2 should be the CVC ones.
    results = voice.exemplars(cvc_brief, k=2)
    assert len(results) == 2

    texts = [ex.text.lower() for ex in results]
    # The cooking exemplar should NOT appear in the top-2 for a CVC topic.
    assert not any("pasta" in t or "kitchen" in t for t in texts), (
        "Cooking exemplar ranked above CVC exemplars for a CVC topic — "
        "similarity ranking may not be working correctly."
    )
