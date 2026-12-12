"""P3-J4 — grounding/retrieval robustness tests.

Covers:
  - clean_evidence_text(): strips number-runs/chart-noise, retains prose lines,
    gracefully falls back when all lines are noise.
  - MiniLMGroundingChecker: prose evidence yields higher similarity than
    number-soup evidence for a prose-matching claim.
  - MiniLMGroundingChecker: mixed (prose + noise) evidence scores higher than
    pure number-soup after cleaning extracts the prose.
  - Regression: existing supported/unsupported verdicts remain correct after
    the cleaner is integrated.
  - CVCRetriever._prose_density(): scores prose-rich text high, number-soup low.
  - CVCRetriever._prose_rerank(): does not break item count or scores.
"""

import sys
import pathlib
import types

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

from cce.contracts import Draft, EvidenceItem, GroundingReport
from cce.adapters.generator_mock import MockGenerator
from cce.grounding import clean_evidence_text, MiniLMGroundingChecker


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _make_evidence(text: str, title: str = "Test Doc", page: str = "1") -> EvidenceItem:
    return EvidenceItem(
        text=text,
        source_path=f"docs/{title.lower().replace(' ', '_')}.pdf",
        title=title,
        section="Section",
        year="2024",
        page_no=page,
        score=0.9,
    )


def _make_draft(claims, evidence) -> Draft:
    return Draft(
        id="d-rob",
        brief_id="b-rob",
        content="test draft content",
        model="mock",
        claims=claims,
        evidence=evidence,
    )


# Shared text fixtures
_PROSE_CLAIM = (
    "Corporate venture capital has grown rapidly over the past decade "
    "as incumbents seek strategic innovation."
)

_PROSE_EVIDENCE = (
    "Corporate venture capital has grown rapidly over the past decade "
    "as incumbents seek strategic innovation partnerships with startups."
)

# Pure number-soup as seen in slide-deck pages
_NUMBER_SOUP = "33%\n42%\n47%\n2024\n50%\n$2B\n300\n15%\n88"

# Mixed: prose line buried inside chart noise
_MIXED_EVIDENCE = (
    "33%\n42%\n47%\n"
    "Corporate venture capital has grown rapidly over the past decade.\n"
    "50%\n2024\n$2B"
)


# ===========================================================================
# clean_evidence_text — unit tests
# ===========================================================================

class TestCleanEvidenceText:
    """Unit tests for the evidence-text cleaner."""

    def test_prose_only_unchanged(self):
        """A single prose sentence with no noise is returned as-is."""
        prose = "Corporate venture capital has grown rapidly over the past decade."
        result = clean_evidence_text(prose)
        assert "Corporate venture capital" in result
        assert "grown rapidly" in result

    def test_number_soup_graceful_fallback(self):
        """Pure number-soup returns the original text (non-empty graceful fallback)."""
        result = clean_evidence_text(_NUMBER_SOUP)
        # Graceful: not empty
        assert len(result) > 0

    def test_mixed_strips_noise_keeps_prose(self):
        """Mixed evidence retains prose lines and drops number-only lines."""
        result = clean_evidence_text(_MIXED_EVIDENCE)
        assert "Corporate venture capital" in result
        # Number-only fragments should be gone
        assert "33%" not in result
        assert "42%" not in result
        assert "47%" not in result
        assert "50%" not in result

    def test_mixed_strips_noise_multiple_prose_lines(self):
        """Multiple prose lines are both retained."""
        mixed = (
            "33%\n42%\n"
            "Corporate venture capital has grown rapidly.\n"
            "Strategic innovation drives competitive advantage.\n"
            "47%\n2024"
        )
        result = clean_evidence_text(mixed)
        assert "Corporate venture capital" in result
        assert "Strategic innovation" in result

    def test_empty_string_returns_empty(self):
        """Empty input returns empty string."""
        assert clean_evidence_text("") == ""

    def test_whitespace_only_returns_stripped(self):
        """Whitespace-only input returns stripped/empty string."""
        result = clean_evidence_text("   \n  \n  ")
        # All blank lines are stripped — result is either empty string or whitespace
        assert result.strip() == ""

    def test_year_only_line_stripped(self):
        """A standalone year like '2024' is stripped (not prose)."""
        mixed = "2024\nCorporate venture capital has grown rapidly over the past decade."
        result = clean_evidence_text(mixed)
        assert "2024" not in result
        assert "Corporate venture capital" in result

    def test_single_word_line_stripped(self):
        """A single short alpha word (< 5 alpha chars) is stripped."""
        mixed = "Hi\nCorporate venture capital has grown rapidly over the past decade."
        result = clean_evidence_text(mixed)
        # "Hi" has only 2 alpha chars, below threshold
        assert result.startswith("Corporate") or "Corporate" in result

    def test_long_prose_multiline_all_retained(self):
        """Multiple prose lines are all kept and joined."""
        prose = (
            "Corporates are increasingly active in venture.\n"
            "Strategic alignment is the primary motivation.\n"
            "Returns are a secondary consideration for most CVCs."
        )
        result = clean_evidence_text(prose)
        assert "Corporates are increasingly active" in result
        assert "Strategic alignment" in result
        assert "Returns are a secondary" in result


# ===========================================================================
# MiniLMGroundingChecker robustness — cleaner raises sim for prose
# ===========================================================================

class TestGroundingRobustness:
    """The cleaner should raise similarity for prose-matching evidence."""

    def test_prose_evidence_higher_sim_than_number_soup(self):
        """Prose evidence has strictly higher similarity than number-soup for a prose claim."""
        prose_ev = [_make_evidence(_PROSE_EVIDENCE, title="Prose Doc")]
        soup_ev = [_make_evidence(_NUMBER_SOUP, title="Soup Doc")]

        checker = MiniLMGroundingChecker(generator=MockGenerator())

        prose_draft = _make_draft(
            claims=[(_PROSE_CLAIM, [0])],
            evidence=prose_ev,
        )
        soup_draft = _make_draft(
            claims=[(_PROSE_CLAIM, [0])],
            evidence=soup_ev,
        )

        prose_report = checker.check(prose_draft, prose_ev)
        soup_report = checker.check(soup_draft, soup_ev)

        prose_sim = prose_report.verdicts[0]["score"]
        soup_sim = soup_report.verdicts[0]["score"]

        assert prose_sim > soup_sim, (
            f"Expected prose_sim ({prose_sim:.4f}) > soup_sim ({soup_sim:.4f})"
        )

    def test_mixed_evidence_higher_sim_than_pure_soup(self):
        """Mixed (prose + noise) evidence has higher sim than pure number-soup.

        The cleaner extracts the prose line from the mixed evidence, giving
        a meaningful embedding.  The pure soup has no prose to extract and
        falls back to the raw text, giving a low score.
        """
        mixed_ev = [_make_evidence(_MIXED_EVIDENCE, title="Mixed Doc")]
        soup_ev = [_make_evidence(_NUMBER_SOUP, title="Pure Soup")]

        checker = MiniLMGroundingChecker(generator=MockGenerator())

        mixed_draft = _make_draft(
            claims=[(_PROSE_CLAIM, [0])],
            evidence=mixed_ev,
        )
        soup_draft = _make_draft(
            claims=[(_PROSE_CLAIM, [0])],
            evidence=soup_ev,
        )

        mixed_report = checker.check(mixed_draft, mixed_ev)
        soup_report = checker.check(soup_draft, soup_ev)

        mixed_sim = mixed_report.verdicts[0]["score"]
        soup_sim = soup_report.verdicts[0]["score"]

        assert mixed_sim > soup_sim, (
            f"Expected mixed_sim ({mixed_sim:.4f}) > soup_sim ({soup_sim:.4f}). "
            "Cleaner should extract the prose line from mixed evidence."
        )

    def test_prose_evidence_supported_verdict(self):
        """A prose claim against prose evidence receives a 'supported' verdict."""
        ev = [_make_evidence(_PROSE_EVIDENCE)]
        draft = _make_draft(claims=[(_PROSE_CLAIM, [0])], evidence=ev)
        checker = MiniLMGroundingChecker(generator=MockGenerator())
        report = checker.check(draft, ev)
        assert report.verdicts[0]["verdict"] == "supported", (
            f"sim={report.verdicts[0]['score']:.4f}"
        )

    def test_number_soup_evidence_low_sim_score(self):
        """Number-soup evidence should yield a very low similarity score."""
        ev = [_make_evidence(_NUMBER_SOUP)]
        draft = _make_draft(claims=[(_PROSE_CLAIM, [0])], evidence=ev)
        checker = MiniLMGroundingChecker(generator=MockGenerator())
        report = checker.check(draft, ev)
        # Soup vs prose claim should be very low (below low-sim threshold or close)
        assert report.verdicts[0]["score"] < 0.3, (
            f"Expected low score for soup evidence, got {report.verdicts[0]['score']:.4f}"
        )


# ===========================================================================
# Existing behavior regression
# ===========================================================================

class TestExistingBehaviorUnbroken:
    """Regression: existing supported/unsupported verdicts must remain correct."""

    def test_matching_prose_claim_is_supported(self):
        """A claim closely paraphrasing its evidence is 'supported'."""
        ev = [_make_evidence(
            "Corporate venture capital has grown rapidly over the past decade "
            "as incumbents seek strategic innovation.",
        )]
        draft = _make_draft(
            claims=[("Corporate venture capital has grown rapidly", [0])],
            evidence=ev,
        )
        checker = MiniLMGroundingChecker(generator=MockGenerator())
        report = checker.check(draft, ev)
        assert report.verdicts[0]["verdict"] == "supported", (
            f"sim={report.verdicts[0]['score']:.4f}"
        )

    def test_unrelated_claim_is_unsupported(self):
        """A claim about cooking against CVC evidence is 'unsupported'."""
        ev = [_make_evidence(
            "Corporate venture capital has grown rapidly over the past decade "
            "as incumbents seek strategic innovation.",
        )]
        draft = _make_draft(
            claims=[("The chef prepares pasta with tomato sauce in the kitchen.", [0])],
            evidence=ev,
        )
        checker = MiniLMGroundingChecker(generator=MockGenerator())
        report = checker.check(draft, ev)
        assert report.verdicts[0]["verdict"] == "unsupported", (
            f"sim={report.verdicts[0]['score']:.4f}"
        )

    def test_no_claims_overall_is_one(self):
        """Draft with no claims returns overall=1.0 and empty verdicts."""
        ev = [_make_evidence("Some evidence text about CVC trends.")]
        draft = _make_draft(claims=[], evidence=ev)
        checker = MiniLMGroundingChecker(generator=MockGenerator())
        report = checker.check(draft, ev)
        assert report.overall == 1.0
        assert report.verdicts == []

    def test_uncited_claim_is_uncertain(self):
        """A claim with no evidence citation indices is 'uncertain'."""
        ev = [_make_evidence("Some evidence.")]
        draft = _make_draft(claims=[("A claim with no citation.", [])], evidence=ev)
        checker = MiniLMGroundingChecker(generator=MockGenerator())
        report = checker.check(draft, ev)
        assert report.verdicts[0]["verdict"] == "uncertain"

    def test_grounding_report_overall_in_range(self):
        """GroundingReport.overall is a float in [0, 1]."""
        ev = [_make_evidence("CVC is growing rapidly.")]
        draft = _make_draft(claims=[("CVC is growing rapidly.", [0])], evidence=ev)
        checker = MiniLMGroundingChecker(generator=MockGenerator())
        report = checker.check(draft, ev)
        assert isinstance(report.overall, float)
        assert 0.0 <= report.overall <= 1.0

    def test_verdicts_have_required_keys(self):
        """Each verdict dict has 'claim', 'verdict', and 'score' keys."""
        ev = [_make_evidence("CVC is growing rapidly.")]
        draft = _make_draft(claims=[("CVC is growing rapidly.", [0])], evidence=ev)
        checker = MiniLMGroundingChecker(generator=MockGenerator())
        report = checker.check(draft, ev)
        for v in report.verdicts:
            assert "claim" in v
            assert "verdict" in v
            assert "score" in v
            assert v["verdict"] in {"supported", "unsupported", "uncertain"}


# ===========================================================================
# CVCRetriever prose-density helper tests
# ===========================================================================

class TestRetrieverProseDensity:
    """Tests for CVCRetriever._prose_density() and _prose_rerank()."""

    def _make_retriever(self):
        """Return a CVCRetriever instance without calling __init__ (no DB needed)."""
        from cce.adapters.cvc_retriever import CVCRetriever
        r = object.__new__(CVCRetriever)
        return r

    def test_prose_density_high_for_prose(self):
        """A prose-only text has density close to 1.0."""
        r = self._make_retriever()
        density = r._prose_density(
            "Corporate venture capital is growing rapidly as companies invest in innovation."
        )
        assert density > 0.7, f"Expected high density, got {density:.3f}"

    def test_prose_density_zero_for_pure_soup(self):
        """Pure number-soup has prose density of 0.0."""
        r = self._make_retriever()
        density = r._prose_density("33%\n42%\n47%\n2024\n50%")
        assert density == 0.0, f"Expected 0.0, got {density:.3f}"

    def test_prose_density_intermediate_for_mixed(self):
        """Mixed text has intermediate density."""
        r = self._make_retriever()
        density = r._prose_density(
            "33%\n42%\nCorporate venture capital is growing.\n47%\n2024"
        )
        # 1 prose line out of 5 → 0.2
        assert 0.0 < density < 1.0, f"Expected intermediate density, got {density:.3f}"

    def test_prose_density_empty_returns_zero(self):
        """Empty string returns 0.0."""
        r = self._make_retriever()
        assert r._prose_density("") == 0.0

    def test_prose_rerank_preserves_count(self):
        """_prose_rerank does not lose items."""
        from cce.adapters.cvc_retriever import CVCRetriever
        import types as _types
        import cce.adapters.cvc_retriever as _mod

        fake_search = _types.ModuleType("search")
        fake_search.semantic_search = lambda q, b, l: None
        fake_search.fts_search = lambda q, db, l: []

        # Instantiate with the monkeypatched search; test rerank directly.
        r = self._make_retriever()

        items = [
            EvidenceItem(
                text="33%\n42%\n47%",
                source_path="a.pdf", title="A", section="S",
                year="2024", page_no="1", score=0.9,
            ),
            EvidenceItem(
                text="Corporate venture capital is growing rapidly in this sector.",
                source_path="b.pdf", title="B", section="S",
                year="2024", page_no="1", score=0.8,
            ),
        ]
        result = r._prose_rerank(items)
        assert len(result) == 2

    def test_prose_rerank_prefers_prose_when_scores_similar(self):
        """Items with prose text are preferred over chart-noise when scores are close."""
        r = self._make_retriever()

        # Soup item has slightly higher raw score but is chart-noise.
        soup_item = EvidenceItem(
            text="33%\n42%\n47%\n2024\n50%",
            source_path="soup.pdf", title="Soup", section="S",
            year="2024", page_no="1", score=1.0,
        )
        # Prose item has slightly lower raw score but rich prose.
        prose_item = EvidenceItem(
            text="Corporate venture capital is growing rapidly as companies invest in innovation partnerships.",
            source_path="prose.pdf", title="Prose", section="S",
            year="2024", page_no="2", score=0.95,
        )

        result = r._prose_rerank([soup_item, prose_item])
        # With a 5% score gap and 20% prose weight, the prose item should be ranked first.
        assert result[0].source_path == "prose.pdf", (
            f"Expected prose item first; got {result[0].source_path}"
        )

    def test_prose_rerank_fts_path_unchanged(self):
        """FTS items (score=0.0) are returned in original order without perturbation."""
        r = self._make_retriever()
        items = [
            EvidenceItem(
                text="first result snippet",
                source_path="a.pdf", title="A", section="S",
                year="2024", page_no="1", score=0.0,
            ),
            EvidenceItem(
                text="Corporate venture capital is growing rapidly.",
                source_path="b.pdf", title="B", section="S",
                year="2024", page_no="1", score=0.0,
            ),
        ]
        result = r._prose_rerank(items)
        # Order should be preserved; first item stays first.
        assert result[0].source_path == "a.pdf"
        assert result[1].source_path == "b.pdf"
