"""Tests for voicemine hardening — P3-J1.

Verifies:
- prose_density helper scores prose higher than number-soup
- mine_lexicon excludes pure-number / chart tokens
- build_exemplar_pool filters out number-soup passages
- build_exemplar_pool prefers prose-dense passages
- build_exemplar_pool reaches target size when enough prose passages exist
- build_exemplar_pool deduplicates near-identical passages
- voice_report() returns the expected keys and types

All tests run offline (CVC_LLM_BACKEND=mock), no network, no live model.
"""

import inspect
import pathlib
import sys

import pytest

# Ensure repo root on sys.path so `import cce` works regardless of invocation.
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

from cce.contracts import EvidenceItem
from cce.adapters.generator_mock import MockGenerator


# ---------------------------------------------------------------------------
# Reference texts used in multiple tests
# ---------------------------------------------------------------------------

NUMBER_SOUP = "33%\n42%\n47%\n2024\n50%"

PROSE_TEXT = (
    "Corporate venture capital programs enable large enterprises to invest "
    "strategically in startups for both financial return and innovation access. "
    "Portfolio construction in deep tech and climate innovation requires "
    "balancing strategic fit with standalone financial merit. "
    "Practitioners evaluate diligence differently from traditional VC frameworks."
)


# ---------------------------------------------------------------------------
# Fixture helpers
# ---------------------------------------------------------------------------

def _make_prose_item(n: int) -> EvidenceItem:
    """Create a prose-rich EvidenceItem for fixture use."""
    return EvidenceItem(
        text=(
            f"Prose passage {n}: corporate venture capital strategy enables "
            "large enterprises to invest in startups for financial return and "
            "innovation access. Portfolio construction balances strategic fit "
            "with standalone financial merit. Practitioners evaluate diligence "
            "against traditional VC frameworks and deep tech investment criteria."
        ),
        source_path=f"docs/prose_{n}.pdf",
        title=f"Prose Document {n}",
        section="Strategy",
        year="2023",
        page_no=str(n),
        score=0.8,
    )


def _make_soup_item(n: int) -> EvidenceItem:
    """Create a number-soup (chart) EvidenceItem for fixture use."""
    return EvidenceItem(
        text="33%\n42%\n47%\n2024\n50%",
        source_path=f"docs/chart_{n}.pdf",
        title=f"Chart Page {n}",
        section="Data",
        year="2024",
        page_no=str(n),
        score=0.5,
    )


@pytest.fixture
def mixed_corpus() -> list[EvidenceItem]:
    """50 prose passages + 5 number-soup passages."""
    items = [_make_prose_item(i) for i in range(1, 51)]
    items += [_make_soup_item(i) for i in range(1, 6)]
    return items


@pytest.fixture
def mock_gen() -> MockGenerator:
    return MockGenerator()


# ---------------------------------------------------------------------------
# prose_density helper
# ---------------------------------------------------------------------------

class TestProseDensity:
    def test_number_soup_scores_below_threshold(self):
        """Pure number-soup should score well below 0.3."""
        from cce.voicemine import prose_density
        score = prose_density(NUMBER_SOUP)
        assert score < 0.3, f"Expected number-soup density < 0.3, got {score:.3f}"

    def test_prose_scores_above_threshold(self):
        """Well-written prose should score above 0.7."""
        from cce.voicemine import prose_density
        score = prose_density(PROSE_TEXT)
        assert score > 0.7, f"Expected prose density > 0.7, got {score:.3f}"

    def test_prose_scores_strictly_higher_than_soup(self):
        """Prose density must exceed number-soup density."""
        from cce.voicemine import prose_density
        assert prose_density(PROSE_TEXT) > prose_density(NUMBER_SOUP)

    def test_empty_string_returns_zero(self):
        from cce.voicemine import prose_density
        assert prose_density("") == 0.0

    def test_whitespace_only_returns_zero(self):
        from cce.voicemine import prose_density
        assert prose_density("   \n\t  ") == 0.0

    def test_returns_float_between_zero_and_one(self):
        from cce.voicemine import prose_density
        for text in [NUMBER_SOUP, PROSE_TEXT, "", "hello world", "123 456"]:
            result = prose_density(text)
            assert isinstance(result, float)
            assert 0.0 <= result <= 1.0, f"prose_density out of range for {text!r}: {result}"


# ---------------------------------------------------------------------------
# mine_lexicon — excludes pure-number / chart tokens
# ---------------------------------------------------------------------------

class TestMineLexiconHardening:
    def test_excludes_pure_digit_tokens(self):
        """Pure digit tokens like '33', '42', '50' must not appear in the lexicon."""
        from cce.voicemine import mine_lexicon
        passages = [
            PROSE_TEXT + " venture capital portfolio strategy",
            "33% 42% 47% 2024 50% quarterly figures slide",
            PROSE_TEXT + " deep tech climate innovation thesis",
        ]
        result = mine_lexicon(passages)
        for term in result:
            # No term should be composed purely of digits (with or without %)
            stripped = term.replace("%", "").replace(",", "").strip()
            assert not stripped.isdigit(), f"Digit-only term leaked into lexicon: {term!r}"

    def test_excludes_year_tokens(self):
        """Four-digit year strings like '2024' must not appear in the lexicon."""
        from cce.voicemine import mine_lexicon
        passages = [
            PROSE_TEXT,
            "2024 2023 2022 2021 annual report figures quarterly results",
            PROSE_TEXT + " strategic portfolio construction diligence",
        ]
        result = mine_lexicon(passages)
        for term in result:
            assert not (term.strip().isdigit() and len(term.strip()) == 4), \
                f"Year token leaked into lexicon: {term!r}"

    def test_all_returned_terms_are_alpha_rich(self):
        """Every term in the result must contain at least 2 alphabetic characters."""
        from cce.voicemine import mine_lexicon
        passages = [PROSE_TEXT] * 5 + [NUMBER_SOUP] * 3
        result = mine_lexicon(passages)
        assert len(result) > 0, "Expected non-empty lexicon from mixed corpus"
        for term in result:
            alpha_chars = sum(1 for c in term if c.isalpha())
            assert alpha_chars >= 2, f"Non-alpha-rich term in lexicon: {term!r}"

    def test_domain_terms_still_present_in_mixed_corpus(self):
        """Domain terms from prose should still appear even when soup passages are present."""
        from cce.voicemine import mine_lexicon
        passages = [PROSE_TEXT] * 5 + [NUMBER_SOUP] * 5
        result = mine_lexicon(passages)
        terms_lower = " ".join(result).lower()
        assert any(
            kw in terms_lower
            for kw in ["venture", "capital", "portfolio", "strategic", "innovation", "diligence"]
        ), f"No domain terms in lexicon from mixed corpus: {result[:10]}"

    def test_pure_soup_corpus_returns_empty_or_no_digit_terms(self):
        """Corpus of only number-soup should return only alpha-rich terms or empty."""
        from cce.voicemine import mine_lexicon
        passages = [NUMBER_SOUP] * 5
        result = mine_lexicon(passages)
        for term in result:
            alpha_chars = sum(1 for c in term if c.isalpha())
            assert alpha_chars >= 2, f"Digit-only term in lexicon from soup corpus: {term!r}"


# ---------------------------------------------------------------------------
# build_exemplar_pool — filters noise, prefers prose, deduplicates
# ---------------------------------------------------------------------------

class TestBuildExemplarPoolHardening:
    def test_excludes_number_soup_passages(self, mixed_corpus):
        """Number-soup entries must not appear in the exemplar pool."""
        from cce.voicemine import build_exemplar_pool
        result = build_exemplar_pool(mixed_corpus, k=40)
        for item in result:
            assert item["text"] != NUMBER_SOUP, (
                "Number-soup passage leaked into exemplar pool"
            )

    def test_all_pool_entries_are_prose_dense(self, mixed_corpus):
        """Every entry in the pool must have prose_density >= 0.4."""
        from cce.voicemine import build_exemplar_pool, prose_density
        result = build_exemplar_pool(mixed_corpus, k=10)
        assert len(result) > 0, "Expected non-empty pool from mixed corpus"
        for item in result:
            d = prose_density(item["text"])
            assert d >= 0.4, (
                f"Low-density passage in pool (density={d:.3f}): {item['text'][:60]!r}"
            )

    def test_reaches_target_size_when_enough_prose_exists(self, mixed_corpus):
        """When >= k prose passages exist, pool should reach exactly k items."""
        from cce.voicemine import build_exemplar_pool
        # mixed_corpus has 50 prose passages; k=40 is reachable
        result = build_exemplar_pool(mixed_corpus, k=40)
        assert len(result) == 40, (
            f"Expected pool size 40 (enough prose passages exist), got {len(result)}"
        )

    def test_deduplicates_identical_passages(self):
        """Identical passages should be collapsed to a single entry."""
        from cce.voicemine import build_exemplar_pool
        passages = [PROSE_TEXT] * 10
        result = build_exemplar_pool(passages, k=10)
        assert len(result) == 1, (
            f"Expected 1 unique entry after dedup of 10 identical passages, got {len(result)}"
        )

    def test_default_k_is_40(self):
        """Default k must be 40 (changed from original 20)."""
        from cce.voicemine import build_exemplar_pool
        sig = inspect.signature(build_exemplar_pool)
        default_k = sig.parameters["k"].default
        assert default_k == 40, f"Expected default k=40, got {default_k}"

    def test_number_soup_only_corpus_returns_empty(self):
        """A corpus of only number-soup should yield an empty pool."""
        from cce.voicemine import build_exemplar_pool
        passages = [NUMBER_SOUP] * 5
        result = build_exemplar_pool(passages, k=10)
        assert result == [], (
            f"Expected empty pool from number-soup corpus, got {len(result)} items"
        )

    def test_pool_size_capped_at_available_prose(self):
        """When fewer prose passages exist than k, pool size = number of prose passages."""
        from cce.voicemine import build_exemplar_pool
        # 3 distinct prose passages + 5 soup passages; k=20
        passages = [_make_prose_item(i) for i in range(1, 4)]
        passages += [_make_soup_item(i) for i in range(1, 6)]
        result = build_exemplar_pool(passages, k=20)
        assert len(result) == 3, (
            f"Expected 3 items (only 3 prose passages available), got {len(result)}"
        )


# ---------------------------------------------------------------------------
# voice_report
# ---------------------------------------------------------------------------

class TestVoiceReport:
    def test_returns_dict_with_required_keys(self, mixed_corpus, mock_gen):
        from cce.voicemine import voice_report
        report = voice_report(mixed_corpus, mock_gen)
        assert isinstance(report, dict)
        for key in ("lexicon", "exemplar_count", "guide_preview"):
            assert key in report, f"voice_report missing key {key!r}"

    def test_lexicon_is_list_of_strings(self, mixed_corpus, mock_gen):
        from cce.voicemine import voice_report
        report = voice_report(mixed_corpus, mock_gen)
        assert isinstance(report["lexicon"], list)
        for term in report["lexicon"]:
            assert isinstance(term, str), f"Non-string term in lexicon: {term!r}"

    def test_exemplar_count_is_positive_int(self, mixed_corpus, mock_gen):
        from cce.voicemine import voice_report
        report = voice_report(mixed_corpus, mock_gen)
        assert isinstance(report["exemplar_count"], int)
        assert report["exemplar_count"] > 0, "exemplar_count should be > 0 for prose corpus"

    def test_guide_preview_is_nonempty_string(self, mixed_corpus, mock_gen):
        from cce.voicemine import voice_report
        report = voice_report(mixed_corpus, mock_gen)
        assert isinstance(report["guide_preview"], str)
        assert len(report["guide_preview"]) > 0

    def test_guide_preview_is_truncated_to_500_chars(self, mixed_corpus, mock_gen):
        from cce.voicemine import voice_report
        report = voice_report(mixed_corpus, mock_gen)
        assert len(report["guide_preview"]) <= 500, (
            f"guide_preview should be <=500 chars, got {len(report['guide_preview'])}"
        )

    def test_exemplar_count_matches_default_pool(self, mixed_corpus, mock_gen):
        from cce.voicemine import voice_report, build_exemplar_pool
        report = voice_report(mixed_corpus, mock_gen)
        pool = build_exemplar_pool(mixed_corpus)  # default k=40
        assert report["exemplar_count"] == len(pool), (
            f"exemplar_count {report['exemplar_count']} != pool size {len(pool)}"
        )

    def test_lexicon_excludes_number_tokens(self, mixed_corpus, mock_gen):
        """voice_report lexicon should not contain pure-digit terms."""
        from cce.voicemine import voice_report
        report = voice_report(mixed_corpus, mock_gen)
        for term in report["lexicon"]:
            stripped = term.replace("%", "").strip()
            assert not stripped.isdigit(), (
                f"Digit-only term in voice_report lexicon: {term!r}"
            )
