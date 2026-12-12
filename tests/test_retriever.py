"""Tests for T2 — CVCRetriever.

Covers:
  - Unit tests for the None and (None, err) return paths from semantic_search,
    using a monkeypatched fake search module.
  - Deduplication by (source_path, page_no).
  - EvidenceItem.citation format on mapped items.
  - year and page_no remain strings.
  - Integration test against the real library.db (skipped when absent).
"""

import os
import sys
import types
import pathlib

import pytest

# Ensure repo root is importable regardless of pytest invocation cwd.
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

import cce.config as config
from cce.contracts import EvidenceItem

# ---------------------------------------------------------------------------
# Helpers — fake search module factories
# ---------------------------------------------------------------------------

def _make_fake_search(
    semantic_result,
    fts_rows=None,
):
    """Return a fake `search` module with controlled return values.

    Parameters
    ----------
    semantic_result:
        What semantic_search() returns.  Pass None for bare-None,
        or (None, "err") for the error-tuple path, or a list of
        (score, chunk_dict, snip) for success.
    fts_rows:
        What fts_search() returns (list of tuples).  Defaults to [].
    """
    if fts_rows is None:
        fts_rows = []

    mod = types.ModuleType("search")
    mod.semantic_search = lambda q, b, l: semantic_result
    mod.fts_search = lambda q, db, l: list(fts_rows)
    return mod


def _sample_fts_rows():
    return [
        ("docs/cvc.pdf", "CVC Report 2024", "Trends", "2024", "3", "snippet about trends"),
        ("docs/cvc.pdf", "CVC Report 2024", "Trends", "2024", "7", "another snippet"),
    ]


def _sample_semantic_results():
    return [
        (
            0.87,
            {
                "source_path": "docs/cvc.pdf",
                "title": "CVC Report 2024",
                "section": "Trends",
                "year": "2024",
                "page_no": "3",
                "chunk_idx": 0,
                "text": "CVC has grown significantly.",
            },
            "CVC has grown",
        ),
        (
            0.75,
            {
                "source_path": "docs/cvc.pdf",
                "title": "CVC Report 2024",
                "section": "Trends",
                "year": "2024",
                "page_no": "7",
                "chunk_idx": 0,
                "text": "Portfolio construction differs.",
            },
            "Portfolio construction",
        ),
    ]


# ---------------------------------------------------------------------------
# Unit tests — None return path (bare None from semantic_search)
# ---------------------------------------------------------------------------

def test_bare_none_falls_back_to_fts_empty(monkeypatch):
    """Bare None from semantic_search -> falls back to FTS -> returns []."""
    import cce.adapters.cvc_retriever as mod

    fake = _make_fake_search(semantic_result=None, fts_rows=[])
    monkeypatch.setattr(mod, "search", fake)

    r = mod.CVCRetriever(base="/fake/base")
    result = r.retrieve("corporate venture")
    assert result == []


def test_bare_none_falls_back_to_fts_with_rows(monkeypatch):
    """Bare None from semantic_search -> FTS fallback -> returns EvidenceItems."""
    import cce.adapters.cvc_retriever as mod

    fts_rows = _sample_fts_rows()
    fake = _make_fake_search(semantic_result=None, fts_rows=fts_rows)
    monkeypatch.setattr(mod, "search", fake)

    r = mod.CVCRetriever(base="/fake/base")
    result = r.retrieve("corporate venture")
    assert len(result) == len(fts_rows)
    # All results should be EvidenceItem instances
    for item in result:
        assert isinstance(item, EvidenceItem)


def test_bare_none_result_has_typed_fields(monkeypatch):
    """year and page_no are strings in the FTS fallback path."""
    import cce.adapters.cvc_retriever as mod

    fts_rows = [("docs/cvc.pdf", "CVC Report", "Intro", "2023", "5", "snippet")]
    fake = _make_fake_search(semantic_result=None, fts_rows=fts_rows)
    monkeypatch.setattr(mod, "search", fake)

    r = mod.CVCRetriever(base="/fake/base")
    result = r.retrieve("test")
    assert len(result) == 1
    item = result[0]
    assert isinstance(item.year, str)
    assert isinstance(item.page_no, str)
    assert item.year == "2023"
    assert item.page_no == "5"


# ---------------------------------------------------------------------------
# Unit tests — (None, errstr) return path
# ---------------------------------------------------------------------------

def test_none_err_tuple_falls_back_to_fts_empty(monkeypatch):
    """(None, errstr) from semantic_search -> falls back to FTS -> returns []."""
    import cce.adapters.cvc_retriever as mod

    fake = _make_fake_search(
        semantic_result=(None, "sentence-transformers unavailable"),
        fts_rows=[],
    )
    monkeypatch.setattr(mod, "search", fake)

    r = mod.CVCRetriever(base="/fake/base")
    result = r.retrieve("CVC diligence")
    assert result == []


def test_none_err_tuple_falls_back_to_fts_with_rows(monkeypatch):
    """(None, errstr) from semantic_search -> FTS fallback -> returns EvidenceItems."""
    import cce.adapters.cvc_retriever as mod

    fts_rows = _sample_fts_rows()
    fake = _make_fake_search(
        semantic_result=(None, "index not built"),
        fts_rows=fts_rows,
    )
    monkeypatch.setattr(mod, "search", fake)

    r = mod.CVCRetriever(base="/fake/base")
    result = r.retrieve("CVC diligence")
    assert len(result) == len(fts_rows)
    for item in result:
        assert isinstance(item, EvidenceItem)


def test_none_err_tuple_year_page_strings(monkeypatch):
    """year and page_no stay strings in the (None, err) -> FTS path."""
    import cce.adapters.cvc_retriever as mod

    fts_rows = [("docs/a.pdf", "Title", "Section", "2022", "11", "snip")]
    fake = _make_fake_search(
        semantic_result=(None, "model unavailable"),
        fts_rows=fts_rows,
    )
    monkeypatch.setattr(mod, "search", fake)

    r = mod.CVCRetriever(base="/fake/base")
    result = r.retrieve("test query")
    assert result[0].year == "2022"
    assert result[0].page_no == "11"
    assert isinstance(result[0].year, str)
    assert isinstance(result[0].page_no, str)


# ---------------------------------------------------------------------------
# Unit tests — successful semantic path
# ---------------------------------------------------------------------------

def test_semantic_success_returns_evidence_items(monkeypatch):
    """Successful semantic path -> EvidenceItems with scores."""
    import cce.adapters.cvc_retriever as mod

    sem_results = _sample_semantic_results()
    fake = _make_fake_search(semantic_result=(sem_results, "sentence-transformers"))
    monkeypatch.setattr(mod, "search", fake)

    r = mod.CVCRetriever(base="/fake/base")
    result = r.retrieve("portfolio construction")
    assert len(result) == len(sem_results)
    for item in result:
        assert isinstance(item, EvidenceItem)
        assert item.score > 0.0


def test_semantic_year_page_strings(monkeypatch):
    """year and page_no stay strings in the semantic path."""
    import cce.adapters.cvc_retriever as mod

    sem_results = [
        (0.9, {"source_path": "x.pdf", "title": "T", "section": "S",
               "year": "2024", "page_no": 7, "text": "txt"}, "snip"),
    ]
    fake = _make_fake_search(semantic_result=(sem_results, "sentence-transformers"))
    monkeypatch.setattr(mod, "search", fake)

    r = mod.CVCRetriever(base="/fake/base")
    result = r.retrieve("test")
    assert isinstance(result[0].year, str)
    assert isinstance(result[0].page_no, str)
    assert result[0].page_no == "7"  # numeric page_no coerced to str


# ---------------------------------------------------------------------------
# Unit tests — deduplication
# ---------------------------------------------------------------------------

def test_dedupe_same_source_page(monkeypatch):
    """Two chunks from same (source_path, page_no) -> only one item kept."""
    import cce.adapters.cvc_retriever as mod

    # Two chunks from the same page — different chunk_idx, same page
    sem_results = [
        (0.9, {"source_path": "docs/cvc.pdf", "title": "T", "section": "S",
               "year": "2024", "page_no": "3", "chunk_idx": 0, "text": "chunk A"}, "A"),
        (0.7, {"source_path": "docs/cvc.pdf", "title": "T", "section": "S",
               "year": "2024", "page_no": "3", "chunk_idx": 1, "text": "chunk B"}, "B"),
    ]
    fake = _make_fake_search(semantic_result=(sem_results, "sentence-transformers"))
    monkeypatch.setattr(mod, "search", fake)

    r = mod.CVCRetriever(base="/fake/base")
    result = r.retrieve("CVC")
    assert len(result) == 1
    # Higher-score item retained
    assert result[0].score == 0.9
    assert result[0].text == "chunk A"


def test_dedupe_different_pages_not_collapsed(monkeypatch):
    """Items from different pages are not deduplicated."""
    import cce.adapters.cvc_retriever as mod

    sem_results = [
        (0.9, {"source_path": "docs/cvc.pdf", "title": "T", "section": "S",
               "year": "2024", "page_no": "3", "chunk_idx": 0, "text": "pg3"}, ""),
        (0.8, {"source_path": "docs/cvc.pdf", "title": "T", "section": "S",
               "year": "2024", "page_no": "4", "chunk_idx": 0, "text": "pg4"}, ""),
    ]
    fake = _make_fake_search(semantic_result=(sem_results, "sentence-transformers"))
    monkeypatch.setattr(mod, "search", fake)

    r = mod.CVCRetriever(base="/fake/base")
    result = r.retrieve("CVC")
    assert len(result) == 2


# ---------------------------------------------------------------------------
# Unit tests — citation format
# ---------------------------------------------------------------------------

def test_citation_format_with_year(monkeypatch):
    """EvidenceItem.citation matches the documented format (section | title (year) | p.N)."""
    import cce.adapters.cvc_retriever as mod

    sem_results = [
        (0.8, {"source_path": "docs/x.pdf", "title": "Fund Playbook",
               "section": "Diligence", "year": "2023", "page_no": "12",
               "text": "text"}, "snip"),
    ]
    fake = _make_fake_search(semantic_result=(sem_results, "sentence-transformers"))
    monkeypatch.setattr(mod, "search", fake)

    r = mod.CVCRetriever(base="/fake/base")
    result = r.retrieve("diligence")
    assert len(result) == 1
    assert result[0].citation == "Diligence | Fund Playbook (2023) | p.12"


def test_citation_format_without_year(monkeypatch):
    """EvidenceItem.citation omits the year when year is empty."""
    import cce.adapters.cvc_retriever as mod

    sem_results = [
        (0.8, {"source_path": "docs/x.pdf", "title": "Portfolio Guide",
               "section": "Framework", "year": "", "page_no": "5",
               "text": "text"}, "snip"),
    ]
    fake = _make_fake_search(semantic_result=(sem_results, "sentence-transformers"))
    monkeypatch.setattr(mod, "search", fake)

    r = mod.CVCRetriever(base="/fake/base")
    result = r.retrieve("framework")
    assert len(result) == 1
    assert result[0].citation == "Framework | Portfolio Guide | p.5"


def test_citation_format_fts_path(monkeypatch):
    """Citation format is correct on the FTS fallback path too."""
    import cce.adapters.cvc_retriever as mod

    fts_rows = [("docs/y.pdf", "Annual Report", "Results", "2022", "9", "snip")]
    fake = _make_fake_search(semantic_result=None, fts_rows=fts_rows)
    monkeypatch.setattr(mod, "search", fake)

    r = mod.CVCRetriever(base="/fake/base")
    result = r.retrieve("results")
    assert result[0].citation == "Results | Annual Report (2022) | p.9"


# ---------------------------------------------------------------------------
# Integration test — real library.db (skipped when absent)
# ---------------------------------------------------------------------------

_LIBRARY_DB = os.path.join(config.BASE, "db", "library.db")


@pytest.mark.skipif(
    not os.path.exists(_LIBRARY_DB),
    reason=f"Real library.db not present at {_LIBRARY_DB}",
)
def test_integration_real_db_returns_evidence_items():
    """Against the real library, retrieve() returns >=1 EvidenceItem."""
    from cce.adapters.cvc_retriever import CVCRetriever

    r = CVCRetriever()
    results = r.retrieve("corporate venture diligence")
    assert len(results) >= 1
    for item in results:
        assert isinstance(item, EvidenceItem)


@pytest.mark.skipif(
    not os.path.exists(_LIBRARY_DB),
    reason=f"Real library.db not present at {_LIBRARY_DB}",
)
def test_integration_citation_format():
    """Citations from real DB match mcp_server.py format: section | title (year) | p.N."""
    from cce.adapters.cvc_retriever import CVCRetriever

    r = CVCRetriever()
    results = r.retrieve("corporate venture diligence", limit=4)
    assert results, "Expected at least one result"
    for item in results:
        # Citation must contain the pipe separators and 'p.'
        assert "|" in item.citation
        assert "p." in item.citation
        # year and page_no are strings
        assert isinstance(item.year, str)
        assert isinstance(item.page_no, str)


@pytest.mark.skipif(
    not os.path.exists(_LIBRARY_DB),
    reason=f"Real library.db not present at {_LIBRARY_DB}",
)
def test_integration_dedup_no_duplicate_source_page():
    """Returned items have unique (source_path, page_no) pairs."""
    from cce.adapters.cvc_retriever import CVCRetriever

    r = CVCRetriever()
    results = r.retrieve("corporate venture diligence", limit=8)
    keys = [(item.source_path, item.page_no) for item in results]
    assert len(keys) == len(set(keys)), "Duplicate (source_path, page_no) found"
