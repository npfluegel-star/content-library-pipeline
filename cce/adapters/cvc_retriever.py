"""CVCRetriever — wraps search.semantic_search / fts_search -> list[EvidenceItem].

Implements the Retriever protocol.  The repo's scripts/ directory is inserted on
sys.path (same technique as mcp_server.py) so that `import search` resolves to
scripts/search.py without touching installed packages.

Return-value footguns from search.semantic_search:
  - bare None   : module or index missing — fall back to fts_search
  - (None, err) : query_index failed — fall back to fts_search
  - (list, str) : success — map to EvidenceItem list
"""

import os
import sys

# Insert scripts/ on sys.path so `import search` resolves to scripts/search.py,
# mirroring the pattern used in mcp_server.py.
_SCRIPTS_DIR = os.path.join(
    os.path.dirname(  # repo root
        os.path.dirname(  # cce/
            os.path.dirname(os.path.abspath(__file__))  # cce/adapters/
        )
    ),
    "scripts",
)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

import search  # noqa: E402  (intentional deferred-path import)

import cce.config as _cfg
from cce.contracts import EvidenceItem

# ---------------------------------------------------------------------------
# Prose-density reranking constants
# ---------------------------------------------------------------------------

# Minimum alphabetic characters in a line to count as a prose line.
_PROSE_MIN_ALPHA_LEN = 5
# Minimum fraction of alphabetic characters for a line to be prose.
_PROSE_MIN_ALPHA_FRAC = 0.40
# Weight given to the prose-density score when blending with the retrieval score.
# A small weight preserves the semantic ordering while lightly preferring
# prose-rich chunks over chart-noise pages at similar relevance.
_PROSE_RERANK_WEIGHT = 0.20


class CVCRetriever:
    """Retrieve EvidenceItems from the CVC Content Library.

    Parameters
    ----------
    base:
        Override the library root (default: cce.config.BASE / CVC_BASE).
        Useful in tests that point at a fixture directory.
    """

    def __init__(self, base: str | None = None) -> None:
        self._base = base or _cfg.BASE
        self._db_path = os.path.join(self._base, "db", "library.db")

    # ------------------------------------------------------------------
    # Retriever protocol
    # ------------------------------------------------------------------

    def retrieve(self, query: str, *, limit: int = 8) -> list[EvidenceItem]:
        """Return up to *limit* EvidenceItems relevant to *query*.

        Tries semantic_search first; falls back to fts_search when semantic
        is unavailable or returns a None result set.
        """
        items: list[EvidenceItem] = []
        semantic_ok = False

        try:
            result = search.semantic_search(query, self._base, limit)
            if result is not None:
                results, _backend = result
                if results is not None:
                    items = [
                        self._map_semantic(score, chunk, snip)
                        for score, chunk, snip in results
                    ]
                    semantic_ok = True
        except Exception:
            pass

        if not semantic_ok:
            try:
                rows = search.fts_search(query, self._db_path, limit)
                items = [self._map_fts(row) for row in rows]
            except Exception:
                pass

        return self._prose_rerank(self._dedupe(items))

    # ------------------------------------------------------------------
    # Mapping helpers
    # ------------------------------------------------------------------

    def _map_semantic(
        self, score: float, chunk: dict, snip: str
    ) -> EvidenceItem:
        """Map a semantic (score, chunk_dict, snippet) triple to EvidenceItem."""
        return EvidenceItem(
            text=chunk.get("text", snip) or snip,
            source_path=chunk.get("source_path", "") or "",
            title=chunk.get("title", "") or "",
            section=chunk.get("section", "") or "",
            year=str(chunk.get("year", "") or ""),
            page_no=str(chunk.get("page_no", "") or ""),
            score=float(score),
        )

    def _map_fts(self, row: tuple) -> EvidenceItem:
        """Map an FTS result tuple to EvidenceItem (score defaults to 0.0)."""
        source_path, title, section, year, page_no, snippet = row
        return EvidenceItem(
            text=snippet or "",
            source_path=source_path or "",
            title=title or "",
            section=section or "",
            year=str(year or ""),
            page_no=str(page_no or ""),
            score=0.0,
        )

    # ------------------------------------------------------------------
    # Deduplication
    # ------------------------------------------------------------------

    def _dedupe(self, items: list[EvidenceItem]) -> list[EvidenceItem]:
        """Deduplicate by (source_path, page_no), keeping the highest-score item.

        Preserves the order of first occurrence.
        """
        index: dict[tuple, int] = {}  # key -> position in `result`
        result: list[EvidenceItem] = []

        for item in items:
            key = (item.source_path, item.page_no)
            if key not in index:
                index[key] = len(result)
                result.append(item)
            elif item.score > result[index[key]].score:
                result[index[key]] = item

        return result

    # ------------------------------------------------------------------
    # Prose-density helpers
    # ------------------------------------------------------------------

    def _prose_density(self, text: str) -> float:
        """Return a prose-density score in [0, 1] for *text*.

        Computed as the fraction of non-empty lines that contain enough
        alphabetic characters to be considered prose.  Higher = more prose;
        lower = more chart-noise / number-soup.

        Parameters
        ----------
        text:
            Raw evidence text from a retrieved chunk.

        Returns
        -------
        float
            A score in [0, 1]; 0.0 for pure number-soup, 1.0 for all-prose.
        """
        if not text:
            return 0.0
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        if not lines:
            return 0.0
        prose_count = 0
        for line in lines:
            alpha_chars = sum(1 for c in line if c.isalpha())
            if (
                alpha_chars >= _PROSE_MIN_ALPHA_LEN
                and alpha_chars / len(line) >= _PROSE_MIN_ALPHA_FRAC
            ):
                prose_count += 1
        return prose_count / len(lines)

    def _prose_rerank(self, items: list[EvidenceItem]) -> list[EvidenceItem]:
        """Lightly re-rank items to prefer prose-rich evidence over chart-noise.

        Blends the original retrieval score (normalised) with a prose-density
        score so that items with meaningful prose sentences are preferred over
        pure number-soup pages when retrieval scores are close.

        If all items have score 0.0 (FTS fallback path) the list is returned
        unchanged to avoid perturbing keyword-ranked order.

        Parameters
        ----------
        items:
            Deduplicated list of EvidenceItems in retrieval order.

        Returns
        -------
        list[EvidenceItem]
            Items sorted by the blended score (descending).
        """
        if not items:
            return items

        max_score = max(it.score for it in items)
        if max_score == 0.0:
            # FTS path: all scores are 0 — do not perturb order.
            return items

        def _blend(item: EvidenceItem) -> float:
            normalised = item.score / max_score
            return (
                normalised * (1.0 - _PROSE_RERANK_WEIGHT)
                + self._prose_density(item.text) * _PROSE_RERANK_WEIGHT
            )

        return sorted(items, key=_blend, reverse=True)
