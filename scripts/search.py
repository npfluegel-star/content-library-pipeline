"""
search.py — Keyword (FTS5) + optional semantic search CLI for CVC Content Library.

Usage:
  python scripts/search.py "<query>" [--base PATH] [--limit N] [--semantic]

Modes:
  default   : FTS5 full-text search with BM25 ranking
  --semantic: Hybrid — FTS5 candidates reranked by cosine similarity from semantic.py
              (falls back to pure semantic if FTS returns nothing)
"""

import argparse
import os
import sqlite3
import sys

DEFAULT_BASE = os.path.expanduser("~/content-library")
DB_SUBPATH   = "db/library.db"


# ══════════════════════════════════════════════════════════════════════════════
# FTS5 search
# ══════════════════════════════════════════════════════════════════════════════

def fts_search(query, db_path, limit=20):
    """
    Full-text search using FTS5 BM25 ranking.
    Returns list of (source_path, title, section, year, page_no, snippet).
    """
    conn = sqlite3.connect(db_path)
    try:
        cur = conn.cursor()
        cur.execute(
            """
            SELECT source_path, title, section, year, page_no,
                   snippet(pages, 5, '[', ']', '…', 32)
            FROM pages
            WHERE pages MATCH ?
            ORDER BY rank
            LIMIT ?
            """,
            (query, limit),
        )
        rows = cur.fetchall()
    except sqlite3.OperationalError as e:
        # FTS5 query syntax errors — try plain LIKE fallback
        rows = []
    finally:
        conn.close()
    return rows


def fts_search_with_rowids(query, db_path, limit=50):
    """
    Like fts_search but also returns rowid for mapping to chunk indices.
    Returns list of (rowid, source_path, title, section, year, page_no, text).
    """
    conn = sqlite3.connect(db_path)
    try:
        cur = conn.cursor()
        cur.execute(
            """
            SELECT rowid, source_path, title, section, year, page_no, text
            FROM pages
            WHERE pages MATCH ?
            ORDER BY rank
            LIMIT ?
            """,
            (query, limit),
        )
        rows = cur.fetchall()
    except sqlite3.OperationalError:
        rows = []
    finally:
        conn.close()
    return rows


# ══════════════════════════════════════════════════════════════════════════════
# Hybrid: FTS → semantic rerank
# ══════════════════════════════════════════════════════════════════════════════

def semantic_search(query, base, limit=10):
    """
    Semantic-only or hybrid search.

    Strategy:
    1. Run FTS5 to get candidate pages (up to 100)
    2. Map candidate pages to chunk indices (by matching source_path + page_no)
    3. Rerank using cosine similarity from the semantic index
    4. If FTS returns 0 results, fall back to pure semantic ranking
    """
    # Import semantic module from the same scripts/ directory
    scripts_dir = os.path.dirname(os.path.abspath(__file__))
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)

    try:
        import semantic as sem
    except ImportError as e:
        print(f"semantic search unavailable: cannot import semantic.py ({e})")
        return None

    # Check index exists
    npz_path  = os.path.join(base, sem.INDEX_NPZ)
    json_path = os.path.join(base, sem.CHUNKS_JSON)

    if not os.path.exists(npz_path) or not os.path.exists(json_path):
        print("semantic search unavailable: index not built — run: python scripts/semantic.py --base PATH --build")
        return None

    import json
    with open(json_path) as f:
        chunks_meta = json.load(f)

    db_path = os.path.join(base, DB_SUBPATH)

    # Try FTS candidates first
    fts_rows = fts_search_with_rowids(query, db_path, limit=100)

    if fts_rows:
        # Map FTS hits (source_path + page_no) to chunk indices
        # Build a lookup: (source_path, page_no) -> [chunk_idx, ...]
        page_to_chunks = {}
        for idx, chunk in enumerate(chunks_meta):
            key = (chunk["source_path"], str(chunk["page_no"]))
            page_to_chunks.setdefault(key, []).append(idx)

        candidate_indices = []
        for row in fts_rows:
            _, sp, title, section, year, page_no, text = row
            key = (sp, str(page_no))
            candidate_indices.extend(page_to_chunks.get(key, []))

        # Deduplicate preserving order
        seen = set()
        unique_candidates = []
        for i in candidate_indices:
            if i not in seen:
                seen.add(i)
                unique_candidates.append(i)

        results, backend = sem.query_index(
            query, base, limit=limit, fts_candidates=unique_candidates or None
        )
    else:
        # Pure semantic search (no FTS hits)
        results, backend = sem.query_index(query, base, limit=limit)

    return results, backend


# ══════════════════════════════════════════════════════════════════════════════
# Printing
# ══════════════════════════════════════════════════════════════════════════════

def print_fts_results(rows, limit):
    count = 0
    for source_path, title, section, year, page_no, snippet in rows[:limit]:
        section_str = section or ""
        label = f"{section_str} | {title} | p.{page_no}" if section_str else f"{title} | p.{page_no}"
        print(f"  {label}")
        print(f"  {snippet}\n")
        count += 1
    return count


def print_semantic_results(results, backend):
    if results is None:
        return 0
    count = 0
    for rank, (score, chunk, snip) in enumerate(results, 1):
        section = chunk.get("section") or ""
        title   = chunk.get("title")   or ""
        page_no = chunk.get("page_no") or ""
        label   = f"{section} | {title} | p.{page_no}" if section else f"{title} | p.{page_no}"
        print(f"{rank:2d}. {label}  (sim={score:.4f})")
        print(f"    {snip[:200]}\n")
        count += 1
    return count


# ══════════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Search the CVC Content Library")
    parser.add_argument("query",       help="Search query")
    parser.add_argument("--base",      type=os.path.expanduser, default=DEFAULT_BASE, help="Path to BASE directory")
    parser.add_argument("--limit", "-n", type=int, default=10, help="Max results")
    parser.add_argument("--semantic",  action="store_true",
                        help="Use semantic (vector) search with hybrid FTS reranking")
    args = parser.parse_args()

    db_path = os.path.join(args.base, DB_SUBPATH)
    if not os.path.exists(db_path):
        print(f"ERROR: database not found at {db_path}", file=sys.stderr)
        sys.exit(1)

    if args.semantic:
        print(f"[Semantic / hybrid search]  query={args.query!r}\n")
        result = semantic_search(args.query, args.base, limit=args.limit)
        if result is None:
            # Error already printed inside semantic_search
            sys.exit(0)
        results, backend = result
        if results is None:
            # backend string holds the error message
            print(f"semantic search unavailable: {backend}")
            sys.exit(0)
        print(f"Backend: {backend}")
        n = print_semantic_results(results, backend)
        if n == 0:
            print("(no results)")
    else:
        print(f"[FTS5 keyword search]  query={args.query!r}\n")
        rows = fts_search(args.query, db_path, limit=args.limit)
        n = print_fts_results(rows, args.limit)
        if n == 0:
            print("(no results)")


if __name__ == "__main__":
    main()
