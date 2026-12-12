"""
semantic.py — Semantic/vector search layer for CVC Content Library.

Tiered backend:
  1. sentence-transformers (all-MiniLM-L6-v2)  — best quality
  2. scikit-learn TfidfVectorizer + cosine sim  — lightweight fallback
  3. Graceful error message if neither is available

Usage:
  python scripts/semantic.py --base PATH --build
      Chunk corpus from library.db, build embeddings, save to BASE/db/

  python scripts/semantic.py "query text" --base PATH [--limit N]
      Run semantic search and print ranked results.
"""

import argparse
import json
import os
import re
import sqlite3
import sys

# ── paths ──────────────────────────────────────────────────────────────────────
DEFAULT_BASE = os.path.expanduser("~/content-library")
DB_SUBPATH   = "db/library.db"
INDEX_NPZ    = "db/semantic_index.npz"
CHUNKS_JSON  = "db/chunks.json"

# ── chunking params ────────────────────────────────────────────────────────────
CHUNK_CHARS   = 2000   # ~500 tokens @ 4 chars/token
OVERLAP_CHARS = 400    # ~100-token overlap


# ══════════════════════════════════════════════════════════════════════════════
# Backend detection
# ══════════════════════════════════════════════════════════════════════════════

def _try_sentence_transformers():
    try:
        from sentence_transformers import SentenceTransformer
        import numpy as np
        model = SentenceTransformer("all-MiniLM-L6-v2")
        return "sentence-transformers", model, np
    except Exception as e:
        return None, None, str(e)


def _try_tfidf():
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity
        import numpy as np
        return "tfidf", (TfidfVectorizer, cosine_similarity), np
    except Exception as e:
        return None, None, str(e)


# ══════════════════════════════════════════════════════════════════════════════
# Chunking
# ══════════════════════════════════════════════════════════════════════════════

def _chunk_text(text, chunk_size=CHUNK_CHARS, overlap=OVERLAP_CHARS):
    """Split text into overlapping character-window chunks."""
    if not text or len(text.strip()) < 20:
        return []
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == len(text):
            break
        start = end - overlap
    return chunks


def _load_pages(db_path):
    """Yield (source_path, title, section, year, page_no, text) from pages table."""
    conn = sqlite3.connect(db_path)
    try:
        cur = conn.cursor()
        cur.execute(
            "SELECT source_path, title, section, year, page_no, text FROM pages"
        )
        for row in cur:
            yield row
    finally:
        conn.close()


def build_chunks(db_path):
    """Return list of chunk dicts from all pages in library.db."""
    chunks_meta = []
    for source_path, title, section, year, page_no, text in _load_pages(db_path):
        if not text:
            continue
        sub_chunks = _chunk_text(text)
        for idx, chunk_text in enumerate(sub_chunks):
            chunks_meta.append({
                "source_path": source_path or "",
                "title":       title or "",
                "section":     section or "",
                "year":        year or "",
                "page_no":     page_no,
                "chunk_idx":   idx,
                "text":        chunk_text,
            })
    return chunks_meta


# ══════════════════════════════════════════════════════════════════════════════
# Build index
# ══════════════════════════════════════════════════════════════════════════════

def build_index(base, verbose=True):
    db_path    = os.path.join(base, DB_SUBPATH)
    npz_path   = os.path.join(base, INDEX_NPZ)
    json_path  = os.path.join(base, CHUNKS_JSON)

    if not os.path.exists(db_path):
        print(f"ERROR: database not found at {db_path}", file=sys.stderr)
        sys.exit(1)

    # ── detect backend ──────────────────────────────────────────────────────
    backend, model_or_tools, np_or_err = _try_sentence_transformers()
    if backend is None:
        st_err = np_or_err
        print(f"sentence-transformers unavailable ({st_err}), trying TF-IDF…")
        backend, model_or_tools, np_or_err = _try_tfidf()
    if backend is None:
        print(f"semantic search unavailable: {np_or_err}")
        sys.exit(0)

    import numpy as np

    # ── chunk corpus ────────────────────────────────────────────────────────
    if verbose:
        print("Chunking corpus from library.db …")
    chunks_meta = build_chunks(db_path)
    if not chunks_meta:
        print("No chunks produced — is library.db populated?")
        sys.exit(1)
    chunk_texts = [c["text"] for c in chunks_meta]
    if verbose:
        print(f"  {len(chunks_meta)} chunks from {len(set(c['source_path'] for c in chunks_meta))} sources")

    # ── compute embeddings ──────────────────────────────────────────────────
    if backend == "sentence-transformers":
        if verbose:
            print(f"Computing embeddings with sentence-transformers (all-MiniLM-L6-v2) …")
        embeddings = model_or_tools.encode(
            chunk_texts,
            batch_size=64,
            show_progress_bar=verbose,
            convert_to_numpy=True,
        )
    else:  # tfidf
        TfidfVectorizer, cosine_similarity = model_or_tools
        if verbose:
            print("Computing TF-IDF vectors (scikit-learn fallback) …")
        vectorizer = TfidfVectorizer(max_features=30000, sublinear_tf=True)
        embeddings = vectorizer.fit_transform(chunk_texts)
        # Save vectorizer vocabulary for query time
        vocab_path = os.path.join(base, "db/tfidf_vocab.json")
        with open(vocab_path, "w") as f:
            json.dump({
                "vocabulary_": {k: int(v) for k, v in vectorizer.vocabulary_.items()},
                "idf_":        vectorizer.idf_.tolist(),
            }, f)
        if verbose:
            print(f"  Saved TF-IDF vocab to {vocab_path}")
        # Convert sparse to dense numpy for npz storage
        embeddings = embeddings.toarray().astype("float32")

    # ── persist ─────────────────────────────────────────────────────────────
    os.makedirs(os.path.dirname(npz_path), exist_ok=True)
    np.savez_compressed(npz_path, embeddings=embeddings.astype("float32"))
    with open(json_path, "w") as f:
        json.dump(chunks_meta, f)

    if verbose:
        print(f"\nIndex saved:")
        print(f"  {npz_path}  ({embeddings.shape[0]} vectors × {embeddings.shape[1]} dims)")
        print(f"  {json_path}")
        print(f"Backend used: {backend}")
    return backend, len(chunks_meta)


# ══════════════════════════════════════════════════════════════════════════════
# Query
# ══════════════════════════════════════════════════════════════════════════════

def _snippet(text, query, window=200):
    """Return a short snippet of text near the first query keyword."""
    q_words = re.findall(r"\w+", query.lower())
    best_pos = 0
    best_score = 0
    words_in_text = re.findall(r"\w+", text.lower())
    for i, w in enumerate(words_in_text):
        score = sum(1 for q in q_words if q in w)
        if score > best_score:
            best_score = score
            # Find character position
            m = re.search(r"\b" + re.escape(w) + r"\b", text.lower())
            if m:
                best_pos = max(0, m.start() - 40)
    snippet = text[best_pos: best_pos + window].strip().replace("\n", " ")
    return snippet


def _cosine_sim_numpy(a, B):
    """Cosine similarity between vector a (1-D) and matrix B (N×D)."""
    import numpy as np
    a = a.flatten()
    a_norm = np.linalg.norm(a)
    if a_norm == 0:
        return np.zeros(B.shape[0])
    B_norms = np.linalg.norm(B, axis=1)
    B_norms[B_norms == 0] = 1e-9
    return (B @ a) / (B_norms * a_norm)


def query_index(query, base, limit=10, fts_candidates=None):
    """
    Rank chunks by semantic similarity to `query`.

    Parameters
    ----------
    query          : str
    base           : str  path to BASE
    limit          : int  max results
    fts_candidates : list[int] | None
        If given, only rank these chunk indices (hybrid mode).
        If None, rank all chunks.

    Returns
    -------
    list of (score, chunk_dict, snippet_str)
    """
    import numpy as np

    npz_path  = os.path.join(base, INDEX_NPZ)
    json_path = os.path.join(base, CHUNKS_JSON)

    if not os.path.exists(npz_path) or not os.path.exists(json_path):
        return None, "Index not built — run with --build first"

    data       = np.load(npz_path)
    embeddings = data["embeddings"]
    with open(json_path) as f:
        chunks_meta = json.load(f)

    # ── detect backend ──────────────────────────────────────────────────────
    vocab_path = os.path.join(base, "db/tfidf_vocab.json")
    if os.path.exists(vocab_path):
        backend = "tfidf"
    else:
        backend = "sentence-transformers"

    if backend == "sentence-transformers":
        st_backend, model, _ = _try_sentence_transformers()
        if st_backend is None:
            return None, "sentence-transformers unavailable at query time"
        q_vec = model.encode([query], convert_to_numpy=True)[0]
    else:
        # TF-IDF query
        tf_backend, tools, _ = _try_tfidf()
        if tf_backend is None:
            return None, "scikit-learn unavailable at query time"
        TfidfVectorizer, cosine_similarity = tools
        with open(vocab_path) as f:
            vocab_data = json.load(f)
        import numpy as np
        vec = TfidfVectorizer()
        vec.vocabulary_ = vocab_data["vocabulary_"]
        vec.idf_        = np.array(vocab_data["idf_"])
        vec._tfidf      = type("_", (), {"_idf_diag": None})()
        # Re-build a minimal transformer manually
        from sklearn.feature_extraction.text import TfidfVectorizer as TFV
        from sklearn.feature_extraction.text import TfidfTransformer
        cv  = TFV(vocabulary=vocab_data["vocabulary_"])
        tf_ = TfidfTransformer()
        tf_.idf_ = np.array(vocab_data["idf_"])
        tf_._idf_diag = np.diag(tf_.idf_)
        q_count = cv.transform([query])
        q_vec   = tf_.transform(q_count).toarray()[0]

    # ── subset to candidates if hybrid ──────────────────────────────────────
    if fts_candidates is not None:
        indices    = np.array(fts_candidates, dtype=int)
        sub_embs   = embeddings[indices]
        sub_meta   = [chunks_meta[i] for i in indices]
    else:
        indices    = np.arange(len(chunks_meta))
        sub_embs   = embeddings
        sub_meta   = chunks_meta

    sims = _cosine_sim_numpy(q_vec, sub_embs)

    top_k = min(limit, len(sims))
    top_idx = sims.argsort()[::-1][:top_k]

    results = []
    for i in top_idx:
        score  = float(sims[i])
        chunk  = sub_meta[i]
        snip   = _snippet(chunk["text"], query)
        results.append((score, chunk, snip))

    return results, backend


# ══════════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Semantic search for CVC Content Library")
    parser.add_argument("query",       nargs="?", help="Query string (omit when using --build)")
    parser.add_argument("--base",      type=os.path.expanduser, default=DEFAULT_BASE, help="Path to BASE directory")
    parser.add_argument("--build",     action="store_true",  help="Build the semantic index")
    parser.add_argument("--limit", "-n", type=int, default=10, help="Max results to return")
    args = parser.parse_args()

    if args.build:
        backend, n_chunks = build_index(args.base, verbose=True)
        print(f"\nDone. Backend={backend}, chunks={n_chunks}")
        return

    if not args.query:
        parser.print_help()
        sys.exit(1)

    results, backend = query_index(args.query, args.base, limit=args.limit)

    if results is None:
        print(f"semantic search unavailable: {backend}")
        sys.exit(0)

    print(f"Backend: {backend}")
    print(f"Query:   {args.query!r}\n")
    for rank, (score, chunk, snip) in enumerate(results, 1):
        section = chunk.get("section") or ""
        title   = chunk.get("title")   or ""
        page_no = chunk.get("page_no") or ""
        label   = f"{section} | {title} | p.{page_no}" if section else f"{title} | p.{page_no}"
        print(f"{rank:2d}. {label}  (sim={score:.4f})")
        print(f"    {snip[:180]}\n")


if __name__ == "__main__":
    main()
