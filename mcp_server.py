#!/usr/bin/env python3
"""
CVC Content Library — MCP server.

Exposes a firm's published content library (reports, event summaries, playbooks,
talk transcripts) to Claude as searchable tools. Wraps the FTS5 keyword index + the MiniLM semantic index built
by the pipeline scripts.

Transports:
  stdio (default)              python mcp_server.py
  streamable HTTP (tailnet)    python mcp_server.py --http --host 0.0.0.0 --port 8770

Config:
  --base PATH  or  env CVC_BASE   (default ~/content-library)
"""
import argparse
import json
import os
import sqlite3
import sys

# The MiniLM model is already cached locally; don't phone home to HuggingFace on
# every startup/query. Keeps the server fast and fully offline-capable.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from mcp.server.fastmcp import FastMCP

BASE = os.environ.get("CVC_BASE", os.path.expanduser("~/content-library"))

# Make the pipeline's search/semantic modules importable.
SCRIPTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scripts")
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)
import search as kw            # noqa: E402  (fts_search, semantic_search)

DB_PATH = lambda: os.path.join(BASE, "db", "library.db")  # noqa: E731


# ──────────────────────────────────────────────────────────────────────────────
# Tools (plain functions; registered onto a FastMCP instance by build_mcp)
# ──────────────────────────────────────────────────────────────────────────────

def search_library(query: str, mode: str = "hybrid", limit: int = 8) -> str:
    """Search the firm's CVC content library.

    Args:
        query: What to look for, e.g. "how CVCs gain independence from the parent".
        mode:  "keyword" (fast exact/phrase FTS5), "semantic" (meaning-based / hybrid),
               or "hybrid" (default; semantic reranking of keyword candidates).
        limit: Max results (default 8).

    Returns ranked hits, each cited as `section | title (year) | p.N` with a snippet,
    so answers can be grounded in and attributed to the source documents.
    """
    limit = max(1, min(int(limit), 25))
    lines = []

    if mode == "keyword":
        rows = kw.fts_search(query, DB_PATH(), limit=limit)
        if not rows:
            return f'No keyword matches for "{query}". Try mode="semantic".'
        lines.append(f'Keyword (FTS5) results for "{query}":\n')
        for sp, title, section, year, page_no, snip in rows:
            yr = f" ({year})" if year else ""
            lines.append(f"• {section} | {title}{yr} | p.{page_no}\n    {snip.strip()}\n    source: {sp}")
        return "\n".join(lines)

    # semantic / hybrid
    out = kw.semantic_search(query, BASE, limit=limit)
    if not out:
        # semantic_search prints a reason and returns None → fall back to keyword
        rows = kw.fts_search(query, DB_PATH(), limit=limit)
        if not rows:
            return f'No matches for "{query}".'
        lines.append(f'Semantic index unavailable — keyword results for "{query}":\n')
        for sp, title, section, year, page_no, snip in rows:
            yr = f" ({year})" if year else ""
            lines.append(f"• {section} | {title}{yr} | p.{page_no}\n    {snip.strip()}\n    source: {sp}")
        return "\n".join(lines)

    results, backend = out
    lines.append(f'{mode.capitalize()} results for "{query}" (backend: {backend}):\n')
    for score, chunk, snip in results:
        section = chunk.get("section", "")
        title = chunk.get("title", "")
        year = chunk.get("year", "")
        page_no = chunk.get("page_no", "")
        sp = chunk.get("source_path", "")
        yr = f" ({year})" if year else ""
        lines.append(f"• [{score:.2f}] {section} | {title}{yr} | p.{page_no}\n    {snip.strip()}\n    source: {sp}")
    return "\n".join(lines)


def get_page(source: str, page: int) -> str:
    """Return the full text of one page from a source document.

    Args:
        source: A substring of the document title or its file path (e.g. "2025 Annual Report").
        page:   1-based page number.
    """
    conn = sqlite3.connect(DB_PATH())
    try:
        rows = conn.execute(
            "SELECT source_path, title, section, page_no, text FROM pages "
            "WHERE (source_path LIKE ? OR title LIKE ?) AND page_no = ? LIMIT 1",
            (f"%{source}%", f"%{source}%", str(page)),
        ).fetchall()
    finally:
        conn.close()
    if not rows:
        return f'No page {page} found matching "{source}".'
    sp, title, section, page_no, text = rows[0]
    return f"{section} | {title} | p.{page_no}\nsource: {sp}\n\n{text}"


def list_sections() -> str:
    """List the library's sections (taxonomy) with document and page counts."""
    conn = sqlite3.connect(DB_PATH())
    try:
        rows = conn.execute(
            "SELECT section, COUNT(DISTINCT title) docs, COUNT(*) pages "
            "FROM pages GROUP BY section ORDER BY section"
        ).fetchall()
        total_docs = conn.execute("SELECT COUNT(DISTINCT title) FROM pages").fetchone()[0]
        total_pages = conn.execute("SELECT COUNT(*) FROM pages").fetchone()[0]
    finally:
        conn.close()
    lines = [f"CVC Content Library — {total_docs} documents, {total_pages} pages\n"]
    for section, docs, pages in rows:
        lines.append(f"• {section or '(root)'} — {docs} docs, {pages} pages")
    return "\n".join(lines)


def library_stats() -> str:
    """Quick stats: document count, page count, year span, and search backends available."""
    conn = sqlite3.connect(DB_PATH())
    try:
        docs = conn.execute("SELECT COUNT(DISTINCT title) FROM pages").fetchone()[0]
        pages = conn.execute("SELECT COUNT(*) FROM pages").fetchone()[0]
        years = [y for (y,) in conn.execute(
            "SELECT DISTINCT year FROM pages WHERE year != '' ORDER BY year").fetchall()]
    finally:
        conn.close()
    has_sem = os.path.exists(os.path.join(BASE, "db", "semantic_index.npz"))
    span = f"{years[0]}–{years[-1]}" if years else "n/a"
    return (f"Documents: {docs}\nPages: {pages}\nYears: {span}\n"
            f"Keyword search: yes (FTS5)\nSemantic search: {'yes (MiniLM)' if has_sem else 'no'}")


# ──────────────────────────────────────────────────────────────────────────────
# FastMCP instance builder — tools are registered onto whichever instance we serve
# ──────────────────────────────────────────────────────────────────────────────

_TOOLS = [search_library, get_page, list_sections, library_stats]


def build_mcp(**kwargs):
    m = FastMCP("cvc-library", **kwargs)
    for fn in _TOOLS:
        m.tool()(fn)
    return m


# ──────────────────────────────────────────────────────────────────────────────
# Entrypoint
# ──────────────────────────────────────────────────────────────────────────────

def main():
    global BASE
    ap = argparse.ArgumentParser()
    ap.add_argument("--http", action="store_true", help="Serve over streamable HTTP")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8770)))
    ap.add_argument("--base", default=BASE, help="Library base dir (db/ lives under it)")
    ap.add_argument("--issuer", default=None,
                    help="Public HTTPS base URL (e.g. https://mcp.example.com). Enables the "
                         "OAuth-protected remote connector for claude.ai over Tailscale Funnel.")
    args = ap.parse_args()

    BASE = os.path.expanduser(args.base)

    # Railway: derive the public issuer + HTTP mode from the platform env.
    if not args.issuer and os.environ.get("RAILWAY_PUBLIC_DOMAIN"):
        args.issuer = f"https://{os.environ['RAILWAY_PUBLIC_DOMAIN']}"
        args.http = True

    if not os.path.exists(DB_PATH()):
        print(f"ERROR: no index at {DB_PATH()} — run the pipeline build first.", file=sys.stderr)
        sys.exit(1)

    # --- OAuth-protected public connector (claude.ai via Tailscale Funnel) ---
    if args.issuer:
        import mcp_auth
        from mcp.server.transport_security import TransportSecuritySettings

        pw = mcp_auth.ensure_passphrase()
        if pw:
            print(f"\n*** consent passphrase: {pw}  (save this — shown once) ***\n", file=sys.stderr)
        else:
            print("consent passphrase already set (see ~/.cvc-mcp/auth.db)", file=sys.stderr)

        auth, provider = mcp_auth.oauth_components(args.issuer)
        # Tailscale Funnel preserves the public Host header (e.g. mcp.example.com:8443),
        # which the browser-oriented DNS-rebinding guard would reject. The OAuth
        # bearer requirement is the real security boundary here, so disable the
        # host check rather than chase the funnel port in an allowlist.
        sec = TransportSecuritySettings(enable_dns_rebinding_protection=False)
        m = build_mcp(host=args.host, port=args.port, streamable_http_path="/mcp",
                      auth=auth, auth_server_provider=provider, transport_security=sec)
        mcp_auth.add_consent_route(m, provider)
        m.run(transport="streamable-http")
        return

    # --- Private tailnet HTTP (Claude Code / Desktop on the tailnet, no auth) ---
    if args.http:
        from mcp.server.transport_security import TransportSecuritySettings
        # Private tailnet only — disable the browser-oriented DNS-rebinding host check
        # so the tailnet IP / MagicDNS host is accepted.
        sec = TransportSecuritySettings(enable_dns_rebinding_protection=False)
        m = build_mcp(host=args.host, port=args.port, streamable_http_path="/mcp",
                      transport_security=sec)
        m.run(transport="streamable-http")
        return

    # --- stdio (local) ---
    build_mcp().run()


if __name__ == "__main__":
    main()
