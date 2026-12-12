# content-library-pipeline

Turn a firm's published content (report PDFs, slide decks, event write-ups) into something
an AI assistant can actually use: a merged reference PDF, a page-level keyword index, a
semantic index, an MCP server so Claude can search and cite it, and a "cognition engine"
that drafts new writing in the firm's house voice, grounded in that corpus.

Built during a venture-capital internship for a firm's content library. **This public
version ships with no real content** — only a small synthetic sample corpus and a made-up
voice guide, so everything runs out of the box.

## Why it's interesting

- **Retrieval that cites.** Every hit is returned as `section | title (year) | p.N`, so
  answers can be grounded in and attributed to specific pages.
- **Claude as the generator, no API key.** `cce_mcp.py` exposes the engine as MCP tools:
  Claude asks for a *draft kit* (cited evidence + voice guide + exemplars), writes the
  section itself, then calls a trained voice-likeness scorer on its own draft and revises.
  No LLM calls happen inside the tools.
- **A real eval harness, not vibes.** Five-axis judge (grounding, relevance, voice,
  insight, coherence), synthetic gold built by *degrading* real passages on one axis at a
  time, judge calibration (agreement / ECE / Brier), and a frozen-gold discrimination report.
- **A flywheel.** Every draft → human-edit pair is captured in SQLite; typed-edit rewards
  and a likeness classifier (real finals vs model drafts) are trained from the accrued pairs
  and fed back into a voice-spec optimizer.
- **Per-claim grounding.** Claims are checked against evidence with MiniLM cosine
  similarity, with LLM verification only for borderline claims.

## Architecture

```
00_source/<NN section>/<doc>.pdf|pptx
        │  scripts/manifest.py       (walk, convert PPTX via LibreOffice, manifest.csv)
        ├─ scripts/build_jumbo.py    → jumbo/Content_Library_JUMBO.pdf (nested bookmarks)
        ├─ scripts/extract_text.py   → text/*.md + corpus_combined.md + ocr_needed.log
        │    scripts/ocr_augment.py  (optional tesseract pass for image-only pages)
        ├─ scripts/build_db.py       → db/library.db   (SQLite FTS5, one row per page)
        └─ scripts/semantic.py       → db/semantic_index.npz (MiniLM; TF-IDF fallback)

scripts/search.py   keyword (bm25) / semantic / hybrid search CLI
mcp_server.py       MCP tools: search_library, get_page, list_sections, library_stats
mcp_auth.py         OAuth 2.1 provider (dynamic client registration + passphrase consent)
cce/                Content Cognition Engine — drafter, grounding, eval, reward, optimizer
cce_mcp.py          the engine as MCP tools (Claude generates; tools ground, voice, score)
```

See [`cce/README.md`](cce/README.md) for the engine's module map and CLI.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt

make sample   PY=python                 # writes ./sample-library (4 synthetic PDFs)
make index    PY=python                 # manifest → text → FTS5 → OCR (skips if no tesseract) → semantic
make jumbo    PY=python                 # merged PDF with bookmarks

python scripts/search.py "strategic value"            --base ./sample-library
python scripts/search.py "how to launch a CVC fund"   --base ./sample-library --semantic
```

Point it at your own library with `BASE=/path/to/library` (layout: `00_source/01 Section/…pdf`).

### Search through Claude (MCP)

```bash
claude mcp add content-library -- python /path/to/repo/mcp_server.py --base /path/to/library
claude mcp add cce            -- python /path/to/repo/cce_mcp.py      # set CVC_BASE + FIRM_NAME
```

For a remote connector (e.g. claude.ai custom connectors), run behind HTTPS with
`--issuer https://your-host`; the `/authorize` step is gated by `CVC_PASSPHRASE`. `--http`
without `--issuer` is **unauthenticated** — private networks only. `Dockerfile` /
`Dockerfile.cce` build serving images that expect a prebuilt index in `index/`.

### Voice

`cce/voice/firm_voice.md` and `cce/voice/exemplars.jsonl` are **synthetic placeholders**.
Mine your own with `FIRM_NAME="Your Firm" python -m cce.cli mine-voice` (needs a local
Ollama model, or `CVC_LLM_BACKEND=mock` for a dry run).

## Tests

```bash
make test PY=python        # == CVC_LLM_BACKEND=mock python -m pytest -q
```

**Privacy:** recording drafts and your edits as training data is **opt-in**. Nothing is stored unless you set `CCE_LOG_DRAFTS=1`; with it off, `cce_capture_edit` is a no-op and scored drafts aren't kept.


Runs fully offline with a deterministic mock generator (the MiniLM model is downloaded once
by `sentence-transformers` on first use). Four "real library" smoke tests skip unless
`CVC_BASE` points at a built library; the three retriever ones pass against the sample.

## Status and limits

- Built and used on one real ~1,200-page corpus; this repo has only been exercised publicly
  on the tiny synthetic sample.
- The Anthropic generator adapter is a deliberate stub; the default local path uses Ollama,
  and the recommended path is Claude-in-the-loop via MCP.
- The real-corpus voice-mining smoke test expects ≥12 quality exemplars and will fail on
  the 4-document sample — it is a threshold for real corpora.
- PPTX conversion needs LibreOffice (`soffice` on PATH or `SOFFICE=`); OCR needs `tesseract`.
- Requires `mcp<2` (FastMCP API).

## License

MIT — see [LICENSE](LICENSE).
