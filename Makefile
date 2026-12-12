# Content library pipeline — build automation.
#
#   make sample    Write a tiny synthetic library to ./sample-library (for trying it out).
#   make index     Rebuild the search index (manifest→text→db→ocr→semantic).
#   make jumbo     Rebuild the merged Jumbo PDF.
#   make all       Everything: index + jumbo.
#   make search Q="how to launch a CVC fund"   Quick local semantic search.
#   make serve     Run the library MCP server (stdio).
#   make test      Run the test suite offline (mock LLM).
#
# Override paths if needed:  make index BASE=/path/to/library

PY      ?= python3
BASE    ?= ./sample-library
DBDIR    = $(BASE)/db

.PHONY: sample index jumbo all search serve test

sample:
	$(PY) scripts/make_sample_corpus.py --base "$(BASE)"

index:
	@echo "→ Rebuilding search index from $(BASE)/00_source ..."
	$(PY) scripts/manifest.py     --base "$(BASE)"
	$(PY) scripts/extract_text.py --base "$(BASE)"
	$(PY) scripts/build_db.py     --base "$(BASE)"
	-$(PY) scripts/ocr_augment.py  --base "$(BASE)"
	$(PY) scripts/semantic.py     --base "$(BASE)" --build
	@echo "→ Index rebuilt."

jumbo:
	$(PY) scripts/build_jumbo.py  --base "$(BASE)"

all: index jumbo

search:
	@$(PY) scripts/search.py "$(Q)" --base "$(BASE)" --semantic

serve:
	$(PY) mcp_server.py --base "$(BASE)"

test:
	CVC_LLM_BACKEND=mock $(PY) -m pytest -q

# ---------------------------------------------------------------------------
# CCE demo — chains the full pipeline (degrades gracefully if Ollama/$CVC_BASE absent)
# ---------------------------------------------------------------------------
# Override DEMO_TOPIC to draft on a different topic.
DEMO_TOPIC ?= CVC portfolio construction and strategic fit

.PHONY: cce-backfill
cce-backfill:
	@echo ""
	@echo "=== CCE Backfill (Cycle B) ==="
	@echo ""
	@echo "--- Step 1: backfill-rewards (bootstrap reward pairs from corpus) ---"
	-$(PY) -m cce.cli backfill-rewards || echo "(backfill-rewards skipped — library or model absent)"
	@echo ""
	@echo "--- Step 2: backfill-eval (bootstrap eval labels) ---"
	-$(PY) -m cce.cli backfill-eval || echo "(backfill-eval skipped — model absent)"
	@echo ""
	@echo "--- Step 3: backfill-status (row counts + readiness) ---"
	-$(PY) -m cce.cli backfill-status || echo "(backfill-status skipped)"
	@echo ""
	@echo "=== cce-backfill complete (failures above are non-fatal — run 'ollama serve' for live results) ==="

.PHONY: cce-optimize
cce-optimize:
	@echo ""
	@echo "=== CCE Optimize ==="
	@echo ""
	@echo "--- Step 1: voice-report (shows mined voice) ---"
	-$(PY) -m cce.cli voice-report || echo "(voice-report skipped — library or model absent)"
	@echo ""
	@echo "--- Step 2: optimize (runs VoiceSpecOptimizer against frozen gold) ---"
	-$(PY) -m cce.cli optimize || echo "(optimize skipped — library or model absent)"
	@echo ""
	@echo "--- Step 3: optimize-report (summarizes latest run) ---"
	-$(PY) -m cce.cli optimize-report || echo "(optimize-report skipped)"
	@echo ""
	@echo "=== cce-optimize complete (failures above are non-fatal — run 'ollama serve' for live results) ==="

# ---------------------------------------------------------------------------
# cce-train-reward — Cycle C1: train a reward model from drafter.db pairs.
# Run after backfill reaches >= 50 pairs.  Guarded/non-fatal.
# ---------------------------------------------------------------------------
.PHONY: cce-train-reward
cce-train-reward:
	@echo ""
	@echo "=== CCE Train Reward Model (Cycle C1) ==="
	@echo ""
	@echo "--- Step 1: train-reward-model ---"
	-$(PY) -m cce.cli train-reward-model || echo "(train-reward-model skipped — run 'make cce-backfill' first to populate drafter.db)"
	@echo ""
	@echo "--- Step 2: reward-model-status ---"
	-$(PY) -m cce.cli reward-model-status || echo "(reward-model-status skipped)"
	@echo ""
	@echo "=== cce-train-reward complete (failures above are non-fatal) ==="

.PHONY: cce-demo
cce-demo:
	@echo ""
	@echo "=== CCE Demo ==="
	@echo ""
	@echo "--- Step 1: mine-voice ---"
	-$(PY) -m cce.cli mine-voice || echo "(mine-voice skipped — library or Ollama absent)"
	@echo ""
	@echo "--- Step 2: draft ---"
	-$(PY) -m cce.cli draft "$(DEMO_TOPIC)" || echo "(draft skipped — library or Ollama absent)"
	@echo ""
	@echo "--- Step 3: gen-synth ---"
	-$(PY) -m cce.cli gen-synth --topic "$(DEMO_TOPIC)" --axis voice || echo "(gen-synth skipped)"
	@echo ""
	@echo "--- Step 4: build-gold ---"
	-$(PY) -m cce.cli build-gold || echo "(build-gold skipped)"
	@echo ""
	@echo "--- Step 5: eval ---"
	-$(PY) -m cce.cli eval "$(DEMO_TOPIC)" || echo "(eval skipped — library or Ollama absent)"
	@echo ""
	@echo "=== CCE Demo complete (failures above are non-fatal — run 'ollama serve' for live results) ==="

# ---------------------------------------------------------------------------
# cce-mcp — serve the cognition engine as MCP tools (Claude is the generator)
# ---------------------------------------------------------------------------
.PHONY: cce-mcp
cce-mcp:
	$(PY) cce_mcp.py
