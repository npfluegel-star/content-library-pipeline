# Content Cognition Engine (CCE)

A local, retrieval-grounded drafter that writes cited report sections in the firm's voice, instruments every draft→edit into a durable flywheel store, and grades itself with a synthetic-gold eval harness.

All generation runs on a local Ollama model; no API key or network connection is required for the default path.

---

## Module map

| Module | Purpose |
|---|---|
| `config.py` | `os.environ.get("CVC_*", default)` reads — model, Ollama host, DB paths, library base |
| `contracts.py` | Frozen dataclasses: `Brief`, `EvidenceItem`, `Draft`, `Final`, `Reward`, `GroundingReport`, `EvalScore`, `Exemplar`, `SyntheticPair` |
| `interfaces.py` | Typing Protocols: `Retriever`, `VoiceSpec`, `Generator`, `GroundingChecker`, `CaptureStore`, `RewardFn`, `Evaluator`, `SyntheticGenerator` |
| `engine.py` | `DrafterEngine`: gather → structure → compose → `Draft`; `record_final` |
| `grounding.py` | `MiniLMGroundingChecker`: per-claim cosine similarity + LLM-verify on borderline claims |
| `reward.py` | `TypedEditReward`: sentence-level edit classification → `Reward` vector |
| `capture.py` | `SqliteCaptureStore`: durable SQLite flywheel store at `CVC_DRAFTER_DB` |
| `eval.py` | `AxisEvaluator` (5-axis judge) + `build_gold` + `JudgeCalibration` (agreement/ECE/Brier) |
| `synthetic.py` | `SyntheticGenerator`: `invert_briefs` (A), `degrade` (B), `quality_gate` |
| `voicemine.py` | `mine_voice`: tfidf lexicon + LLM style guide + exemplar pool → `voice/` artifacts |
| `cli.py` | argparse entrypoints (see subcommands below) |
| `adapters/cvc_retriever.py` | `CVCRetriever`: wraps `semantic_search` / `fts_search` → `list[EvidenceItem]` |
| `adapters/voice_firm.py` | `FirmVoice`: loads mined guide + exemplar pool |
| `adapters/generator_ollama.py` | `OllamaGenerator`: stdlib HTTP to `localhost:11434` |
| `adapters/generator_mock.py` | `MockGenerator`: deterministic, for tests (no model needed) |
| `adapters/generator_anthropic.py` | `AnthropicGenerator`: stub, env-key gated |
| `voice/firm_voice.md` | Mined style guide (written by `mine-voice`) |
| `voice/exemplars.jsonl` | Selected passages for voice reference (ships with a synthetic sample) |

---

## Environment variables

| Variable | Default | Description |
|---|---|---|
| `CVC_BASE` | `~/content-library` | CVC library root (FTS5 + semantic index) |
| `CVC_DRAFTER_DB` | `~/.cvc-drafter/drafter.db` | Durable flywheel store (survives `make index`) |
| `CVC_LLM_BACKEND` | `ollama` | `ollama` \| `mock` \| `anthropic` |
| `CVC_LLM_MODEL` | `llama3.1:8b` | Local Ollama model name |
| `CVC_OLLAMA_HOST` | `http://localhost:11434` | Ollama REST endpoint |
| `ANTHROPIC_API_KEY` | (unset) | Only read by `AnthropicGenerator` stub |

---

## CLI subcommands

```
python -m cce.cli draft "<topic>"          # Draft a voiced, cited section
python -m cce.cli record-final <id> "<text>"  # Record a human edit + reward
python -m cce.cli pairs [--kind draft]     # Print all flywheel tuples
python -m cce.cli mine-voice               # Mine voice artifacts from corpus
python -m cce.cli gen-synth [--topic ...] [--axis voice|grounding|insight]
python -m cce.cli build-gold               # Build gold eval set
python -m cce.cli eval "<topic>"           # Draft + evaluate on 5 axes
python -m cce.cli eval-judge               # Calibrate judge vs gold set
python -m cce.cli voice-report             # Print mined voice summary (lexicon, exemplar count, guide preview)
python -m cce.cli eval-report              # Per-axis discrimination from frozen gold
python -m cce.cli optimize                 # Run VoiceSpecOptimizer: find best voice spec
python -m cce.cli optimize-report [--limit N]  # Summarize latest optimization runs
```

---

## Running tests

```bash
make test
# equivalent:
CVC_LLM_BACKEND=mock python -m pytest -q
```

Tests run entirely offline with `MockGenerator`. No Ollama or network required.

---

## Demo (requires Ollama)

```bash
# Start Ollama and pull a model if needed:
ollama serve
ollama pull llama3.1:8b

# Run the full pipeline demo:
make cce-demo
```

`make cce-demo` chains mine-voice → draft → gen-synth → build-gold → eval on the real library. Each step degrades gracefully if Ollama or `$CVC_BASE` is absent — a note is printed and the next step continues.

---

## Local Ollama note

The engine defaults to `llama3.1:8b` via `http://localhost:11434`. Override with:

```bash
CVC_LLM_MODEL=qwen2.5:7b make cce-demo
```

To use Claude instead, set `CVC_LLM_BACKEND=anthropic` and `ANTHROPIC_API_KEY`. The `AnthropicGenerator` stub is ready to be completed (one `.generate()` method).

---

## Cycle B — data backfill

The flywheel's flywheel: `drafter.db` starts empty. Cycle B bootstraps it with labeled data *before* real usage accrues, so Phase 4 (trained reward model) can proceed without waiting weeks for organic edits.

### What backfill does

**B2 — Reward backfill (`backfill-rewards`):**
Treats existing published firm corpus pieces as "finals", generates the matching draft for each, and records the diff as a typed-edit reward signal. Each pass through the corpus yields a `(brief, draft, final, reward)` tuple stored in `drafter.db`. Hundreds of pairs can be bootstrapped from even a modest corpus without any human editing.

**B3 — Eval-as-label (`backfill-eval`):**
Drafts sections for a list of CVC topics, runs the 5-axis `AxisEvaluator` on each, and persists an `eval_runs` row with `kind="backfill_eval"`. This builds a large batch of auto-scored drafts — eval-labeled data that supplements reward signal even before human edits exist.

### CLI subcommands added in Cycle B

```
python -m cce.cli backfill-rewards [--n N]   # Bootstrap N reward pairs from corpus (default 20)
python -m cce.cli backfill-eval    [--n N]   # Bootstrap N eval-labeled drafts (default 20)
python -m cce.cli backfill-status            # Print table row counts + reward-model readiness
```

### Running backfill live

```bash
# Start Ollama and ensure the model is available:
ollama serve
ollama pull llama3.1:8b   # or whichever model CVC_LLM_MODEL points to

# Run the full backfill chain:
make cce-backfill
```

`make cce-backfill` chains `backfill-rewards` → `backfill-eval` → `backfill-status`, each guarded so a missing Ollama or absent corpus degrades gracefully (a note is printed and the next step continues).

After running, `backfill-status` reports the row counts and indicates whether enough reward pairs have accrued to begin Cycle C1 training (threshold: 50 pairs).

### How the accrued pairs feed Cycle C1

Once `backfill-status` reports readiness, the stored `(brief, draft, final, reward)` pairs in `drafter.db` can be exported and used to train a small reward-model head:

```bash
python -m cce.cli train-reward-model    # train MiniLM-embedding → regressor on drafter.db pairs
python -m cce.cli reward-model-status
```

The trained reward model (Cycle C1) then replaces the heuristic `AxisEvaluator` as the optimizer's scoring gate, closing the loop from accrued human/corpus signal → trained taste → better drafts.

---

## Cycle C1 — trained reward model

Once `backfill-status` reports that `drafter.db` has accumulated **>= 50 reward pairs**, the blind heuristic voice axis can be replaced with a trained firm-likeness predictor.

### What it does

A small Ridge regressor is fitted on the accrued `(draft_text, reward_value)` pairs (TF-IDF features in offline/CI; MiniLM sentence embeddings when available).  The trained model maps any draft text to a scalar firm-likeness score in the same reward space as the human edits and backfill signal.

### Running the trained reward model

```bash
# 1. Ensure enough pairs have been backfilled (>= 50 recommended):
python -m cce.cli backfill-status

# 2. Train and save the reward model:
make cce-train-reward
# or directly:
python -m cce.cli train-reward-model

# 3. Check that the model is saved and review held-out metrics:
python -m cce.cli reward-model-status

# 4. Score a draft text:
python -m cce.cli reward-model-predict --text "Strategic CVC programs align ..."
```

The model is saved to `CVC_REWARD_MODEL_PATH` (default `~/.cvc-drafter/reward_model.joblib`).

### How it replaces the blind heuristic voice axis

Phase 3's `VoiceSpecOptimizer` previously relied entirely on the `AxisEvaluator` heuristic, which scores voice as a prompt-engineered rubric.  With C1, the optimizer accepts a `trained_likeness_alpha` parameter; when set, each candidate's synthetic-eval aggregate is blended with the mean `RewardModel.predict()` score across drafted briefs:

```
blended_aggregate = (1 − alpha) × synthetic_score + alpha × mean_trained_likeness
```

The grounding axis is kept pure (not blended) so the regression-safety guard remains reliable.  When no trained model file exists, `trained_likeness_alpha` is ignored and the optimizer behaves exactly as before (graceful no-op).

### Honest caveat — bootstrap model (~50 pairs)

A model trained on ~50 backfill pairs is a **bootstrap** — it captures the broad signal in the corpus-derived reward data but is not yet calibrated on real human edits.

- **What it's good for:** directional ranking between clearly different draft styles; early-phase optimizer blending with a low alpha (e.g. 0.1–0.2).
- **What improves it:** every `draft → record-final` cycle (B1 real usage) adds gold-grade human signal.  Over weeks of use, the model improves naturally without any intervention — just re-run `make cce-train-reward` periodically.
- **What it's NOT yet:** a reliable standalone quality judge.  Trust it in combination with the eval harness, not as a replacement.

---

## Phase-3 self-improvement loop

Phase 3 closes the improvement cycle started in Phases 0–2. The loop has three components that feed each other:

```
mine-voice  →  eval / build-gold  →  optimize
    ↑                                    |
    └──────── accepted voice spec ←──────┘
                   (human-gated)
```

**Components**

| Step | What it does | CLI / Makefile |
|---|---|---|
| Voice mining | Extracts lexicon, exemplar pool, and style guide from the CVC corpus | `mine-voice`, `voice-report` |
| Eval harness | 5-axis AxisEvaluator scored against frozen gold; JudgeCalibration reports agreement/ECE/Brier | `build-gold`, `eval`, `eval-judge`, `eval-report` |
| Optimizer | Generates candidate voice specs (both-axes: exemplar count × guide framing), scores each with synthetic eval, optionally blends with real edit-rewards, selects the regression-safe winner | `optimize`, `optimize-report`, `make cce-optimize` |

**Reward-signal flywheel**

Every `draft → record-final` cycle stores a `(brief, draft, final, reward)` tuple in `drafter.db`. When the optimizer is run with `reward_blend_alpha > 0`, it blends each candidate's synthetic-eval score with the mean of these real rewards:

```
blended_aggregate = (1 − alpha) × synthetic_score + alpha × mean_real_reward
```

The grounding axis is kept pure (not blended) so the regression-safety guard remains reliable. When no reward pairs exist the optimizer falls back to pure synthetic scoring — no configuration needed.

---

## Live-validation runbook

The autonomous test harness (mock backend, `make test`) gates code correctness. Actual voice quality and optimization efficacy require human judgment. Run these touchpoints after the initial build:

### LV1 — Voice audit

**When:** after the first successful `make test` run and whenever the corpus changes significantly.

```bash
ollama serve  # ensure a capable model is running
make cce-optimize  # runs voice-report as Step 1
# or directly:
CVC_LLM_MODEL=qwen2.5:14b python -m cce.cli mine-voice
python -m cce.cli voice-report
```

**Judge:** Does the mined lexicon contain the firm's distinctive terms (not generic finance words)? Do the exemplars read like the firm's voice, not a generic CVC report? Is the guide specific enough to produce differentiated drafts?

**Iterate:** if the voice is too generic, add more prose-dense passages to the corpus and re-run `mine-voice`.

### LV2 — Eval validation

**When:** after LV1 confirms a reasonable voice spec, and before running the optimizer for the first time.

```bash
python -m cce.cli build-gold          # build synthetic gold set
python -m cce.cli eval-judge          # score + calibration metrics
python -m cce.cli eval-report         # per-axis discrimination
python -m cce.cli eval "<topic>"      # spot-check on a real topic
```

**Judge:** Does the agreement metric (fraction of items the judge gets right) exceed 0.6? Does `eval-report` show positive discrimination (pos − neg > 0) on at least the voice and grounding axes? Does the `eval` output on a real topic surface meaningful axis scores, not all 0.5?

**Iterate:** if axes are not discriminating, review the gold set composition (`build-gold`) and consider expanding the synthetic-negative strategies in `SyntheticGenerator`.

### LV3 — Optimization run

**When:** after LV2 confirms the eval is a trustworthy optimization target.

```bash
make cce-optimize   # runs voice-report + optimize + optimize-report
# or:
python -m cce.cli optimize
python -m cce.cli optimize-report
```

**Compare:** draft a fixed topic before and after:
```bash
python -m cce.cli draft "CVC portfolio construction trends" > before.md
# accept winning voice spec → update FirmVoice or commit it
python -m cce.cli draft "CVC portfolio construction trends" > after.md
diff before.md after.md
```

**Judge:** Is the after draft more specific, evidence-grounded, and distinctively voiced than before? Does it still cite sources correctly?

**Accept:** if yes, commit the winning voice spec (the system prompt in `cce/voice/firm_voice.md` and/or exemplar pool). If no improvement is found (`improved: False` in `optimize-report`), the baseline is retained — no action required.

**Reward flywheel (post-LV3):** after running `optimize`, use `record-final` to log each human edit. Over time these real reward signals feed back into the optimizer via `reward_blend_alpha`.

---

## Use in Claude (MCP) — the engine on top of Claude, no API key

`cce_mcp.py` exposes the engine as **MCP tools** so **Claude is the generator** and cce supplies the
grounding + voice + scoring. No LLM calls inside the tools, **no API key**, nothing touches a subscription
programmatically — Claude calls the tools interactively. This is the path for a team already on Claude.

**Tools:** `cce_search(query)` (RAG evidence) · `cce_draft_kit(topic)` (evidence + voice guide + exemplars +
instructions → Claude writes the section) · `cce_position_kit(question)` (same, analyst argue-structure) ·
`cce_score_voice(text)` (trained-likeness voice score, so Claude self-checks + revises) · `cce_voice_guide()`.

**Claude Code (terminal):**
```
claude mcp add cce -- python /path/to/content-library-pipeline/cce_mcp.py
```
Then ask Claude: *"Use the cce tools to draft a section on strategic value, and score the voice."*

**Claude Desktop:** add to `claude_desktop_config.json`:
```json
{ "mcpServers": { "cce": {
  "command": "python",
  "args": ["/path/to/content-library-pipeline/cce_mcp.py"]
}}}
```

**Remote (claude.ai custom connector):** run `python cce_mcp.py --issuer https://<your-public-host>`
behind any HTTPS reverse proxy / PaaS. The OAuth 2.1 layer in `mcp_auth.py` gates the `/authorize`
step with a shared passphrase (`CVC_PASSPHRASE`). Without `--issuer`, `--http` serves an
unauthenticated streamable-HTTP endpoint — only expose that on a private network.

**The loop, inside Claude:** Claude calls `cce_draft_kit` → writes a grounded, voiced section → calls
`cce_score_voice` on its own draft → revises if the score is low. Your engine grounds + voices + judges;
Claude generates. No on-prem model, nothing new for the team to learn.
