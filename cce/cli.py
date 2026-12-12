"""CCE command-line interface.

Entry point: python -m cce.cli <subcommand> [args]

Subcommands
-----------
draft <topic>       Run the full gather→structure→compose pipeline and print
                    the cited markdown plus a grounding summary.
record-final        Record a human-edited final text and compute its reward.
pairs               Print all (brief, draft, final, reward) tuples.
mine-voice          Mine the CVC corpus for voice signals.
gen-synth           Generate synthetic (positive, negative) training pairs.
build-gold          Build a gold evaluation set.
eval <topic>        Evaluate a draft on all 5 axes.
eval-judge          Score the gold set with the AxisEvaluator and report
                    agreement / ECE / Brier.

Structure: argparse with subparsers so additional subcommands can be
appended later without touching existing ones.
"""

import argparse
import sys
import uuid


# ---------------------------------------------------------------------------
# draft subcommand
# ---------------------------------------------------------------------------

def _cmd_draft(args: argparse.Namespace) -> None:
    """Build retriever + voice + generator, run DrafterEngine.draft, print output."""
    from cce.adapters.cvc_retriever import CVCRetriever
    from cce.adapters.voice_firm import FirmVoice
    from cce.contracts import Brief
    from cce.engine import DrafterEngine
    from cce.grounding import MiniLMGroundingChecker
    from cce.llm import make_generator

    retriever = CVCRetriever()
    voice = FirmVoice()
    generator = make_generator()
    checker = MiniLMGroundingChecker(generator=generator)

    engine = DrafterEngine(retriever, voice, generator, grounding=checker)
    brief = Brief(
        id=str(uuid.uuid4()),
        kind="draft",
        topic=args.topic,
        params={},
    )

    draft = engine.draft(brief)

    # --- Cited markdown ---------------------------------------------------
    print(draft.content)
    print()

    if draft.evidence:
        print("## Evidence")
        for i, ev in enumerate(draft.evidence):
            print(f"[{i}] {ev.citation}")
        print()

    # --- Grounding summary ------------------------------------------------
    report = checker.check(draft, draft.evidence)
    print(f"## Grounding  overall={report.overall:.2f}")
    for v in report.verdicts:
        tag = v.get("verdict", "?")
        score = v.get("score", 0.0)
        claim = v.get("claim", "")[:80]
        print(f"  [{tag}] (sim={score:.2f}) {claim}")

    # --- Draft ID (needed for record-final) --------------------------------
    print(f"\ndraft_id: {draft.id}")

    # --- B1 ergonomic loop: optionally write an editable file --------------
    out = getattr(args, "out", None)
    if out:
        from pathlib import Path as _Path
        body = (
            f"<!-- cce-draft-id: {draft.id} -->\n"
            f"<!-- Edit the prose below, then run: cce record-edit --file {out} -->\n\n"
            f"{draft.content}\n"
        )
        _Path(out).expanduser().write_text(body, encoding="utf-8")
        print(f"wrote editable draft → {out}")


# ---------------------------------------------------------------------------
# position subcommand (D1 — the analyst rung: take + defend a position)
# ---------------------------------------------------------------------------

def _cmd_position(args: argparse.Namespace) -> None:
    """D1: take and DEFEND a position on a question (claim -> case -> counter -> conclusion)."""
    from cce.adapters.cvc_retriever import CVCRetriever
    from cce.adapters.voice_firm import FirmVoice
    from cce.analyst import AnalystEngine
    from cce.grounding import MiniLMGroundingChecker
    from cce.llm import make_generator

    retriever = CVCRetriever()
    voice = FirmVoice()
    generator = make_generator()
    checker = MiniLMGroundingChecker(generator=generator)
    engine = AnalystEngine(retriever, voice, generator, grounding=checker)

    draft = engine.take_position(args.question)

    print(draft.content)
    print()
    if draft.evidence:
        print("## Evidence")
        for i, ev in enumerate(draft.evidence):
            print(f"[{i}] {ev.citation}")
        print()

    report = checker.check(draft, draft.evidence)
    print(f"## Grounding  overall={report.overall:.2f}")
    for v in report.verdicts:
        tag = v.get("verdict", "?")
        score = v.get("score", 0.0)
        claim = v.get("claim", "")[:80]
        print(f"  [{tag}] (sim={score:.2f}) {claim}")

    print(f"\ndraft_id: {draft.id}")

    out = getattr(args, "out", None)
    if out:
        from pathlib import Path as _Path
        body = (
            f"<!-- cce-draft-id: {draft.id} -->\n"
            f"<!-- Edit the position below, then run: cce record-edit --file {out} -->\n\n"
            f"{draft.content}\n"
        )
        _Path(out).expanduser().write_text(body, encoding="utf-8")
        print(f"wrote editable position → {out}")


# ---------------------------------------------------------------------------
# restyle subcommand (C2 — likeness-gated voice styler)
# ---------------------------------------------------------------------------

def _cmd_restyle(args: argparse.Namespace) -> None:
    """C2: rewrite a draft into the firm's voice; keep it only if likeness improves."""
    from pathlib import Path as _Path
    from cce.adapters.voice_firm import FirmVoice
    from cce.llm import make_generator
    from cce.styler import VoiceStyler, load_likeness_model

    if getattr(args, "file", None):
        raw = _Path(args.file).expanduser().read_text(encoding="utf-8")
        text = "\n".join(
            ln for ln in raw.splitlines() if not ln.strip().startswith("<!-- cce-")
        ).strip()
    elif getattr(args, "text", None):
        text = args.text
    else:
        print("Error: provide --file or --text.", file=sys.stderr)
        sys.exit(1)

    styler = VoiceStyler(
        make_generator(), voice=FirmVoice(), likeness_model=load_likeness_model()
    )
    res = styler.restyle_gated(text)
    if res["gated"]:
        print("## Restyle (likeness-gated)")
        print(f"  before={res['before']:.3f}  after={res['after']:.3f}  improved={res['improved']}")
        if not res["improved"]:
            print("  (rewrite did not beat the original on likeness — kept original)")
    else:
        print("## Restyle (ungated — no likeness model trained yet)")
    print()
    print(res["text"])


# ---------------------------------------------------------------------------
# export-styler-data subcommand (C2 fine-tune scaffold)
# ---------------------------------------------------------------------------

def _cmd_export_styler_data(args: argparse.Namespace) -> None:
    """C2 scaffold: write generic->house-voice styler fine-tune pairs as instruction JSONL."""
    from cce.llm import make_generator
    from cce.styler import export_finetune_data

    n = export_finetune_data(make_generator(), args.out, n=getattr(args, "n", 20))
    print(f"Wrote {n} styler training pair(s) → {args.out}")
    print("  (instruction JSONL: generic 'input' -> house-voice 'output', same content)")
    print("  Deferred next: install mlx_lm (or peft), LoRA fine-tune on this file, load the adapter.")


# ---------------------------------------------------------------------------
# record-final subcommand
# ---------------------------------------------------------------------------

def _cmd_record_final(args: argparse.Namespace) -> None:
    """Load draft from capture store, score the final text, persist reward."""
    from cce.capture import SqliteCaptureStore
    from cce.contracts import Final
    from cce.llm import make_generator
    from cce.reward import TypedEditReward

    store = SqliteCaptureStore()

    draft = store.get_draft(args.draft_id)
    if draft is None:
        print(f"Error: draft {args.draft_id!r} not found in capture store.",
              file=sys.stderr)
        sys.exit(1)

    brief = store.get_brief(draft.brief_id)
    if brief is None:
        print(f"Error: brief {draft.brief_id!r} not found in capture store.",
              file=sys.stderr)
        sys.exit(1)

    generator = make_generator()
    reward_fn = TypedEditReward(generator)

    final = Final(
        id=str(uuid.uuid4()),
        brief_id=brief.id,
        draft_id=draft.id,
        content=args.final_text,
        edited_by="user",
    )
    reward = reward_fn.score(draft, final)
    store.save_final(final, reward)

    print(f"## Reward")
    print(f"value={reward.value:.3f}")
    print(f"components={reward.components}")
    print(f"attribution={reward.attribution}")
    print(f"final_id: {final.id}")


# ---------------------------------------------------------------------------
# record-edit subcommand (B1 ergonomic loop — file-based real-edit capture)
# ---------------------------------------------------------------------------

def _cmd_record_edit(args: argparse.Namespace) -> None:
    """B1: read an edited draft file, score it vs the original draft, persist the reward.

    Pairs with `cce draft --out <file>`: you edit the file in your editor, then
    `cce record-edit --file <file>` turns your real edit into a (draft→final→reward)
    pair in drafter.db — the gold-grade signal that sharpens the likeness model.
    """
    import re as _re
    from pathlib import Path as _Path
    from cce.capture import SqliteCaptureStore
    from cce.contracts import Final
    from cce.llm import make_generator
    from cce.reward import TypedEditReward

    text = _Path(args.file).expanduser().read_text(encoding="utf-8")
    draft_id = getattr(args, "draft_id", None)
    if not draft_id:
        m = _re.search(r"cce-draft-id:\s*(\S+)", text)
        if not m:
            print("Error: no draft id in file. Pass --draft-id or keep the "
                  "'<!-- cce-draft-id: ... -->' header.", file=sys.stderr)
            sys.exit(1)
        draft_id = m.group(1)

    # Strip the cce-* comment header lines → the edited prose.
    final_text = "\n".join(
        ln for ln in text.splitlines() if not ln.strip().startswith("<!-- cce-")
    ).strip()

    store = SqliteCaptureStore()
    draft = store.get_draft(draft_id)
    if draft is None:
        print(f"Error: draft {draft_id!r} not found in capture store.", file=sys.stderr)
        sys.exit(1)
    brief = store.get_brief(draft.brief_id)
    if brief is None:
        print(f"Error: brief {draft.brief_id!r} not found in capture store.", file=sys.stderr)
        sys.exit(1)

    reward_fn = TypedEditReward(make_generator())
    final = Final(
        id=str(uuid.uuid4()),
        brief_id=brief.id,
        draft_id=draft.id,
        content=final_text,
        edited_by="user",
    )
    reward = reward_fn.score(draft, final)
    store.save_final(final, reward)

    print(f"## Recorded edit  (draft {draft_id})")
    print(f"value={reward.value:.3f}")
    print(f"components={reward.components}")
    print(f"final_id: {final.id}")


# ---------------------------------------------------------------------------
# pairs subcommand
# ---------------------------------------------------------------------------

def _cmd_pairs(args: argparse.Namespace) -> None:
    """Print all (brief, draft, final, reward) tuples from the capture store."""
    from cce.capture import SqliteCaptureStore

    store = SqliteCaptureStore()
    kind = getattr(args, "kind", None)

    count = 0
    for brief, draft, final, reward in store.pairs(kind=kind):
        count += 1
        print(f"--- pair {count} ---")
        print(f"brief_id: {brief.id}  kind: {brief.kind}  topic: {brief.topic}")
        print(f"draft_id: {draft.id}  model: {draft.model}")
        print(f"  content: {draft.content[:100]!r}")
        if final is not None:
            print(f"final_id: {final.id}  edited_by: {final.edited_by}")
            print(f"  content: {final.content[:100]!r}")
        else:
            print("final: (none)")
        if reward is not None:
            print(
                f"reward: value={reward.value:.3f}"
                f"  components={reward.components}"
            )
        else:
            print("reward: (none)")
        print()

    if count == 0:
        print("(no pairs found)")


# ---------------------------------------------------------------------------
# mine-voice subcommand
# ---------------------------------------------------------------------------

def _cmd_mine_voice(args: argparse.Namespace) -> None:
    """Mine the CVC corpus for voice signals and write voice artifacts."""
    from cce.voicemine import mine_voice
    from cce.llm import make_generator
    import cce.config as _cfg

    generator = make_generator()
    voice_dir = getattr(args, "voice_dir", None)
    passages = None  # mine_voice will load from the library

    print("→ Mining voice from CVC corpus …")
    mine_voice(
        base=_cfg.BASE,
        generator=generator,
        passages=passages,
        voice_dir=voice_dir,
    )
    print("✓ Voice artifacts written.")


# ---------------------------------------------------------------------------
# gen-synth subcommand
# ---------------------------------------------------------------------------

def _cmd_gen_synth(args: argparse.Namespace) -> None:
    """Generate synthetic (positive, negative) training pairs."""
    from cce.adapters.cvc_retriever import CVCRetriever
    from cce.llm import make_generator
    from cce.synthetic import SyntheticGenerator
    import cce.config as _cfg

    generator = make_generator()
    retriever = CVCRetriever()
    syn = SyntheticGenerator(generator)

    topic = getattr(args, "topic", "corporate venture capital strategy")
    limit = getattr(args, "limit", 5)
    axis = getattr(args, "axis", "voice")

    print(f"→ Retrieving passages for topic: {topic!r} …")
    items = retriever.retrieve(topic, limit=limit)
    if not items:
        print("  (no items retrieved — library may be absent)", file=sys.stderr)
        return

    print(f"→ Generating synthetic pairs (axis={axis!r}) …")
    count = 0
    for item in items:
        pair = syn.degrade(item.text, axis)
        pair = syn.quality_gate(pair)
        count += 1
        verified_tag = "✓" if pair.verified else "✗"
        print(f"  [{verified_tag}] axis={pair.axis}  id={pair.id[:8]}")

    print(f"✓ Generated {count} synthetic pair(s).")


# ---------------------------------------------------------------------------
# build-gold subcommand
# ---------------------------------------------------------------------------

def _cmd_build_gold(args: argparse.Namespace) -> None:
    """Build a gold evaluation set from corpus positives + synthetic negatives."""
    from cce.eval import build_gold
    from cce.llm import make_generator
    import cce.config as _cfg

    generator = make_generator()
    base = getattr(args, "base", None) or _cfg.BASE

    print("→ Building gold evaluation set …")
    gold = build_gold(base=base, generator=generator)
    pos = sum(1 for g in gold if g["label"] == "positive")
    neg = sum(1 for g in gold if g["label"] == "negative")
    print(f"✓ Gold set: {len(gold)} items ({pos} positive, {neg} negative)")

    for item in gold:
        axis_tag = f" axis={item['axis']!r}" if item["axis"] else ""
        print(f"  [{item['label']}]{axis_tag}  {item['positive'][:60]!r}")


# ---------------------------------------------------------------------------
# eval subcommand
# ---------------------------------------------------------------------------

def _cmd_eval(args: argparse.Namespace) -> None:
    """Draft and evaluate a topic on all 5 axes."""
    from cce.adapters.cvc_retriever import CVCRetriever
    from cce.adapters.voice_firm import FirmVoice
    from cce.contracts import Brief
    from cce.engine import DrafterEngine
    from cce.eval import AxisEvaluator
    from cce.grounding import MiniLMGroundingChecker
    from cce.llm import make_generator

    retriever = CVCRetriever()
    voice = FirmVoice()
    generator = make_generator()
    checker = MiniLMGroundingChecker(generator=generator)

    engine = DrafterEngine(retriever, voice, generator, grounding=checker)
    brief = Brief(
        id=str(uuid.uuid4()),
        kind="draft",
        topic=args.topic,
        params={},
    )

    print("→ Drafting …")
    draft = engine.draft(brief)
    print(draft.content[:400])
    print()

    print("→ Evaluating …")
    evaluator = AxisEvaluator(generator)
    score = evaluator.evaluate(draft, draft.evidence, voice)
    print("## Eval axes")
    for ax, val in score.axes.items():
        print(f"  {ax:12s}: {val:.3f}  {score.rationale[ax]}")


# ---------------------------------------------------------------------------
# eval-judge subcommand
# ---------------------------------------------------------------------------

def _cmd_eval_judge(args: argparse.Namespace) -> None:
    """Score the gold set with AxisEvaluator and report calibration metrics."""
    from cce.adapters.voice_firm import FirmVoice
    from cce.capture import SqliteCaptureStore
    from cce.eval import AxisEvaluator, JudgeCalibration, build_gold
    from cce.llm import make_generator
    import cce.config as _cfg

    generator = make_generator()
    voice = FirmVoice()
    store = SqliteCaptureStore()
    base = getattr(args, "base", None) or _cfg.BASE

    print("→ Building gold set …")
    gold = build_gold(base=base, generator=generator)
    print(f"  {len(gold)} items in gold set.")

    evaluator = AxisEvaluator(generator)
    cal = JudgeCalibration(evaluator, voice, store=store)

    print("→ Calibrating judge …")
    metrics = cal.score(gold)

    print("## Calibration metrics")
    print(f"  agreement : {metrics['agreement']:.3f}")
    print(f"  ECE       : {metrics['ece']:.3f}")
    print(f"  Brier     : {metrics['brier']:.3f}")
    print(f"  n         : {metrics['n']}")
    print("✓ eval_runs row persisted.")


# ---------------------------------------------------------------------------
# voice-report subcommand  (deferred from J1, wired here in J3)
# ---------------------------------------------------------------------------

def _cmd_voice_report(args: argparse.Namespace) -> None:
    """Run voicemine.voice_report against the CVC corpus and print a summary."""
    from cce.voicemine import voice_report, _load_passages
    from cce.llm import make_generator
    import cce.config as _cfg

    generator = make_generator()
    base = getattr(args, "base", None) or _cfg.BASE

    print("→ Loading passages …")
    passages = _load_passages(base)
    if not passages:
        print("  (no passages loaded — library may be absent; using empty corpus)",
              file=sys.stderr)

    print("→ Mining voice …")
    report = voice_report(passages, generator)

    print("## Voice Report")
    print(f"  exemplar_count : {report['exemplar_count']}")
    print(f"  lexicon ({len(report['lexicon'])} terms): {', '.join(report['lexicon'][:20])}")
    print()
    print("## Guide Preview")
    print(report["guide_preview"])


# ---------------------------------------------------------------------------
# eval-report subcommand  (deferred from J2, wired here in J3)
# ---------------------------------------------------------------------------

def _cmd_eval_report(args: argparse.Namespace) -> None:
    """Compute per-axis discrimination from frozen gold and print the report."""
    from cce.adapters.voice_firm import FirmVoice
    from cce.capture import SqliteCaptureStore
    from cce.eval import AxisEvaluator, load_frozen_gold, eval_report
    from cce.llm import make_generator

    generator = make_generator()
    voice = FirmVoice()
    store = SqliteCaptureStore()
    version = getattr(args, "version", None)

    print("→ Loading frozen gold …")
    frozen_gold = load_frozen_gold(store, version=version)
    if not frozen_gold:
        print("  (no frozen gold found — run 'build-gold' first)", file=sys.stderr)
        return

    print(f"  {len(frozen_gold)} items loaded.")

    evaluator = AxisEvaluator(generator)

    print("→ Computing per-axis discrimination …")
    report = eval_report(frozen_gold, evaluator, voice)

    if not report:
        print("  (no negatives in gold set — discrimination is undefined)")
        return

    print("## Eval Report — axis discrimination (pos − neg)")
    for axis, disc in sorted(report.items()):
        direction = "✓" if disc > 0 else "✗"
        print(f"  {direction} {axis:12s}: {disc:+.3f}")


# ---------------------------------------------------------------------------
# optimize-report subcommand
# ---------------------------------------------------------------------------

def _cmd_optimize_report(args: argparse.Namespace) -> None:
    """Print a summary of the latest optimization runs from drafter.db."""
    from cce.capture import SqliteCaptureStore
    from cce.optimize import load_optimize_runs

    store = SqliteCaptureStore()
    limit = getattr(args, "limit", 5)

    runs = load_optimize_runs(store, limit=limit)

    if not runs:
        print("(no optimization runs found — run 'make cce-optimize' first)")
        return

    print(f"## Optimization Report  (last {len(runs)} run(s))")
    for run in runs:
        m = run["metrics"]
        baseline = m.get("baseline_aggregate", 0.0)
        winner = m.get("winning_aggregate", 0.0)
        improved = winner > baseline
        real_rewards_used = m.get("real_rewards_used", False)

        print()
        print(f"  run_id            : {run['id']}")
        print(f"  created_at        : {run['created_at']}")
        print(f"  n_candidates      : {m.get('n_candidates', 0)}")
        print(f"  baseline_score    : {baseline:.3f}")
        print(f"  winner_score      : {winner:.3f}")
        print(f"  improved          : {improved}")
        print(f"  real_rewards_used : {real_rewards_used}")
        if real_rewards_used and "mean_real_reward" in m:
            print(f"  mean_real_reward  : {m['mean_real_reward']:.3f}")


# ---------------------------------------------------------------------------
# backfill-rewards subcommand
# ---------------------------------------------------------------------------

#: Minimum reward pairs needed to train a reward model (Cycle C1 gate).
_REWARD_MODEL_THRESHOLD = 50


def _cmd_backfill_rewards(args: argparse.Namespace) -> None:
    """Bootstrap drafter.db with (brief, draft, final, reward) tuples from corpus passages."""
    from cce.backfill import backfill_rewards

    count = backfill_rewards(n=args.n)
    print(f"Persisted {count} (brief, draft, final, reward) tuple(s).")


# ---------------------------------------------------------------------------
# backfill-eval subcommand
# ---------------------------------------------------------------------------

def _cmd_backfill_eval(args: argparse.Namespace) -> None:
    """Bootstrap eval_runs with 5-axis evaluations of drafted sections."""
    from cce.backfill import backfill_eval_labels

    count = backfill_eval_labels(n=args.n)
    print(f"Persisted {count} eval row(s).")


# ---------------------------------------------------------------------------
# backfill-status subcommand
# ---------------------------------------------------------------------------

def _cmd_backfill_status(args: argparse.Namespace) -> None:
    """Print row counts for drafter.db tables and reward-model readiness."""
    from cce.capture import SqliteCaptureStore

    store = SqliteCaptureStore()
    with store._connect() as conn:
        briefs    = conn.execute("SELECT COUNT(*) FROM briefs").fetchone()[0]
        drafts    = conn.execute("SELECT COUNT(*) FROM drafts").fetchone()[0]
        finals    = conn.execute("SELECT COUNT(*) FROM finals").fetchone()[0]
        rewards   = conn.execute("SELECT COUNT(*) FROM rewards").fetchone()[0]
        eval_runs = conn.execute(
            "SELECT COUNT(*) FROM eval_runs WHERE kind='backfill_eval'"
        ).fetchone()[0]

    readiness = (
        "enough to train a reward model"
        if rewards >= _REWARD_MODEL_THRESHOLD
        else "not yet"
    )

    print("## drafter.db status")
    print(f"  briefs    : {briefs}")
    print(f"  drafts    : {drafts}")
    print(f"  finals    : {finals}")
    print(f"  rewards   : {rewards}")
    print(f"  eval_runs : {eval_runs}")
    print()
    print(f"{rewards} reward pairs — {readiness} to train a reward model")


# ---------------------------------------------------------------------------
# train-reward-model subcommand
# ---------------------------------------------------------------------------

def _cmd_train_reward_model(args: argparse.Namespace) -> None:
    """Export training data from drafter.db, train a reward model, and save it."""
    import json as _json
    import os
    from pathlib import Path
    from cce.capture import SqliteCaptureStore
    from cce.reward_model import RewardModel

    model_path = os.environ.get(
        "CVC_REWARD_MODEL_PATH",
        str(Path("~/.cvc-drafter/reward_model.joblib").expanduser()),
    )

    store = SqliteCaptureStore()
    pairs = RewardModel().export_training_data(store=store)
    n = len(pairs)

    if n < 4:
        print(
            f"Not enough reward pairs to train (found {n}; need at least 4).\n"
            "  Run 'make cce-backfill' to populate drafter.db first."
        )
        return

    if n < _REWARD_MODEL_THRESHOLD:
        print(
            f"NOTE: Only {n} reward pairs available (< {_REWARD_MODEL_THRESHOLD})."
        )
        print(
            "  This model is a BOOTSTRAP — trained on synthetic backfill data, not yet\n"
            "  calibrated on real human edits.  Accuracy will improve as B1 real-usage\n"
            "  pairs accumulate.  Treat predictions as directional, not authoritative."
        )
        print()

    # Held-out evaluation for honest metrics (uses a 75/25 train/test split internally).
    metrics = RewardModel().held_out_eval(pairs)

    # Final model trained on ALL pairs for maximum coverage.
    model = RewardModel()
    model.train(pairs)
    model.save(model_path)

    # Persist a metrics sidecar for reward-model-status to display.
    _model_p = Path(model_path)
    metrics_path = _model_p.parent / (_model_p.name + ".metrics.json")
    try:
        metrics_path.write_text(_json.dumps({**metrics, "n_pairs": n}))
    except Exception:
        pass

    print(f"Trained reward model on {n} pairs → {model_path}")
    print(f"  r2          : {metrics['r2']:.4f}")
    print(f"  pearson     : {metrics['pearson']:.4f}")
    print(f"  baseline_r2 : {metrics['baseline_r2']:.4f}")


# ---------------------------------------------------------------------------
# train-likeness-model subcommand (the LV2 fix — the WORKING voice signal)
# ---------------------------------------------------------------------------

def _cmd_train_likeness_model(args: argparse.Namespace) -> None:
    """Train the firm-likeness classifier (real finals vs model drafts).

    This is the working voice signal: LV2 proved the heuristic voice axis blind;
    a real-vs-draft classifier separates them cleanly. Once saved, the eval's
    voice axis uses it automatically (see cce.eval._get_likeness_model).
    """
    import os
    from pathlib import Path
    import cce.config as _cfg
    from cce.capture import SqliteCaptureStore
    from cce.reward_model import LikenessModel

    model_path = os.environ.get("CVC_LIKENESS_MODEL_PATH", _cfg.LIKENESS_MODEL_PATH)
    store = SqliteCaptureStore()
    lm = LikenessModel()
    finals, drafts = lm.export_real_and_drafts(store=store)
    if len(finals) < 4 or len(drafts) < 4:
        print(
            f"Not enough data to train (real finals={len(finals)}, drafts={len(drafts)}; "
            "need >=4 each).\n  Run 'make cce-backfill' to populate drafter.db first."
        )
        return

    metrics = lm.held_out_auc(finals, drafts)
    lm.train(finals, drafts)
    lm.save(model_path)

    print(f"Trained likeness model on {len(finals)} real + {len(drafts)} drafts → {model_path}")
    print(f"  held-out ROC-AUC : {metrics['auc']:.4f}")
    print(f"  held-out accuracy: {metrics['accuracy']:.4f}")
    if len(finals) + len(drafts) < _REWARD_MODEL_THRESHOLD:
        print("  NOTE: bootstrap data — sharpens toward true voice as B1 real-usage pairs accrue.")
    print("  The eval voice axis now uses this trained signal (overrides the heuristic).")


# ---------------------------------------------------------------------------
# reward-model-status subcommand
# ---------------------------------------------------------------------------

def _cmd_reward_model_status(args: argparse.Namespace) -> None:
    """Report whether a trained reward model exists and its last metrics."""
    import json as _json
    import os
    from pathlib import Path
    from cce.reward_model import RewardModel

    model_path = os.environ.get(
        "CVC_REWARD_MODEL_PATH",
        str(Path("~/.cvc-drafter/reward_model.joblib").expanduser()),
    )
    p = Path(model_path)

    if not p.exists():
        print("No trained reward model found.")
        print(f"  Expected path : {model_path}")
        print(
            f"  Run 'make cce-train-reward' after backfill reaches"
            f" >= {_REWARD_MODEL_THRESHOLD} pairs."
        )
        return

    print("## Reward Model Status")
    print(f"  path : {model_path}")

    # Attempt to load to confirm the file is valid.
    try:
        RewardModel.load(model_path)
        print("  status : TRAINED (loaded successfully)")
    except Exception as exc:
        print(f"  status : ERROR — could not load: {exc}")
        return

    # Report last metrics from the sidecar file if available.
    metrics_path = p.parent / (p.name + ".metrics.json")
    if metrics_path.exists():
        try:
            m = _json.loads(metrics_path.read_text())
            print(f"  n_pairs     : {m.get('n_pairs', '?')}")
            _r2 = m.get("r2")
            _pe = m.get("pearson")
            _br = m.get("baseline_r2")
            if isinstance(_r2, float):
                print(f"  r2          : {_r2:.4f}")
            if isinstance(_pe, float):
                print(f"  pearson     : {_pe:.4f}")
            if isinstance(_br, float):
                print(f"  baseline_r2 : {_br:.4f}")
        except Exception:
            print("  metrics : (not available)")


# ---------------------------------------------------------------------------
# reward-model-predict subcommand
# ---------------------------------------------------------------------------

def _cmd_reward_model_predict(args: argparse.Namespace) -> None:
    """Predict firm-likeness score for a given text or topic."""
    import os
    from pathlib import Path
    from cce.reward_model import RewardModel

    model_path = os.environ.get(
        "CVC_REWARD_MODEL_PATH",
        str(Path("~/.cvc-drafter/reward_model.joblib").expanduser()),
    )

    text = (getattr(args, "text", None) or "").strip() or (getattr(args, "topic", None) or "").strip()
    if not text:
        print("Error: --text or --topic is required.", file=sys.stderr)
        sys.exit(1)

    if not Path(model_path).exists():
        print("No trained reward model found.")
        print(f"  Expected path : {model_path}")
        print("  Run 'make cce-train-reward' to train one first.")
        return

    try:
        model = RewardModel.load(model_path)
        score = model.predict(text)
        print(f"firm-likeness score: {score:.4f}")
    except Exception as exc:
        print(f"Error: could not predict — {exc}", file=sys.stderr)
        sys.exit(1)


# ---------------------------------------------------------------------------
# optimize subcommand
# ---------------------------------------------------------------------------

def _cmd_optimize(args: argparse.Namespace) -> None:
    """Run the VoiceSpecOptimizer and print the winning voice spec."""
    from cce.adapters.cvc_retriever import CVCRetriever
    from cce.adapters.voice_firm import FirmVoice
    from cce.capture import SqliteCaptureStore
    from cce.eval import AxisEvaluator, load_frozen_gold
    from cce.engine import DrafterEngine
    from cce.llm import make_generator
    from cce.optimize import VoiceSpecOptimizer
    import cce.config as _cfg

    generator = make_generator()
    voice = FirmVoice()
    store = SqliteCaptureStore()
    version = getattr(args, "version", None)

    print("→ Loading frozen gold …")
    frozen_gold = load_frozen_gold(store, version=version)
    print(f"  {len(frozen_gold)} gold items loaded.")

    print("→ Building drafter + evaluator …")
    retriever = CVCRetriever()
    engine = DrafterEngine(retriever, voice, generator, capture=store)
    evaluator = AxisEvaluator(generator)

    optimizer = VoiceSpecOptimizer(
        drafter=engine,
        evaluator=evaluator,
        store=store,
    )

    print("→ Running optimization …")
    winner, result = optimizer.optimize(frozen_gold, voice)

    print()
    print("## Optimization Result")
    print(f"  run_id          : {result.run_id}")
    print(f"  baseline_score  : {result.baseline_score:.3f}")
    print(f"  winning_score   : {result.winning_score:.3f}")
    print(f"  n_candidates    : {result.n_candidates}")
    print(f"  improved        : {result.improved}")
    print()

    if result.improved:
        label = getattr(winner, "label", "(candidate)")
        print(f"✓ Winner: {label}")
        print()
        print("## Winning System Prompt (preview)")
        print(winner.system_prompt()[:600])
    else:
        print("→ No improvement found; baseline voice spec retained.")


# ---------------------------------------------------------------------------
# Parser setup
# ---------------------------------------------------------------------------

def _cmd_import_pairs(args: argparse.Namespace) -> None:
    """Ingest pairs exported by the cce_export_pairs MCP tool into the local drafter.db.

    Backs up a hosted server's accruing flywheel data (real drafts + accepted finals) into the
    durable local store, ready for `cce train-likeness-model`. Dedups finals by content,
    so re-importing the same export is idempotent. No reward is recomputed — the likeness
    model trains on the texts (finals = label 1, drafts = label 0).
    """
    import json
    from pathlib import Path
    from cce.capture import SqliteCaptureStore
    from cce.contracts import Brief, Draft, Final

    try:
        rows = json.loads(Path(args.json_path).expanduser().read_text())
    except Exception as exc:  # noqa: BLE001
        print(f"Error: could not read JSON at {args.json_path!r}: {exc}", file=sys.stderr)
        sys.exit(1)
    if not isinstance(rows, list):
        print("Error: expected a JSON list of {topic, draft, final} objects.", file=sys.stderr)
        sys.exit(1)

    store = SqliteCaptureStore()
    with store._connect() as conn:
        seen = {r[0] for r in conn.execute(
            "SELECT content FROM finals WHERE content IS NOT NULL")}

    imported = skipped = 0
    for row in rows:
        final_text = (row.get("final") or "").strip()
        draft_text = (row.get("draft") or "").strip()
        if not final_text:
            continue
        if final_text in seen:
            skipped += 1
            continue
        seen.add(final_text)
        brief = Brief(id=str(uuid.uuid4()), kind="draft",
                      topic=(row.get("topic") or "")[:500], params={})
        drft = Draft(id=str(uuid.uuid4()), brief_id=brief.id, content=draft_text,
                     model="claude", claims=[], evidence=[])
        fin = Final(id=str(uuid.uuid4()), brief_id=brief.id, draft_id=drft.id,
                    content=final_text, edited_by="import")
        store.save_brief(brief)
        store.save_draft(drft)
        store.save_final(fin)
        imported += 1

    print(f"Imported {imported} pair(s); skipped {skipped} duplicate(s). "
          f"Retrain with: cce train-likeness-model")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cce",
        description="Content Cognition Engine — local retrieval-grounded drafter",
    )
    subparsers = parser.add_subparsers(dest="subcommand", metavar="subcommand")
    subparsers.required = True

    # -- draft -------------------------------------------------------------
    draft_p = subparsers.add_parser(
        "draft",
        help="Draft a voiced, cited report section for a given topic",
    )
    draft_p.add_argument(
        "topic",
        help="The topic to draft (e.g. 'CVC portfolio construction trends')",
    )
    draft_p.add_argument(
        "--out",
        help="Write an editable draft file (with an id header) for the B1 edit loop",
    )
    draft_p.set_defaults(func=_cmd_draft)

    # -- position (D1 analyst rung) ----------------------------------------
    pos_p = subparsers.add_parser(
        "position",
        help="Take and defend a position on a question (claim -> case -> counter -> conclusion)",
    )
    pos_p.add_argument(
        "question",
        help="The question to take a position on (e.g. 'Should CVCs prioritize strategic over financial returns?')",
    )
    pos_p.add_argument(
        "--out",
        help="Write an editable position file (with an id header) for the B1 edit loop",
    )
    pos_p.set_defaults(func=_cmd_position)

    # -- restyle (C2 likeness-gated voice styler) --------------------------
    rs_p = subparsers.add_parser(
        "restyle",
        help="Rewrite a draft into the firm's voice, kept only if likeness improves",
    )
    rs_p.add_argument("--file", help="Path to a draft file to restyle")
    rs_p.add_argument("--text", help="Inline text to restyle (alternative to --file)")
    rs_p.set_defaults(func=_cmd_restyle)

    # -- export-styler-data (C2 fine-tune scaffold) ------------------------
    esd_p = subparsers.add_parser(
        "export-styler-data",
        help="Write generic->house-voice styler training pairs as instruction JSONL",
    )
    esd_p.add_argument("--out", required=True, help="Output JSONL path")
    esd_p.add_argument("--n", type=int, default=20, help="Number of pairs (default 20)")
    esd_p.set_defaults(func=_cmd_export_styler_data)

    # -- record-final -------------------------------------------------------
    rf_p = subparsers.add_parser(
        "record-final",
        help="Record a human-edited final text and compute its reward",
    )
    rf_p.add_argument(
        "draft_id",
        help="UUID of the draft to record against (printed by 'draft')",
    )
    rf_p.add_argument(
        "final_text",
        help="The human-edited final content",
    )
    rf_p.set_defaults(func=_cmd_record_final)

    # -- record-edit (B1 ergonomic loop) ------------------------------------
    re_p = subparsers.add_parser(
        "record-edit",
        help="Read an edited draft file (from 'draft --out') and capture the edit as a reward",
    )
    re_p.add_argument(
        "--file",
        required=True,
        help="Path to the edited draft file written by 'draft --out'",
    )
    re_p.add_argument(
        "--draft-id",
        dest="draft_id",
        default=None,
        help="Draft id (optional; read from the file's id header if omitted)",
    )
    re_p.set_defaults(func=_cmd_record_edit)

    # -- pairs --------------------------------------------------------------
    pairs_p = subparsers.add_parser(
        "pairs",
        help="Print all (brief, draft, final, reward) tuples from the capture store",
    )
    pairs_p.add_argument(
        "--kind",
        default=None,
        help="Filter by brief kind (e.g. 'draft')",
    )
    pairs_p.set_defaults(func=_cmd_pairs)

    # -- import-pairs -------------------------------------------------------
    imp_p = subparsers.add_parser(
        "import-pairs",
        help="Ingest pairs exported by cce_export_pairs (JSON) into the local drafter.db",
    )
    imp_p.add_argument("json_path", help="Path to the exported pairs JSON file")
    imp_p.set_defaults(func=_cmd_import_pairs)

    # -- mine-voice ---------------------------------------------------------
    mv_p = subparsers.add_parser(
        "mine-voice",
        help="Mine the CVC corpus for voice signals and write voice artifacts",
    )
    mv_p.add_argument(
        "--voice-dir",
        dest="voice_dir",
        default=None,
        help="Output directory for voice artifacts (default: cce/voice/)",
    )
    mv_p.set_defaults(func=_cmd_mine_voice)

    # -- gen-synth ----------------------------------------------------------
    gs_p = subparsers.add_parser(
        "gen-synth",
        help="Generate synthetic (positive, negative) training pairs",
    )
    gs_p.add_argument(
        "--topic",
        default="corporate venture capital strategy",
        help="Topic to retrieve passages for",
    )
    gs_p.add_argument(
        "--limit",
        type=int,
        default=5,
        help="Number of passages to degrade per axis",
    )
    gs_p.add_argument(
        "--axis",
        default="voice",
        choices=["voice", "grounding", "insight"],
        help="Axis to degrade (default: voice)",
    )
    gs_p.set_defaults(func=_cmd_gen_synth)

    # -- build-gold ---------------------------------------------------------
    bg_p = subparsers.add_parser(
        "build-gold",
        help="Build a gold evaluation set from corpus positives + synthetic negatives",
    )
    bg_p.add_argument(
        "--base",
        default=None,
        help="CVC library base directory (default: CVC_BASE env or ~/content-library)",
    )
    bg_p.set_defaults(func=_cmd_build_gold)

    # -- eval ---------------------------------------------------------------
    eval_p = subparsers.add_parser(
        "eval",
        help="Draft and evaluate a topic on all 5 axes",
    )
    eval_p.add_argument(
        "topic",
        help="Topic to draft and evaluate",
    )
    eval_p.set_defaults(func=_cmd_eval)

    # -- eval-judge ---------------------------------------------------------
    ej_p = subparsers.add_parser(
        "eval-judge",
        help="Score the gold set with AxisEvaluator and report calibration metrics",
    )
    ej_p.add_argument(
        "--base",
        default=None,
        help="CVC library base directory",
    )
    ej_p.set_defaults(func=_cmd_eval_judge)

    # -- voice-report -------------------------------------------------------
    vr_p = subparsers.add_parser(
        "voice-report",
        help="Mine the CVC corpus and print a voice summary (lexicon, exemplar count, guide preview)",
    )
    vr_p.add_argument(
        "--base",
        default=None,
        help="CVC library base directory (default: CVC_BASE env)",
    )
    vr_p.set_defaults(func=_cmd_voice_report)

    # -- eval-report --------------------------------------------------------
    er_p = subparsers.add_parser(
        "eval-report",
        help="Compute per-axis discrimination from frozen gold and print the report",
    )
    er_p.add_argument(
        "--version",
        default=None,
        help="Frozen gold version tag (default: all rows)",
    )
    er_p.set_defaults(func=_cmd_eval_report)

    # -- backfill-rewards ---------------------------------------------------
    br_p = subparsers.add_parser(
        "backfill-rewards",
        help="Bootstrap drafter.db with (brief, draft, final, reward) tuples from corpus",
    )
    br_p.add_argument(
        "--n",
        type=int,
        default=20,
        help="Maximum number of passages to process (default: 20)",
    )
    br_p.set_defaults(func=_cmd_backfill_rewards)

    # -- backfill-eval ------------------------------------------------------
    be_p = subparsers.add_parser(
        "backfill-eval",
        help="Bootstrap eval_runs with 5-axis evaluations of drafted sections",
    )
    be_p.add_argument(
        "--n",
        type=int,
        default=20,
        help="Maximum number of topics to evaluate (default: 20)",
    )
    be_p.set_defaults(func=_cmd_backfill_eval)

    # -- backfill-status ----------------------------------------------------
    bs_p = subparsers.add_parser(
        "backfill-status",
        help="Print row counts for drafter.db tables and reward-model readiness",
    )
    bs_p.set_defaults(func=_cmd_backfill_status)

    # -- optimize -----------------------------------------------------------
    opt_p = subparsers.add_parser(
        "optimize",
        help="Run VoiceSpecOptimizer: find the best voice spec via eval-gated candidate search",
    )
    opt_p.add_argument(
        "--version",
        default=None,
        help="Frozen gold version tag to optimize against (default: all rows)",
    )
    opt_p.set_defaults(func=_cmd_optimize)

    # -- optimize-report ----------------------------------------------------
    or_p = subparsers.add_parser(
        "optimize-report",
        help="Print a summary of the latest optimization runs from drafter.db",
    )
    or_p.add_argument(
        "--limit",
        type=int,
        default=5,
        help="Number of most-recent runs to show (default: 5)",
    )
    or_p.set_defaults(func=_cmd_optimize_report)

    # -- train-reward-model ------------------------------------------------
    trm_p = subparsers.add_parser(
        "train-reward-model",
        help="Export training data from drafter.db, train a reward model, and save it",
    )
    trm_p.set_defaults(func=_cmd_train_reward_model)

    # -- train-likeness-model ----------------------------------------------
    tlm_p = subparsers.add_parser(
        "train-likeness-model",
        help="Train the firm-likeness classifier (real finals vs drafts) — the working voice signal",
    )
    tlm_p.set_defaults(func=_cmd_train_likeness_model)

    # -- reward-model-status -----------------------------------------------
    rms_p = subparsers.add_parser(
        "reward-model-status",
        help="Report whether a trained reward model exists and its last metrics",
    )
    rms_p.set_defaults(func=_cmd_reward_model_status)

    # -- reward-model-predict ----------------------------------------------
    rmp_p = subparsers.add_parser(
        "reward-model-predict",
        help="Predict firm-likeness score for a given text or topic",
    )
    rmp_p.add_argument(
        "--text",
        default=None,
        help="Draft text to score",
    )
    rmp_p.add_argument(
        "--topic",
        default=None,
        help="Topic text to score (alias for --text)",
    )
    rmp_p.set_defaults(func=_cmd_reward_model_predict)

    return parser


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> None:
    parser = _build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
