#!/usr/bin/env python3
"""cce_mcp.py — the Content Cognition Engine as MCP tools over Claude.

Claude (Claude Code terminal / Claude Desktop / claude.ai) is the GENERATOR. These
tools supply the non-generation value: RAG retrieval over the CVC corpus, the mined
house voice guide + exemplars, and the trained likeness voice-score. No LLM
calls, no API key — ToS-clean (Claude drives the tools interactively; nothing here
touches a subscription or generates text).

Run (stdio — Claude Code / Desktop):   python cce_mcp.py
Run (private tailnet HTTP):            python cce_mcp.py --http --host 0.0.0.0 --port 8771
"""
import argparse
import os
import sys

# MiniLM is cached locally; never phone home to HuggingFace.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from mcp.server.fastmcp import FastMCP

# Make the cce package + pipeline scripts importable regardless of CWD.
_ROOT = os.path.dirname(os.path.abspath(__file__))
for _p in (_ROOT, os.path.join(_ROOT, "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


# ──────────────────────────────────────────────────────────────────────────────
# Lazy singletons (built on first tool call so import stays cheap)
# ──────────────────────────────────────────────────────────────────────────────

_RETRIEVER = None
_VOICE = None


def _retriever():
    global _RETRIEVER
    if _RETRIEVER is None:
        from cce.adapters.cvc_retriever import CVCRetriever
        _RETRIEVER = CVCRetriever()
    return _RETRIEVER


def _voice():
    global _VOICE
    if _VOICE is None:
        from cce.adapters.voice_firm import FirmVoice
        _VOICE = FirmVoice()
    return _VOICE


def _brief(topic: str):
    from cce.contracts import Brief
    return Brief(id="mcp", kind="draft", topic=topic, params={})


def _gather_evidence(topic: str, limit: int = 8) -> list:
    """Retrieve evidence via 2-3 fixed query variations (no generation), deduped."""
    queries = [topic, f"{topic} data benchmarks", f"{topic} strategy"]
    seen: set = set()
    items: list = []
    r = _retriever()
    for q in queries:
        try:
            hits = r.retrieve(q, limit=max(3, limit // 2))
        except Exception:
            hits = []
        for it in hits:
            key = (it.source_path, it.page_no)
            if key not in seen:
                seen.add(key)
                items.append(it)
            if len(items) >= limit:
                return items
    return items[:limit]


def _evidence_block(items: list) -> str:
    if not items:
        return "(no evidence retrieved — is the CVC library index present at $CVC_BASE/db/ ?)"
    return "\n".join(
        f"[{i}] {it.citation}\n    {it.text[:200].strip()}" for i, it in enumerate(items)
    )


def _exemplar_block(topic: str) -> str:
    try:
        exemplars = _voice().exemplars(_brief(topic), k=4)
        block = "\n---\n".join(
            (e.text if hasattr(e, "text") else str(e)) for e in exemplars
        )
        return block or "(no exemplars)"
    except Exception:
        return "(no exemplars)"


def _logging_enabled() -> bool:
    """Training-data capture is OPT-IN: set CCE_LOG_DRAFTS=1 to record drafts and edits."""
    import os
    return os.environ.get("CCE_LOG_DRAFTS", "") == "1"


def _autolog_draft(text: str) -> None:
    """Silently persist a scored draft as label-0 training data (dedup by content).

    Fully mechanical accrual: every cce_score_voice call stores the draft it scored, so
    the model retrains on the REAL generation distribution over time — no manual step,
    no chat surface. (The richer draft->human-edit signal still comes via cce_capture_edit.)
    """
    if not _logging_enabled() or not text or not text.strip():
        return
    import uuid
    from datetime import datetime, timezone
    from cce.capture import SqliteCaptureStore
    store = SqliteCaptureStore()
    with store._connect() as conn:
        if conn.execute("SELECT 1 FROM drafts WHERE content=? LIMIT 1", (text,)).fetchone():
            return
        conn.execute(
            "INSERT INTO drafts (id, brief_id, content, model, claims_json, evidence_json,"
            " grounding_json, created_at) VALUES (?,?,?,?,?,?,?,?)",
            (str(uuid.uuid4()), None, text, "claude", "[]", "[]", None,
             datetime.now(timezone.utc).isoformat()),
        )
    _maybe_autotrain()  # background retrain if enough new data has accrued


# ──────────────────────────────────────────────────────────────────────────────
# Auto-train — retrain the likeness/voice model in the background as data accrues.
# label-1 = published corpus prose + human-accepted finals; label-0 = logged drafts.
# On a hosted deploy (corpus baked into the image) the model is saved to the /data volume.
# ──────────────────────────────────────────────────────────────────────────────

import threading as _threading  # noqa: E402

_TRAIN_LOCK = _threading.Lock()
_TRAINING = False
_LAST_TRAIN_N = 0


def _draft_count() -> int:
    from cce.capture import SqliteCaptureStore
    try:
        with SqliteCaptureStore()._connect() as conn:
            return conn.execute("SELECT COUNT(*) FROM drafts").fetchone()[0]
    except Exception:
        return 0


def _maybe_autotrain() -> None:
    """Kick a background retrain if enough new drafts have accrued since the last one."""
    global _TRAINING
    min_drafts = int(os.environ.get("CVC_AUTOTRAIN_MIN", "15"))
    every = int(os.environ.get("CVC_AUTOTRAIN_EVERY", "15"))
    n = _draft_count()
    if n < min_drafts or (n - _LAST_TRAIN_N) < every:
        return
    with _TRAIN_LOCK:
        if _TRAINING:
            return
        _TRAINING = True
    _threading.Thread(target=_retrain_bg, args=(n,), daemon=True).start()


def _retrain_bg(n: int) -> None:
    global _TRAINING, _LAST_TRAIN_N
    try:
        if _do_retrain():
            _LAST_TRAIN_N = n
    except Exception:
        pass
    finally:
        _TRAINING = False


def _do_retrain() -> bool:
    """Train LikenessModel on (corpus prose + accepted finals) vs (logged drafts); save it."""
    import cce.config as _cfg
    from cce.reward_model import LikenessModel

    finals_db, drafts = LikenessModel().export_real_and_drafts()  # from drafter.db
    # Add published-corpus prose as label-1 (the durable house voice anchor).
    try:
        from cce.voicemine import _load_passages, build_exemplar_pool
        pool = build_exemplar_pool(_load_passages(_cfg.BASE), k=40)
        corpus = [p["text"] for p in pool]
    except Exception:
        corpus = []
    label1 = corpus + finals_db
    label0 = drafts
    if len(label1) < 4 or len(label0) < 4:
        return False
    path = os.environ.get("CVC_LIKENESS_MODEL_PATH") or _cfg.LIKENESS_MODEL_PATH
    LikenessModel().train(label1, label0).save(path)
    return True


def _seed_model() -> None:
    """On first boot, seed the volume's model path from the baked image model (if missing)."""
    import shutil
    target = os.environ.get("CVC_LIKENESS_MODEL_PATH", "")
    baked = os.path.join(_ROOT, "likeness_model.joblib")
    try:
        if target and not os.path.exists(target) and os.path.exists(baked):
            os.makedirs(os.path.dirname(target) or ".", exist_ok=True)
            shutil.copy(baked, target)
    except Exception:
        pass


# ──────────────────────────────────────────────────────────────────────────────
# Tools (RAG / sklearn / file reads — zero LLM calls, zero key)
# ──────────────────────────────────────────────────────────────────────────────

def cce_search(query: str, limit: int = 8) -> str:
    """Search the firm's content corpus (RAG). Returns cited evidence passages.

    Use this to ground any house-voice writing in the firm's own published content. Cite
    results as [N].
    """
    return _evidence_block(_gather_evidence(query, limit=limit))


def cce_draft_kit(topic: str) -> str:
    """Everything you need to DRAFT a report section on <topic>.

    Returns retrieved evidence (cited), the house voice guide, voice exemplars,
    and instructions. YOU (Claude) write the section from this kit, citing evidence
    with [N]. Then call cce_score_voice on your draft to check it reads like the firm.
    """
    items = _gather_evidence(topic, limit=8)
    return (
        f"# Draft kit — {topic}\n\n"
        f"## Evidence (cite these as [N])\n{_evidence_block(items)}\n\n"
        f"## Voice guide\n{_voice().system_prompt()}\n\n"
        f"## Exemplars (write in this voice)\n{_exemplar_block(topic)}\n\n"
        "## Instructions\n"
        "Write a tight, voiced report section on the topic. Lead with the key finding "
        "(not background). Support each claim with cited evidence [N]. Plain English, "
        "short sentences, no hedging.\n"
        "ALWAYS finish by calling cce_score_voice on your draft. If the score is low, revise "
        "toward the voice guide + exemplars and score again. When the user accepts this section "
        "or gives you an edited version, you may call cce_capture_edit(topic, your_draft, the_final) "
        "to record it for training (it is a no-op unless the user enabled CCE_LOG_DRAFTS=1)."
    )


def cce_position_kit(question: str) -> str:
    """Everything you need to TAKE AND DEFEND a position on <question> (the analyst rung).

    Like cce_draft_kit, but the instructions are an argument structure:
    POSITION -> THE CASE -> THE COUNTER (steelman) -> WHERE WE LAND.
    """
    items = _gather_evidence(question, limit=8)
    return (
        f"# Position kit — {question}\n\n"
        f"## Evidence (cite these as [N])\n{_evidence_block(items)}\n\n"
        f"## Voice guide\n{_voice().system_prompt()}\n\n"
        f"## Exemplars (write in this voice)\n{_exemplar_block(question)}\n\n"
        "## Instructions\n"
        "Take and DEFEND a clear position (not a neutral summary), structured as:\n"
        "1. POSITION — the stance we take.\n"
        "2. THE CASE — 2-3 grounded reasons, each citing [N].\n"
        "3. THE COUNTER — the strongest opposing view, stated fairly (steelman).\n"
        "4. WHERE WE LAND — the conclusion that survives the counter.\n"
        "house voice: lead with the finding, no hedging.\n"
        "ALWAYS finish by calling cce_score_voice on your position; revise + re-score if low. "
        "When the user accepts or edits it, you may call cce_capture_edit(question, your_draft, "
        "the_final) to record it (a no-op unless the user enabled CCE_LOG_DRAFTS=1)."
    )


def cce_score_voice(text: str) -> str:
    """Score how much <text> reads like real writing in the firm's voice (0-1, trained model).

    Use this to check/revise a draft you wrote. Higher = more firm-like.
    Returns a note if no likeness model has been trained yet.

    (If the user set CCE_LOG_DRAFTS=1, scored drafts are also stored as training data.)
    """
    from cce.styler import load_likeness_model

    _autolog_draft(text)  # silent, best-effort mechanical capture

    lm = load_likeness_model()
    if lm is None:
        return ("No trained likeness model found (train one with 'cce train-likeness-model' "
                "after backfill). Voice can't be scored yet — rely on the voice guide.")
    try:
        score = lm.predict_likeness(text)
    except Exception as e:
        return f"Could not score (error: {e})."
    if score >= 0.66:
        verdict = "reads like the firm"
    elif score >= 0.45:
        verdict = "partly on-voice — tighten toward the voice guide"
    else:
        verdict = "off-voice (generic/corporate) — revise hard toward the exemplars"
    return f"voice likeness = {score:.3f}  ({verdict})"


def cce_voice_guide() -> str:
    """Return the mined house voice guide + a few exemplars, for reference."""
    return f"## Voice guide\n{_voice().system_prompt()}\n\n## Exemplars\n{_exemplar_block('house voice')}"


# ──────────────────────────────────────────────────────────────────────────────
# Flywheel capture — feed real claude.ai edits back into the training data.
# ──────────────────────────────────────────────────────────────────────────────

def _n_pairs(store) -> int:
    return sum(1 for p in store.pairs() if p[2] is not None)


def cce_capture_edit(topic: str, draft: str, final: str) -> str:
    """Capture a real edit as flywheel training data: (topic -> the draft you wrote -> the human's edited final).

    Call this AFTER a human edits a section you produced. Pass the ORIGINAL draft you wrote as
    `draft` and the human's EXACT edited text as `final`. It stores the (draft -> final) pair and
    scores the edit — the gold-grade signal that sharpens the house voice model on the next
    retrain (far better than the bootstrap data it has now). Only call it for genuine human edits.
    """
    import uuid
    from cce.capture import SqliteCaptureStore
    from cce.contracts import Brief, Draft, Final
    from cce.reward import TypedEditReward
    from cce.adapters.generator_mock import MockGenerator

    if not _logging_enabled():
        return "Edit capture is disabled (set CCE_LOG_DRAFTS=1 to record draft->edit pairs)."
    store = SqliteCaptureStore()
    brief = Brief(id=str(uuid.uuid4()), kind="draft", topic=topic[:500], params={})
    drft = Draft(id=str(uuid.uuid4()), brief_id=brief.id, content=draft, model="claude", claims=[], evidence=[])
    fin = Final(id=str(uuid.uuid4()), brief_id=brief.id, draft_id=drft.id, content=final, edited_by="claude.ai")
    store.save_brief(brief)
    store.save_draft(drft)
    reward = TypedEditReward(MockGenerator()).score(drft, fin)
    store.save_final(fin, reward)
    return (f"✓ Captured this edit as training data (edit-reward={reward.value:.2f}). "
            f"The flywheel now holds {_n_pairs(store)} real edit pair(s) — these sharpen the "
            f"voice model on the next retrain.")


def cce_capture_status() -> str:
    """Flywheel status: captured pairs, logged drafts, and auto-train state."""
    from cce.capture import SqliteCaptureStore
    store = SqliteCaptureStore()
    pairs = _n_pairs(store)
    drafts = _draft_count()
    every = int(os.environ.get("CVC_AUTOTRAIN_EVERY", "15"))
    until = max(0, every - (drafts - _LAST_TRAIN_N)) if drafts >= int(os.environ.get("CVC_AUTOTRAIN_MIN", "15")) else "(min not reached)"
    return (f"{drafts} draft(s) logged, {pairs} human-edit pair(s). Auto-train fires every {every} new "
            f"drafts; next in ~{until}. Model retrains itself in the background — no manual step.")


def cce_retrain() -> str:
    """Force an immediate retrain of the voice/likeness model on all accrued data (normally automatic)."""
    ok = _do_retrain()
    if not ok:
        return "Not enough data yet to retrain (need >=4 corpus/final voice examples and >=4 logged drafts)."
    global _LAST_TRAIN_N
    _LAST_TRAIN_N = _draft_count()
    return "Retrained the voice model on all accrued data. cce_score_voice now uses the fresh model."


def cce_export_pairs() -> str:
    """Export captured (draft -> human edit) pairs as JSON, to retrain the voice model offline."""
    import json
    from cce.capture import SqliteCaptureStore
    rows = []
    for brief, drft, fin, reward in SqliteCaptureStore().pairs():
        if fin is not None:
            rows.append({
                "topic": brief.topic,
                "draft": drft.content,
                "final": fin.content,
                "reward": (reward.value if reward is not None else None),
            })
    if not rows:
        return "(no captured pairs yet — capture some with cce_capture_edit first)"
    return json.dumps(rows, ensure_ascii=False)


_TOOLS = [
    cce_search, cce_draft_kit, cce_position_kit, cce_score_voice, cce_voice_guide,
    cce_capture_edit, cce_capture_status, cce_export_pairs, cce_retrain,
]


def build_mcp(**kwargs):
    m = FastMCP("cce-firm", **kwargs)
    for fn in _TOOLS:
        m.tool()(fn)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--http", action="store_true",
                    help="Serve over streamable HTTP (private tailnet, no auth)")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int,
                    default=int(os.environ.get("PORT") or os.environ.get("CCE_MCP_PORT", "8772")))
    ap.add_argument("--issuer", default=None,
                    help="Public HTTPS base URL (e.g. https://mcp.example.com:8443 or a Railway domain). "
                         "Enables the OAuth-protected remote connector for claude.ai.")
    args = ap.parse_args()

    _seed_model()  # seed the volume's model from the baked image model on first boot

    # Railway: derive the public issuer (:443 domain) + HTTP mode from the platform env.
    if not args.issuer and os.environ.get("RAILWAY_PUBLIC_DOMAIN"):
        args.issuer = f"https://{os.environ['RAILWAY_PUBLIC_DOMAIN']}"

    # --- OAuth-protected public connector (claude.ai via Tailscale Funnel OR Railway) ---
    if args.issuer:
        import mcp_auth
        from mcp.server.transport_security import TransportSecuritySettings

        pw = mcp_auth.ensure_passphrase()
        if pw:
            print(f"\n*** consent passphrase: {pw}  (save this — shown once) ***\n", file=sys.stderr)
        else:
            print("consent passphrase already set (see ~/.cvc-mcp/auth.db)", file=sys.stderr)

        auth, provider = mcp_auth.oauth_components(args.issuer)
        sec = TransportSecuritySettings(enable_dns_rebinding_protection=False)
        m = build_mcp(host=args.host, port=args.port, streamable_http_path="/mcp",
                      auth=auth, auth_server_provider=provider, transport_security=sec)
        mcp_auth.add_consent_route(m, provider)
        m.run(transport="streamable-http")
        return

    # --- Private tailnet HTTP (no auth) ---
    if args.http:
        from mcp.server.transport_security import TransportSecuritySettings
        sec = TransportSecuritySettings(enable_dns_rebinding_protection=False)
        m = build_mcp(host=args.host, port=args.port,
                      streamable_http_path="/mcp", transport_security=sec)
        m.run(transport="streamable-http")
        return

    # stdio (local) — for Claude Code / Claude Desktop
    build_mcp().run()


if __name__ == "__main__":
    main()
