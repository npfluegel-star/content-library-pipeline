"""Voice mining — T10.

Functions
---------
prose_density(text)                         -> float
mine_lexicon(passages)                      -> list[str]
distill_style_guide(passages, generator)    -> str
build_exemplar_pool(passages, k=40)         -> list[dict]
mine_voice(base, generator, passages, voice_dir) -> None
voice_report(passages, generator)           -> dict

mine_voice writes:
  cce/voice/firm_voice.md   — lexicon fingerprint + distilled style guide
  cce/voice/exemplars.jsonl        — >=20 exemplar entries

FirmVoice (unchanged) loads those files normally.
"""

import json
import os
import re
from typing import Optional

import cce.config as _cfg
from cce.contracts import EvidenceItem

# The default output directory is cce/voice/ (next to this file at cce/voicemine.py).
_VOICE_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "voice",
)

# Compiled regex helpers shared by prose_density and pool building.
_RE_TOKENS = re.compile(r'\S+')
_RE_ALPHA = re.compile(r'[a-zA-Z]{2,}')

# Minimum prose density for a passage to enter the exemplar pool.
_PROSE_DENSITY_THRESHOLD = 0.4

# Exemplar-quality helpers: keep voiced prose, drop slide titles / name-role fragments.
_RE_SENT = re.compile(r'[.!?]')
_TITLE_MARKERS = re.compile(
    r'\b(head of|manager|co-?founder|ceo|cto|coo|cfo|vp|vice president|director|'
    r'partner|lead|insights? by|confidential|proprietary|summary notes?|template|'
    r'agenda|speaker|panel|moderator)\b',
    re.I,
)


def _caps_ratio(words: list) -> float:
    if not words:
        return 0.0
    return sum(1 for w in words if w[:1].isupper()) / len(words)


def _is_quality_exemplar(text: str) -> bool:
    """True if *text* reads as voiced prose, not a slide title / name-role fragment."""
    words = text.split()
    if len(words) < 8:
        return False
    caps = _caps_ratio(words)
    if caps > 0.5:                       # Title-Cased tokens dominate → name/title list
        return False
    if _TITLE_MARKERS.search(text) and (caps > 0.3 or len(words) < 25):
        return False                     # attribution / role fragment
    return True


def _exemplar_quality_score(text: str) -> float:
    """Rank score for exemplar selection: prose density + sentence structure + substance."""
    density = prose_density(text)
    sentences = min(len(_RE_SENT.findall(text)), 5) / 5.0
    length = min(len(text.split()), 60) / 60.0
    return 0.5 * density + 0.3 * sentences + 0.2 * length


def _strip_md_headers(text: str) -> str:
    """Drop markdown header lines so mined LLM output can't duplicate our section headers."""
    return "\n".join(
        ln for ln in text.splitlines() if not ln.lstrip().startswith("#")
    ).strip()


_RE_EMAIL = re.compile(r'\b[\w.+-]+@[\w-]+\.[\w.-]+\b')


def _is_attribution_segment(seg: str) -> bool:
    """True if a text segment looks like a title / name / role attribution, not prose."""
    words = seg.split()
    if len(words) < 4:
        return True
    if _TITLE_MARKERS.search(seg):
        return True
    if _caps_ratio(words) > 0.5:
        return True
    if not _RE_SENT.search(seg) and _caps_ratio(words) > 0.35:
        return True
    return False


def _trim_leading_attribution_blob(text: str) -> str:
    """For single-line blobs: slide to the first caps-light prose window."""
    words = text.split()
    n = len(words)
    win = 8
    for i in range(0, max(1, n - win)):
        window = words[i:i + win]
        if _caps_ratio(window) < 0.35 and not _TITLE_MARKERS.search(" ".join(window)):
            return " ".join(words[i:])
    return text


def _clean_exemplar_text(text: str) -> str:
    """Strip leading attribution / title / name / email noise glued on by PDF extraction.

    Keeps the passage from its first real prose sentence onward. Falls back to the
    original text if cleaning would leave too little.
    """
    if not text or not text.strip():
        return text
    t = _RE_EMAIL.sub("", text)
    segments = [s.strip() for s in re.split(r'[\r\n]+', t) if s.strip()]
    if len(segments) > 1:
        body = list(segments)
        while body and _is_attribution_segment(body[0]):
            body.pop(0)
        cleaned = " ".join(body) if body else " ".join(segments)
    else:
        cleaned = _trim_leading_attribution_blob(t)
    cleaned = " ".join(cleaned.split())
    return cleaned if len(cleaned.split()) >= 8 else " ".join(text.split())


# ---------------------------------------------------------------------------
# prose_density  (public — used by hardening tests and pool builder)
# ---------------------------------------------------------------------------

def prose_density(text: str) -> float:
    """Return the fraction of whitespace-delimited tokens that are alpha-rich.

    A token is *alpha-rich* if it contains at least two consecutive alphabetic
    characters (i.e., it reads as a word, not a number or symbol run).

    Returns a float in [0.0, 1.0].  Higher = prose-like; lower = chart/number-soup.

    Examples
    --------
    >>> prose_density("33%\\n42%\\n47%\\n2024\\n50%")
    0.0
    >>> prose_density("Corporate venture capital enables innovation.")
    1.0
    """
    tokens = _RE_TOKENS.findall(text)
    if not tokens:
        return 0.0
    alpha_rich = sum(1 for t in tokens if _RE_ALPHA.search(t))
    return alpha_rich / len(tokens)


# ---------------------------------------------------------------------------
# mine_lexicon
# ---------------------------------------------------------------------------

def mine_lexicon(passages: list) -> list[str]:
    """Return distinctive terms from *passages* using tf-idf.

    Drops pure-number / chart tokens (e.g. "33", "2024", bare digits) and
    requires that every returned term contains at least two alphabetic
    characters.  Returns at most 50 alpha-rich terms ranked by aggregate
    tf-idf weight.

    Parameters
    ----------
    passages:
        List of EvidenceItem, plain strings, or any object with a .text
        attribute.

    Returns
    -------
    list[str]
        Top alpha-rich terms ranked by aggregate tf-idf weight, with generic
        English stopwords removed (sklearn built-in list).  Returns at most 50
        terms.  Returns [] when the corpus is empty or all terms are
        stopwords/digit-only.
    """
    from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415

    texts = [_passage_text(p) for p in passages]
    texts = [t for t in texts if t.strip()]
    if not texts:
        return []

    vectorizer = TfidfVectorizer(
        stop_words="english",
        max_features=200,
        ngram_range=(1, 2),
        min_df=1,
    )
    try:
        matrix = vectorizer.fit_transform(texts)
    except ValueError:
        # Raised when all terms are filtered out.
        return []

    # Aggregate tf-idf weight across the whole corpus for each feature.
    scores = np.asarray(matrix.sum(axis=0)).flatten()
    feature_names = vectorizer.get_feature_names_out()
    ranked = sorted(zip(scores, feature_names), reverse=True)

    # Drop pure-number / chart tokens: require >=2 alphabetic characters per term.
    meaningful = [
        term for _, term in ranked
        if _is_meaningful_term(term)
    ]
    return meaningful[:50]


def _is_meaningful_term(term: str) -> bool:
    """Return True if *term* is alpha-rich — contains at least 2 alphabetic chars."""
    alpha_chars = sum(1 for c in term if c.isalpha())
    return alpha_chars >= 2


# ---------------------------------------------------------------------------
# distill_style_guide
# ---------------------------------------------------------------------------

def distill_style_guide(passages: list, generator) -> str:
    """Produce a style guide with LEXICON, STANCE/RHETORIC, and STRUCTURE sections.

    Makes ONE generator call using a prose-filtered sample of *passages*.
    The returned string always contains the three labeled section headers so
    that FirmVoice and downstream tests can parse them reliably.

    Parameters
    ----------
    passages:
        Source passages (EvidenceItem, str, or any object with .text).
    generator:
        Object implementing the Generator protocol (.generate(system, messages)).

    Returns
    -------
    str
        Concise style guide with LEXICON / STANCE/RHETORIC / STRUCTURE.
    """
    lexicon = mine_lexicon(passages)
    lexicon_str = ", ".join(lexicon[:25]) if lexicon else "(none extracted)"

    # Sample up to 10 prose-dense passages for the generator prompt.
    prose_passages = [p for p in passages if prose_density(_passage_text(p)) >= _PROSE_DENSITY_THRESHOLD]
    sample = (prose_passages if prose_passages else passages)[:10]
    sample_texts = "\n\n".join(
        f"--- passage {i + 1} ---\n{_passage_text(p)}"
        for i, p in enumerate(sample)
    )

    system = (
        "You are a voice analyst. Identify ONLY what is DISTINCTIVE about THIS "
        "author's writing — signature phrases, recurring framings, characteristic "
        "rhetorical moves, idiosyncratic word choices. Do NOT output generic "
        "professional-writing advice: omit anything that would apply equally to any "
        "consulting report or press release (e.g. 'be clear', 'use data', "
        "'executive summary', 'professional tone'). If a line could appear in a "
        "generic style guide, delete it. Be terse and specific."
    )
    user_content = (
        f"These are real passages from {_cfg.FIRM_NAME}. "
        "Identify what is DISTINCTIVE about how THEY write:\n\n"
        f"{sample_texts}\n\n"
        "Return 5–8 terse bullet points, each naming a SPECIFIC distinctive habit, "
        "phrase, or framing you actually see in these passages (quote signature "
        "phrases where you can). No generic advice. No section headers — just the bullets."
    )

    raw = generator.generate(system, [{"role": "user", "content": user_content}])
    raw_clean = _strip_md_headers(raw)

    # Single set of section headers (no duplication): statistical LEXICON, the mined
    # SIGNATURE notes, then the strong hand-authored STANCE / STRUCTURE backbone.
    guide = (
        f"# {_cfg.FIRM_NAME} Voice Guide (Mined)\n\n"
        "## LEXICON\n\n"
        f"Distinctive terms: {lexicon_str}\n\n"
        "## SIGNATURE — distinctive habits (mined from corpus)\n\n"
        f"{raw_clean}\n\n"
        "## STANCE/RHETORIC\n\n"
        "Practitioner-to-practitioner register. Data-driven, evidence-forward, confident.\n"
        "Lead with the finding; no hedging. Plain English over jargon; short sentences.\n\n"
        "## STRUCTURE\n\n"
        "1. Open with the key insight (not background).\n"
        "2. Support with 2–3 concrete data points or examples.\n"
        "3. Close with the practical implication.\n"
    )
    return guide


# ---------------------------------------------------------------------------
# build_exemplar_pool
# ---------------------------------------------------------------------------

def build_exemplar_pool(passages: list, k: int = 40) -> list:
    """Build a pool of exemplar dicts from *passages*, preferring prose-dense entries.

    Filters out chart-noise / number-soup passages (``prose_density < 0.4``),
    deduplicates near-identical passages, ranks remaining entries by prose
    density (highest first), and returns up to *k* items.

    Parameters
    ----------
    passages:
        Source passages (EvidenceItem, str, or object with .text / .citation).
    k:
        Target pool size.  Default 40.  Returns at most min(k, filtered count).

    Returns
    -------
    list[dict]
        Each dict has keys ``"text"`` and ``"source_citation"``, matching the
        Exemplar dataclass fields expected by FirmVoice.
    """
    # 1. Extract (text, citation, density) for each passage.
    candidates = []
    for p in passages:
        raw = _passage_text(p)
        if not raw.strip():
            continue
        text = _clean_exemplar_text(raw)   # strip glued-on attribution/title prefixes first
        if not text.strip():
            continue
        citation = _passage_citation(p)
        density = prose_density(text)
        candidates.append((text, citation, density))

    # 2. Filter chart-noise / number-soup AND slide titles / name-role fragments.
    candidates = [
        (t, c, d) for t, c, d in candidates
        if d >= _PROSE_DENSITY_THRESHOLD and _is_quality_exemplar(t)
    ]

    # 3. Dedup near-duplicates — keep first occurrence per normalised 100-char prefix.
    seen_keys: set = set()
    deduped = []
    for text, citation, density in candidates:
        key = " ".join(text.lower().split())[:100]
        if key not in seen_keys:
            seen_keys.add(key)
            deduped.append((text, citation, density))

    # 4. Sort by exemplar quality (prose + sentence structure + substance), descending.
    deduped.sort(key=lambda tcd: _exemplar_quality_score(tcd[0]), reverse=True)

    # 5. Return up to k items.
    selected = deduped[:k]
    return [{"text": t, "source_citation": c} for t, c, _ in selected]


# ---------------------------------------------------------------------------
# voice_report  (public — inspects mined voice artefacts)
# ---------------------------------------------------------------------------

def voice_report(passages: list, generator) -> dict:
    """Return a summary of the mined voice for human inspection.

    Makes one generator call (via :func:`distill_style_guide`) and returns a
    lightweight dict suitable for printing or logging.  Does NOT write any
    files — use :func:`mine_voice` for that.

    Parameters
    ----------
    passages:
        Source passages (EvidenceItem, str, or any object with .text).
    generator:
        Object implementing the Generator protocol (.generate(system, messages)).

    Returns
    -------
    dict with keys:
        ``"lexicon"``        — list[str] of distinctive terms from mine_lexicon
        ``"exemplar_count"`` — int, number of items in the default-k pool
        ``"guide_preview"``  — str, first 500 chars of the distilled style guide
    """
    lexicon = mine_lexicon(passages)
    pool = build_exemplar_pool(passages)
    guide = distill_style_guide(passages, generator)
    return {
        "lexicon": lexicon,
        "exemplar_count": len(pool),
        "guide_preview": guide[:500],
    }


# ---------------------------------------------------------------------------
# mine_voice  (public entry point)
# ---------------------------------------------------------------------------

def mine_voice(
    base: Optional[str] = None,
    generator=None,
    passages: Optional[list] = None,
    voice_dir: Optional[str] = None,
) -> None:
    """Mine the CVC corpus for voice signals and write the voice artifacts.

    Writes:
      - ``<voice_dir>/firm_voice.md``  — lexicon fingerprint + style guide
      - ``<voice_dir>/exemplars.jsonl``        — >=20 exemplar entries

    Parameters
    ----------
    base:
        CVC library root directory.  Defaults to ``CVC_BASE`` config value.
        Ignored when *passages* is supplied.
    generator:
        Generator instance.  Defaults to ``make_generator()`` (reads
        ``CVC_LLM_BACKEND`` from env).
    passages:
        Pre-loaded passage list (EvidenceItem or str).  When provided the
        retriever is skipped — useful for tests that supply fixture passages.
    voice_dir:
        Directory to write artifacts into.  Defaults to ``cce/voice/`` next
        to this file (the canonical repo location).
    """
    from cce.llm import make_generator  # noqa: PLC0415

    if generator is None:
        generator = make_generator()

    if passages is None:
        passages = _load_passages(base or _cfg.BASE)

    pool = build_exemplar_pool(passages, k=max(20, len(passages)))
    guide = distill_style_guide(passages, generator)

    out_dir = voice_dir or _VOICE_DIR
    os.makedirs(out_dir, exist_ok=True)

    # Write firm_voice.md
    guide_path = os.path.join(out_dir, "firm_voice.md")
    with open(guide_path, "w", encoding="utf-8") as fh:
        fh.write(guide)

    # Write exemplars.jsonl
    exemplars_path = os.path.join(out_dir, "exemplars.jsonl")
    with open(exemplars_path, "w", encoding="utf-8") as fh:
        for entry in pool:
            json.dump(entry, fh, ensure_ascii=False)
            fh.write("\n")


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _passage_text(p) -> str:
    """Extract the text string from a passage of any supported type."""
    if isinstance(p, str):
        return p
    if isinstance(p, dict):
        return p.get("text", "")
    if hasattr(p, "text"):
        return p.text
    return str(p)


def _passage_citation(p) -> str:
    """Extract the source citation from a passage of any supported type."""
    if isinstance(p, EvidenceItem):
        return p.citation
    if isinstance(p, dict):
        return p.get("source_citation", "Corpus passage")
    if hasattr(p, "citation"):
        return p.citation
    return "Corpus passage"


def _load_passages(base: str) -> list:
    """Load a diverse sample of passages from the CVC library via CVCRetriever.

    Falls back to an empty list if the library is unavailable.
    """
    try:
        from cce.adapters.cvc_retriever import CVCRetriever  # noqa: PLC0415

        retriever = CVCRetriever(base=base)
        queries = [
            "corporate venture capital strategy",
            "portfolio construction deep tech",
            "CVC innovation investment thesis",
            "climate innovation strategic fit",
            "diligence practitioner operator founder",
        ]
        seen_keys: set = set()
        passages: list = []
        for q in queries:
            for item in retriever.retrieve(q, limit=8):
                key = (item.source_path, item.page_no)
                if key not in seen_keys:
                    seen_keys.add(key)
                    passages.append(item)
        return passages
    except Exception:
        return []
