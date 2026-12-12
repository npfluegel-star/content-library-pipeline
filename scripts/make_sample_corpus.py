#!/usr/bin/env python3
"""
make_sample_corpus.py — write a tiny SYNTHETIC content library so the pipeline runs end to end.

Every sentence below is made up for this repo. It mimics the shape of a firm's
published content (numbered section folders of PDFs) without containing any real
firm's writing.

    python scripts/make_sample_corpus.py --base ./sample-library
    make index BASE=./sample-library
"""
import argparse
import os

import fitz  # PyMuPDF

DOCS = {
    "01 Annual Reports/Annual Practitioner Survey 2025.pdf": [
        "Annual Practitioner Survey 2025. This synthetic report summarises answers from an "
        "imaginary panel of corporate venture teams. Strategic value remains the most cited "
        "reason for a corporate parent to fund a venture program.",
        "Runway shapes behaviour more than thesis does. A fund with a three-year commitment "
        "invests like a tourist; a fund with a ten-year commitment invests like a resident. "
        "Respondents with longer commitments reported more follow-on investments.",
        "Independence versus access is the oldest tension in corporate venture capital. Too "
        "much independence and the fund drifts from the parent; too little and founders see "
        "it as a sales channel with a checkbook.",
    ],
    "01 Annual Reports/Annual Practitioner Survey 2024.pdf": [
        "Annual Practitioner Survey 2024. In this fictional edition, most programs reported a "
        "strategic mandate, a smaller share a hybrid mandate, and few a purely financial one.",
        "How to launch a CVC fund: secure a multi-year capital commitment, name an executive "
        "sponsor, and agree on how strategic value will be measured before the first deal.",
    ],
    "02 Playbooks/Mandate Design Primer.pdf": [
        "Mandate Design Primer. A strategic mandate buys patience, but patience is not the "
        "same as alignment. Funds that report to a named business-unit sponsor decide on "
        "follow-ons faster than funds that report only to finance.",
        "Portfolio construction in corporate venture differs from traditional venture in "
        "alignment and time horizon. Reserve capital for follow-ons in the companies the "
        "parent is actually piloting.",
    ],
    "03 Event Notes/Pilot Programs Field Notes 2025.pdf": [
        "Pilot Programs Field Notes. Two in three corporate pilots never convert to a "
        "commercial contract. The reason is rarely the technology; nobody inside the parent "
        "owns the outcome.",
        "Operating partners earn their keep in the second year. Early on, founders need "
        "capital and credibility; later they need doors opened and procurement unblocked.",
    ],
}


def write_pdf(path: str, pages: list[str]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    doc = fitz.open()
    for text in pages:
        page = doc.new_page()
        page.insert_textbox(fitz.Rect(54, 54, 558, 738), text, fontsize=11)
    doc.save(path)
    doc.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--base", default="./sample-library", help="Library root to create")
    args = ap.parse_args()
    base = os.path.abspath(os.path.expanduser(args.base))
    for rel, pages in DOCS.items():
        write_pdf(os.path.join(base, "00_source", rel), pages)
    print(f"Wrote {len(DOCS)} synthetic PDFs under {os.path.join(base, '00_source')}")


if __name__ == "__main__":
    main()
