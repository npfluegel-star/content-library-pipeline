"""
build_jumbo.py — Task 2 of the CVC Content Library Pipeline.

Concatenates all source PDFs listed in manifest.csv into a single
Jumbo PDF with a nested bookmark outline (TOC).

Usage:
    python scripts/build_jumbo.py [--base PATH]
"""

import argparse
import csv
import os

import fitz  # PyMuPDF


def build_jumbo(base: str) -> None:
    manifest_path = os.path.join(base, "manifest.csv")
    out_dir = os.path.join(base, "jumbo")
    out_path = os.path.join(out_dir, "Content_Library_JUMBO.pdf")

    os.makedirs(out_dir, exist_ok=True)

    # Read and sort manifest by integer order
    with open(manifest_path, newline="", encoding="utf-8") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: int(r["order"]))

    # Concatenate PDFs and track starting page (0-based) for each file
    out = fitz.open()
    start_pages = []  # 0-based start page for each row in order

    for row in rows:
        src = row["source_path"]
        start_pages.append(out.page_count)
        src_doc = fitz.open(src)
        out.insert_pdf(src_doc)
        src_doc.close()

    # Build the TOC
    # Each entry: [level, title, page_1based]
    toc = []
    prev_section = None
    prev_subsection = None

    for i, row in enumerate(rows):
        section = row["section"].strip()
        subsection = row["subsection"].strip()
        title = row["title"].strip()
        page_1based = start_pages[i] + 1  # convert 0-based to 1-based

        # Determine the L1 section label
        section_label = section if section else "Sample Deck (root)"

        # Emit L1 when section changes
        if section_label != prev_section:
            toc.append([1, section_label, page_1based])
            prev_section = section_label
            prev_subsection = None  # reset subsection tracker on section change

        # Emit L2 for subsection when present and changed
        if subsection:
            if subsection != prev_subsection:
                toc.append([2, subsection, page_1based])
                prev_subsection = subsection
            # Title goes at level 3 when there is a subsection
            toc.append([3, title, page_1based])
        else:
            # No subsection: title goes at level 2
            toc.append([2, title, page_1based])

    out.set_toc(toc)

    # Save (overwrite cleanly)
    out.save(out_path, garbage=4, deflate=True)
    out.close()

    toc_count = len(toc)
    print(f"Saved: {out_path}")
    print(f"Total pages: {sum(int(r['pages']) for r in rows)}")
    print(f"TOC entries: {toc_count}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Jumbo PDF from manifest")
    parser.add_argument(
        "--base",
        default="~/content-library",
        help="Base directory (default: ~/content-library)",
    )
    args = parser.parse_args()
    build_jumbo(os.path.expanduser(args.base))


if __name__ == "__main__":
    main()
