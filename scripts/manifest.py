#!/usr/bin/env python3
"""
manifest.py — Task 1 of the content-library pipeline

Walk $BASE/00_source for *.pdf and *.pptx.
Convert each *.pptx to PDF via LibreOffice headless (idempotent).
Write $BASE/manifest.csv with columns:
  order, section, subsection, title, year, source_path, pages, kind
"""

import argparse
import csv
import os
import re
import shutil
import subprocess
import sys

import fitz  # PyMuPDF

SOFFICE = os.environ.get("SOFFICE", shutil.which("soffice") or "/Applications/LibreOffice.app/Contents/MacOS/soffice")
COLUMNS = ["order", "section", "subsection", "title", "year", "source_path", "pages", "kind"]


def parse_args():
    parser = argparse.ArgumentParser(description="Build CVC library manifest.csv")
    parser.add_argument(
        "--base",
        default="~/content-library",
        help="Base content library directory",
    )
    return parser.parse_args()


def extract_year(name: str) -> str:
    """Return first 4-digit 19xx/20xx year found in name, else ''."""
    m = re.search(r"\b((?:19|20)\d{2})\b", name)
    return m.group(1) if m else ""


def get_section_subsection(pdf_path: str, sample_deck_dir: str) -> tuple[str, str]:
    """
    Derive (section, subsection) from the path relative to sample_deck_dir.

    section    = first folder component under sample_deck_dir (e.g. "01 Annual Reports")
    subsection = second folder component if present, else ""

    Files sitting directly in sample_deck_dir get section="" subsection="".
    """
    rel = os.path.relpath(pdf_path, sample_deck_dir)
    parts = rel.split(os.sep)
    # parts[-1] is the filename; parts[:-1] are directory components
    dirs = parts[:-1]
    if len(dirs) == 0:
        return "", ""
    section = dirs[0]
    subsection = dirs[1] if len(dirs) >= 2 else ""
    return section, subsection


def convert_pptx_to_pdf(pptx_path: str) -> str:
    """
    Convert a PPTX file to PDF using LibreOffice headless.
    Output PDF lands in the same directory as the PPTX.
    Skips conversion if the PDF already exists (idempotent).
    Returns the absolute path to the resulting PDF.
    """
    pdf_path = os.path.splitext(pptx_path)[0] + ".pdf"
    if os.path.exists(pdf_path):
        print(f"  [skip] PDF already exists: {pdf_path}", file=sys.stderr)
        return pdf_path

    out_dir = os.path.dirname(pptx_path)
    print(f"  [convert] {os.path.basename(pptx_path)} -> PDF ...", file=sys.stderr)
    result = subprocess.run(
        [SOFFICE, "--headless", "--convert-to", "pdf", "--outdir", out_dir, pptx_path],
        capture_output=True,
        text=True,
        timeout=120,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"LibreOffice conversion failed for {pptx_path}:\n"
            f"stdout: {result.stdout}\nstderr: {result.stderr}"
        )
    if not os.path.exists(pdf_path):
        raise RuntimeError(
            f"Expected converted PDF not found after LibreOffice run: {pdf_path}\n"
            f"stdout: {result.stdout}\nstderr: {result.stderr}"
        )
    return pdf_path


def main():
    args = parse_args()
    base = os.path.abspath(os.path.expanduser(args.base))
    source_dir = os.path.join(base, "00_source")
    sample_deck_dir = source_dir  # taxonomy root: numbered section folders live directly under 00_source
    manifest_path = os.path.join(base, "manifest.csv")

    if not os.path.isdir(source_dir):
        sys.exit(f"ERROR: source directory not found: {source_dir}")

    # ------------------------------------------------------------------
    # 1. Walk and collect *.pdf and *.pptx
    # ------------------------------------------------------------------
    pdfs: list[str] = []
    pptxs: list[str] = []
    for root, dirs, files in os.walk(source_dir):
        dirs.sort()  # deterministic traversal order
        for fname in sorted(files):
            fpath = os.path.join(root, fname)
            lower = fname.lower()
            if lower.endswith(".pdf"):
                pdfs.append(fpath)
            elif lower.endswith(".pptx"):
                pptxs.append(fpath)

    print(f"Found {len(pdfs)} PDF(s) and {len(pptxs)} PPTX(s) under {source_dir}",
          file=sys.stderr)

    # ------------------------------------------------------------------
    # 2. Convert each PPTX -> PDF (idempotent)
    # ------------------------------------------------------------------
    converted_pdf_paths: dict[str, str] = {}  # pptx_path -> pdf_path
    for pptx_path in pptxs:
        pdf_path = convert_pptx_to_pdf(pptx_path)
        converted_pdf_paths[pptx_path] = pdf_path

    # ------------------------------------------------------------------
    # 3. Build final source list
    #    • All original PDFs EXCEPT ones that are the output of a conversion
    #      (they would be duplicates on a second run where the PDF already existed)
    #    • Plus the converted PDFs (with kind="converted_pptx")
    # ------------------------------------------------------------------
    converted_outputs = set(converted_pdf_paths.values())

    sources: list[tuple[str, str]] = []
    for p in pdfs:
        if p not in converted_outputs:
            sources.append((p, "pdf"))
    for pptx_path, pdf_path in converted_pdf_paths.items():
        sources.append((pdf_path, "converted_pptx"))

    print(f"Total sources (PDFs + converted): {len(sources)}", file=sys.stderr)

    # ------------------------------------------------------------------
    # 4. Build manifest rows
    # ------------------------------------------------------------------
    rows: list[dict] = []
    for pdf_path, kind in sources:
        section, subsection = get_section_subsection(pdf_path, sample_deck_dir)
        fname = os.path.basename(pdf_path)
        title = os.path.splitext(fname)[0]
        year = extract_year(fname)

        try:
            doc = fitz.open(pdf_path)
            pages = doc.page_count
            doc.close()
        except Exception as exc:
            sys.exit(f"ERROR: could not open {pdf_path}: {exc}")

        if pages <= 0:
            print(f"  WARNING: pages=0 for {pdf_path}", file=sys.stderr)

        rows.append(
            {
                "section": section,
                "subsection": subsection,
                "title": title,
                "year": year,
                "source_path": pdf_path,
                "pages": pages,
                "kind": kind,
            }
        )

    # ------------------------------------------------------------------
    # 5. Sort: (section, subsection, title) — section starts with "01 ...",
    #    "02 ...", etc. so lexicographic sort equals numeric sort.
    #    Files with section="" (directly in 00_source) sort first.
    # ------------------------------------------------------------------
    rows.sort(key=lambda r: (r["section"], r["subsection"], r["title"]))

    # Assign sequential order integers
    for i, row in enumerate(rows, start=1):
        row["order"] = i

    # ------------------------------------------------------------------
    # 6. Write manifest.csv (overwrite, idempotent)
    # ------------------------------------------------------------------
    with open(manifest_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote manifest.csv: {len(rows)} rows -> {manifest_path}")


if __name__ == "__main__":
    main()
