#!/usr/bin/env python3
"""Task 3: Extract text corpus from all sources in manifest."""

import argparse
import csv
import os
import re

import fitz  # PyMuPDF


def make_slug(title: str) -> str:
    """Convert title to filesystem-safe slug (lowercase, non-alnum -> hyphen)."""
    slug = title.lower()
    slug = re.sub(r'[^a-z0-9]+', '-', slug)
    slug = slug.strip('-')
    return slug


def main():
    parser = argparse.ArgumentParser(
        description="Extract text corpus from manifest sources."
    )
    parser.add_argument(
        "--base",
        default="~/content-library",
        help="Base directory path",
    )
    args = parser.parse_args()

    base = os.path.expanduser(args.base)
    text_dir = os.path.join(base, "text")
    manifest_path = os.path.join(base, "manifest.csv")

    # Ensure text directory exists
    os.makedirs(text_dir, exist_ok=True)

    # Idempotent: remove stale .md files and ocr_needed.log
    for fname in os.listdir(text_dir):
        if fname.endswith(".md") or fname == "ocr_needed.log":
            os.remove(os.path.join(text_dir, fname))

    # Read manifest sorted by order
    with open(manifest_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = sorted(reader, key=lambda r: int(r["order"]))

    # Detect slug collisions across all rows
    slug_to_orders: dict[str, list[str]] = {}
    for row in rows:
        slug = make_slug(row["title"])
        slug_to_orders.setdefault(slug, []).append(row["order"])

    # Build (row, safe_name) pairs
    per_file: list[tuple[dict, str]] = []
    for row in rows:
        slug = make_slug(row["title"])
        if len(slug_to_orders[slug]) > 1:
            # Collision: append the order number to disambiguate
            safe_name = f"{slug}-{row['order']}"
        else:
            safe_name = slug
        per_file.append((row, safe_name))

    # Process each source
    ocr_needed_lines: list[str] = []
    combined_parts: list[str] = []

    for row, safe_name in per_file:
        source_path = row["source_path"]
        title = row["title"]
        section = row.get("section", "")
        subsection = row.get("subsection", "")
        year = row.get("year", "")
        pages = row.get("pages", "")

        # Build per-file markdown content
        header_lines = [
            "---",
            f"title: {title}",
            f"section: {section}",
            f"subsection: {subsection}",
            f"year: {year}",
            f"source_path: {source_path}",
            f"pages: {pages}",
            "---",
            "",
        ]
        page_lines: list[str] = []

        try:
            doc = fitz.open(source_path)
            for page_num, page in enumerate(doc, start=1):
                text = page.get_text()
                page_lines.append(f"## Page {page_num}")
                page_lines.append("")
                page_lines.append(text)
                page_lines.append("")
                # Check if OCR is needed (< 20 non-whitespace chars)
                non_ws = re.sub(r"\s", "", text)
                if len(non_ws) < 20:
                    ocr_needed_lines.append(f"{source_path} page {page_num}")
            doc.close()
        except Exception as exc:
            page_lines.append(f"[ERROR extracting text: {exc}]")
            page_lines.append("")

        md_content = "\n".join(header_lines + page_lines)

        # Write per-file .md
        md_path = os.path.join(text_dir, f"{safe_name}.md")
        with open(md_path, "w", encoding="utf-8") as f:
            f.write(md_content)

        # Accumulate for combined file
        combined_parts.append(f"--- FILE: {title} ---\n")
        combined_parts.append(md_content)
        combined_parts.append("\n\n")

    # Write corpus_combined.md
    combined_path = os.path.join(text_dir, "corpus_combined.md")
    with open(combined_path, "w", encoding="utf-8") as f:
        f.write("".join(combined_parts))

    # Write ocr_needed.log (always created, may be empty)
    ocr_log_path = os.path.join(text_dir, "ocr_needed.log")
    with open(ocr_log_path, "w", encoding="utf-8") as f:
        for line in ocr_needed_lines:
            f.write(line + "\n")

    combined_size = os.path.getsize(combined_path)
    print(f"Extracted text for {len(per_file)} files.")
    print(f"OCR needed: {len(ocr_needed_lines)} pages logged.")
    print(f"Combined corpus size: {combined_size:,} bytes.")


if __name__ == "__main__":
    main()
