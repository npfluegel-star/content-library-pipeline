#!/usr/bin/env python3
"""
Task 4 — build_db.py
Create/overwrite $BASE/db/library.db with an FTS5 virtual table `pages`.
Populate one row per page for all sources in manifest order.
Idempotent: drops and recreates the table on every run.
"""

import argparse
import csv
import os
import sqlite3

import fitz  # PyMuPDF


def build_db(base: str) -> int:
    manifest_path = os.path.join(base, "manifest.csv")
    db_dir = os.path.join(base, "db")
    db_path = os.path.join(db_dir, "library.db")

    os.makedirs(db_dir, exist_ok=True)

    # Remove existing db file so counts never double on rerun.
    if os.path.exists(db_path):
        os.remove(db_path)

    con = sqlite3.connect(db_path)
    cur = con.cursor()

    cur.execute("DROP TABLE IF EXISTS pages")
    cur.execute(
        "CREATE VIRTUAL TABLE pages USING fts5("
        "source_path, title, section, year, page_no, text"
        ")"
    )
    con.commit()

    rows = list(csv.DictReader(open(manifest_path, newline="", encoding="utf-8")))

    total = 0
    for row in rows:
        source_path = row["source_path"]
        title = row["title"]
        section = row["section"]
        year = row["year"]

        try:
            doc = fitz.open(source_path)
        except Exception as e:
            print(f"  WARNING: could not open {source_path}: {e}")
            continue

        for page_idx in range(doc.page_count):
            page = doc[page_idx]
            text = page.get_text()
            page_no = page_idx + 1  # 1-based
            cur.execute(
                "INSERT INTO pages(source_path, title, section, year, page_no, text) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (source_path, title, section, year, str(page_no), text),
            )
            total += 1

        doc.close()

    con.commit()
    con.close()

    print(f"Inserted {total} rows into {db_path}")
    return total


def main():
    parser = argparse.ArgumentParser(description="Build FTS5 SQLite database from PDF corpus.")
    parser.add_argument(
        "--base",
        default="~/content-library",
        help="Base content library directory",
    )
    args = parser.parse_args()
    build_db(os.path.expanduser(args.base))


if __name__ == "__main__":
    main()
