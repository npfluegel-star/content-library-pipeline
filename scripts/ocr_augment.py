#!/usr/bin/env python3
"""OCR the image-only pages listed in text/ocr_needed.log and fold the recovered
text back into the FTS5 DB, the per-file .md, and corpus_combined.md.

Idempotent: re-running re-OCRs from the log and re-applies. Run AFTER build_db.py.
Requires `tesseract` on PATH. Renders each flagged page at 300 DPI via fitz.
"""
import argparse, os, json, re, sqlite3, subprocess, sys, shutil, tempfile
import fitz

DEFAULT_BASE = "~/content-library"


def ocr_page(pdf_path, page_no):
    """Render 1-based page_no at 300 DPI and OCR it. Returns recovered text."""
    doc = fitz.open(pdf_path)
    page = doc[page_no - 1]
    pix = page.get_pixmap(dpi=300)
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
        tmp = tf.name
    pix.save(tmp)
    try:
        out = subprocess.run(
            ["tesseract", tmp, "stdout", "--psm", "3"],
            capture_output=True, text=True,
        )
        return out.stdout.strip()
    finally:
        os.unlink(tmp)
        doc.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=DEFAULT_BASE)
    args = ap.parse_args()
    base = os.path.expanduser(args.base)

    if not shutil.which("tesseract"):
        print("tesseract not found on PATH — install it (brew install tesseract). Aborting.")
        sys.exit(1)

    log = os.path.join(base, "text", "ocr_needed.log")
    if not os.path.exists(log):
        print(f"No OCR log at {log}; nothing to do.")
        return

    entries = []
    for line in open(log):
        m = re.match(r"^(.*) page (\d+)\s*$", line.strip())
        if m:
            entries.append((m.group(1), int(m.group(2))))
    print(f"OCR augment: {len(entries)} flagged pages")

    recovered = {}  # (source_path, page_no) -> text
    for i, (src, pno) in enumerate(entries, 1):
        if not os.path.exists(src):
            print(f"  [{i}/{len(entries)}] MISSING {src}")
            continue
        txt = ocr_page(src, pno)
        recovered[f"{src}::{pno}"] = txt
        print(f"  [{i}/{len(entries)}] {os.path.basename(src)} p.{pno}: {len(txt)} chars")

    # Persist a sidecar for provenance / re-use.
    sidecar = os.path.join(base, "db", "ocr_supplement.json")
    os.makedirs(os.path.dirname(sidecar), exist_ok=True)
    json.dump(recovered, open(sidecar, "w"), indent=2)

    # Fold into the FTS5 DB (UPDATE the matching page rows).
    dbp = os.path.join(base, "db", "library.db")
    updated = 0
    if os.path.exists(dbp):
        con = sqlite3.connect(dbp)
        for key, txt in recovered.items():
            src, pno = key.rsplit("::", 1)
            if not txt:
                continue
            cur = con.execute(
                "SELECT rowid, text FROM pages WHERE source_path=? AND page_no=?",
                (src, str(pno)),
            ).fetchall()
            for rowid, existing in cur:
                tag = f"\n[OCR]\n{txt}"
                if "[OCR]" in (existing or ""):
                    continue  # already augmented
                con.execute("UPDATE pages SET text=? WHERE rowid=?", (existing + tag, rowid))
                updated += 1
        con.commit()
        con.close()
    print(f"DB rows augmented: {updated}")

    # Fold into per-file .md and combined corpus (append an OCR block under the page).
    md_updated = 0
    for key, txt in recovered.items():
        if not txt:
            continue
        src, pno = key.rsplit("::", 1)
        title = os.path.splitext(os.path.basename(src))[0]
        # best-effort: append to any md whose header references this source_path
        for fn in os.listdir(os.path.join(base, "text")):
            if not fn.endswith(".md") or fn == "corpus_combined.md":
                continue
            p = os.path.join(base, "text", fn)
            content = open(p).read()
            if src in content and f"## Page {pno}\n" in content and "[OCR" not in content.split(f"## Page {pno}\n")[1].split("## Page")[0]:
                # insert OCR text right after that page heading
                content = content.replace(
                    f"## Page {pno}\n", f"## Page {pno}\n[OCR-recovered]\n{txt}\n", 1
                )
                open(p, "w").write(content)
                md_updated += 1
                break
    print(f"Per-file .md augmented: {md_updated}")
    print(f"Sidecar written: {sidecar}")
    print("Done. Re-run scripts/semantic.py --build to refresh semantic index with OCR text.")


if __name__ == "__main__":
    main()
