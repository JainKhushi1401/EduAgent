"""
06_parse_pdf.py  --  STEP 1: What text do we actually get out of a PDF?

A PDF stores characters with positions, not paragraphs. This script rebuilds
the text page by page, keeping the page numbers, and saves it to
data/parsed/<name>.json so you can inspect it.

LOOK at the output before moving on. Every later step depends on this one:
if the text is wrong here, no embedding model can fix it. Check that
    - the number of pages matches what your PDF viewer shows
    - the running header/footer lines were removed
    - table rows read sensibly ("Day: Wednesday; 11:00-11:55: CS307 ...")
    - no page is flagged as scanned (those need OCR, which we do not do yet)

Run with:
    python 06_parse_pdf.py                              the sample handbook
    python 06_parse_pdf.py data\\pdfs\\prospectus.pdf     your own PDF
    python 06_parse_pdf.py --show 11                    print page 11 in full
"""

import argparse
import json
import time
from pathlib import Path

from retrieval import config
from retrieval.pdf_parser import parse_pdf


def main():
    parser = argparse.ArgumentParser(description="Parse a PDF into text, page by page.")
    parser.add_argument("pdf", nargs="?", default=str(config.DEFAULT_PDF), help="path to the PDF")
    parser.add_argument("--show", type=int, default=None, help="page number to print in full")
    args = parser.parse_args()

    pdf_path = Path(args.pdf)
    if not pdf_path.exists():
        raise SystemExit(f"File not found: {pdf_path}")

    print(f"Parsing {pdf_path.name} ...\n")
    started = time.perf_counter()
    doc = parse_pdf(pdf_path)
    seconds = time.perf_counter() - started

    # ---------------- per-page summary
    print(f"{'Page':>4}  {'Chars':>6}  {'Tables':>6}  Note")
    print(f"{'-' * 4}  {'-' * 6}  {'-' * 6}  {'-' * 40}")
    for page in doc["pages"]:
        print(f"{page['page']:>4}  {page['chars']:>6}  {page['tables']:>6}  {page['warning']}")

    total_chars = sum(p["chars"] for p in doc["pages"])
    n_tables = sum(p["tables"] for p in doc["pages"])
    flagged = [p["page"] for p in doc["pages"] if p["warning"]]
    print()
    print(f"Pages: {doc['n_pages']}   characters: {total_chars:,}   tables: {n_tables}   "
          f"time: {seconds:.1f} s")
    if flagged:
        print(f"WARNING - pages with (almost) no text: {flagged}. Scanned pages need OCR.")

    print("\nRemoved as running header/footer (repeated on most pages):")
    for line in doc["removed_lines"] or ["(none found)"]:
        print("   ", line)

    # ---------------- show one page in full
    show = args.show
    if show is None:   # default: the first page that has a table, so you can check table handling
        show = next((p["page"] for p in doc["pages"] if p["tables"]), 1)
    page = next((p for p in doc["pages"] if p["page"] == show), None)
    if page is None:
        raise SystemExit(f"There is no page {show}.")
    print()
    print("=" * 70)
    print(f"PAGE {show} AS THE REST OF THE PIPELINE WILL SEE IT")
    print("=" * 70)
    print(page["text"] or "(empty)")
    print("=" * 70)

    # ---------------- save
    config.PARSED_DIR.mkdir(parents=True, exist_ok=True)
    out = config.PARSED_DIR / f"{pdf_path.stem}.json"
    out.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved to {out.relative_to(config.PROJECT_DIR)}")
    print("Next: python 07_chunk_text.py" + (f" {args.pdf}" if args.pdf != str(config.DEFAULT_PDF) else ""))


if __name__ == "__main__":
    main()
