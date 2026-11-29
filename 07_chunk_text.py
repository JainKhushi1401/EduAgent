"""
07_chunk_text.py  --  STEP 2: Cut the pages into overlapping chunks.

We cannot embed a whole prospectus as one vector (the model reads at most
512 tokens), and we cannot give the LLM a whole prospectus either (8,192-token
context). So the text is cut into chunks of at most CHUNK_SIZE characters,
each tagged with the page(s) it came from and the section heading it sits under.
Neighbouring chunks share CHUNK_OVERLAP characters so an answer that falls on a
boundary is still whole in one of them.

This script shows the chunks, marks the overlap between two neighbours, and
saves everything to data/chunks/<name>.json.

Run with:
    python 07_chunk_text.py                               the sample handbook
    python 07_chunk_text.py data\\pdfs\\prospectus.pdf
    python 07_chunk_text.py --size 500 --overlap 100      try other settings
"""

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path

from retrieval import config
from retrieval.chunker import chunk_document, join_pages, pages_label
from retrieval.pdf_parser import parse_pdf


def load_or_parse(pdf_path):
    """Use the output of 06_parse_pdf.py if it exists, otherwise parse now."""
    parsed = config.PARSED_DIR / f"{pdf_path.stem}.json"
    if parsed.exists():
        print(f"Using {parsed.relative_to(config.PROJECT_DIR)} (from 06_parse_pdf.py)")
        return json.loads(parsed.read_text(encoding="utf-8"))
    print(f"Parsing {pdf_path.name} ...")
    return parse_pdf(pdf_path)


def main():
    parser = argparse.ArgumentParser(description="Split a parsed PDF into overlapping chunks.")
    parser.add_argument("pdf", nargs="?", default=str(config.DEFAULT_PDF))
    parser.add_argument("--size", type=int, default=config.CHUNK_SIZE, help="max characters per chunk")
    parser.add_argument("--overlap", type=int, default=config.CHUNK_OVERLAP, help="characters shared by neighbours")
    parser.add_argument("--plain-chunks", action="store_true",
                        help="the mid-semester chunking (no table-aware splitting)")
    args = parser.parse_args()
    if args.overlap >= args.size:
        raise SystemExit("--overlap must be smaller than --size")

    pdf_path = Path(args.pdf)
    if not pdf_path.exists():
        raise SystemExit(f"File not found: {pdf_path}")

    doc = load_or_parse(pdf_path)
    chunks = chunk_document(doc, size=args.size, overlap=args.overlap, table_aware=not args.plain_chunks)
    if not chunks:
        raise SystemExit("No chunks produced - is the PDF scanned? Check 06_parse_pdf.py output.")

    # ---------------- statistics
    lengths = [len(c["text"]) for c in chunks]
    per_page = Counter(p for c in chunks for p in range(c["page_start"], c["page_end"] + 1))
    crossing = sum(1 for c in chunks if c["page_end"] != c["page_start"])
    print()
    print(f"Settings: size={args.size} characters, overlap={args.overlap} characters")
    print(f"Chunks: {len(chunks)}   from {doc['n_pages']} pages   "
          f"(sections found: {len({c['section'] for c in chunks})})")
    print(f"Length in characters: min {min(lengths)}, average {statistics.mean(lengths):.0f}, max {max(lengths)}")
    print(f"Chunks per page: max {max(per_page.values())}   chunks spanning two pages: {crossing}")
    print(f"Rough size in tokens (~4 characters per token): average {statistics.mean(lengths) / 4:.0f}, "
          f"max {max(lengths) / 4:.0f}   (limit of the embedding model: 512)")

    # ---------------- list them
    print()
    print(f"{'Chunk':<22} {'Pages':<9} {'Chars':>5}  Section")
    for c in chunks:
        print(f"{c['id']:<22} {pages_label(c):<9} {len(c['text']):>5}  {c['section'][:60]}")

    # ---------------- show the overlap between two neighbours in the same section
    full_text, _, _ = join_pages(doc)
    pair = next(((a, b) for a, b in zip(chunks, chunks[1:])
                 if a["section"] == b["section"] and b["start"] < a["end"]), None)
    print()
    if pair:
        a, b = pair
        shared = full_text[b["start"]:a["end"]]            # text that is in both chunks
        before = a["text"][:-len(shared)]                  # the rest of chunk a
        at = b["text"].find(shared)
        after = b["text"][at + len(shared):]               # the rest of chunk b
        print("=" * 70)
        print(f"OVERLAP between {a['id']} and {b['id']}  (shared text in [[ ]])")
        print("=" * 70)
        print(f"END OF {a['id']}:")
        print(f"...{before[-150:]}[[{shared}]]")
        print("-" * 70)
        print(f"START OF {b['id']}:")
        print(f"{b['text'][:at]}[[{shared}]]{after[:150]}...")
        print("=" * 70)
        print(f"{len(shared)} characters are in both chunks.")
    else:
        print("No two neighbouring chunks overlap: every section fits in one chunk at this size.")

    # ---------------- save
    config.CHUNKS_DIR.mkdir(parents=True, exist_ok=True)
    out = config.CHUNKS_DIR / f"{pdf_path.stem}.json"
    out.write_text(json.dumps({"source": doc["source"], "size": args.size, "overlap": args.overlap,
                               "chunks": chunks}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved to {out.relative_to(config.PROJECT_DIR)}")
    print("Next: python 08_what_is_an_embedding.py")


if __name__ == "__main__":
    main()
