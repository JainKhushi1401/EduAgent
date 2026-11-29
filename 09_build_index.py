"""
09_build_index.py  --  STEPS 1 to 4 together: PDF -> chunks -> vectors -> ChromaDB.

This is the "store the data as vectors in a database" step. It runs the
parser (06) and chunker (07), embeds every chunk with bge-large-en-v1.5 (08),
and saves chunks + vectors + page numbers in a ChromaDB collection on disk
(the chroma_db folder). Run it once per document; the agent then only reads.

Re-running it for the same PDF first deletes that PDF's old chunks, so you
never end up with duplicates or stale chunks.

Run with:
    python 09_build_index.py                            the sample handbook
    python 09_build_index.py data\\pdfs\\prospectus.pdf   one PDF
    python 09_build_index.py --all                      every PDF in data\\pdfs
    python 09_build_index.py --reset                    empty the collection first

Experiment (compare chunk sizes without touching the main index):
    python 09_build_index.py --collection size500 --size 500 --overlap 100
    python 11_evaluate_retrieval.py --collection size500

Part 3: chunks are now table-aware (config.TABLE_AWARE_CHUNKS). To keep the
mid-semester chunks for comparison, build a second collection:
    python 09_build_index.py data\\pdfs\\prospectus.pdf --collection prospectus_plain --plain-chunks
"""

import argparse
import json
import statistics
import time
from pathlib import Path

from retrieval import config
from retrieval.chunker import chunk_document, pages_label
from retrieval.embedder import Embedder
from retrieval.pdf_parser import parse_pdf
from retrieval.vector_store import VectorStore


def folder_size_mb(path):
    return sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file()) / 1e6


def index_pdf(pdf_path, embedder, store, size, overlap, table_aware=config.TABLE_AWARE_CHUNKS):
    """Parse, chunk, embed and store one PDF. Returns a dict of numbers for the summary."""
    print()
    print("=" * 70)
    print(f"INDEXING {pdf_path.name}")
    print("=" * 70)

    # STEP 1 - parse
    t0 = time.perf_counter()
    doc = parse_pdf(pdf_path)
    t_parse = time.perf_counter() - t0
    flagged = [p["page"] for p in doc["pages"] if p["warning"]]
    print(f"1. Parsed {doc['n_pages']} pages in {t_parse:.1f} s"
          + (f"   WARNING: no text on pages {flagged} (scanned?)" if flagged else ""))

    # STEP 2 - chunk
    chunks = chunk_document(doc, size=size, overlap=overlap, table_aware=table_aware)
    if not chunks:
        print("   No text found - skipping this PDF.")
        return None
    print(f"2. Cut into {len(chunks)} chunks (size {size}, overlap {overlap})")

    # Check nothing is longer than the model can read (it would be silently cut off)
    tokens = [embedder.count_tokens(c["text"]) for c in chunks]
    too_long = [c["id"] for c, n in zip(chunks, tokens) if n > embedder.max_tokens]
    print(f"   Tokens per chunk: average {statistics.mean(tokens):.0f}, max {max(tokens)} "
          f"(model limit {embedder.max_tokens})")
    if too_long:
        print(f"   WARNING: {len(too_long)} chunks are longer than the model can read and will be "
              f"truncated: {too_long[:5]}. Use a smaller --size.")

    # STEP 3 - embed
    print(f"3. Embedding {len(chunks)} chunks on {embedder.device} ...")
    t0 = time.perf_counter()
    vectors = embedder.embed_passages([c["text"] for c in chunks])
    t_embed = time.perf_counter() - t0
    print(f"   Done in {t_embed:.1f} s ({len(chunks) / t_embed:.1f} chunks per second)")

    # STEP 4 - store
    t0 = time.perf_counter()
    store.delete_source(doc["source"])          # remove this PDF's old chunks, if any
    store.add(chunks, vectors, embed_model=embedder.model_name)
    t_store = time.perf_counter() - t0
    print(f"4. Stored in collection '{store.name}' in {t_store:.1f} s")

    # keep a copy of the chunks for inspection
    config.CHUNKS_DIR.mkdir(parents=True, exist_ok=True)
    (config.CHUNKS_DIR / f"{pdf_path.stem}.json").write_text(
        json.dumps({"source": doc["source"], "size": size, "overlap": overlap, "chunks": chunks},
                   indent=2, ensure_ascii=False), encoding="utf-8")

    return {"pdf": pdf_path.name, "pages": doc["n_pages"], "chunks": len(chunks),
            "avg_tokens": statistics.mean(tokens), "max_tokens": max(tokens),
            "parse_s": t_parse, "embed_s": t_embed, "store_s": t_store}


def main():
    parser = argparse.ArgumentParser(description="Build the vector index from PDFs.")
    parser.add_argument("pdf", nargs="?", default=str(config.DEFAULT_PDF))
    parser.add_argument("--all", action="store_true", help="index every PDF in data/pdfs")
    parser.add_argument("--reset", action="store_true", help="delete the collection first")
    parser.add_argument("--collection", default=config.COLLECTION_NAME)
    parser.add_argument("--size", type=int, default=config.CHUNK_SIZE)
    parser.add_argument("--overlap", type=int, default=config.CHUNK_OVERLAP)
    parser.add_argument("--plain-chunks", action="store_true",
                        help="the mid-semester chunking (no table-aware splitting), for comparison")
    parser.add_argument("--device", default=config.EMBED_DEVICE, help='"cpu" (default) or "cuda"')
    parser.add_argument("--test-question", default="What is the minimum attendance required to write "
                        "the end-semester exam?", help="question for the smoke test at the end")
    args = parser.parse_args()
    if args.overlap >= args.size:
        raise SystemExit("--overlap must be smaller than --size")

    pdfs = sorted(config.PDF_DIR.glob("*.pdf")) if args.all else [Path(args.pdf)]
    missing = [str(p) for p in pdfs if not p.exists()]
    if not pdfs or missing:
        raise SystemExit(f"PDF not found: {missing or config.PDF_DIR}")

    store = VectorStore(args.collection)
    if args.reset:
        store.reset()
        print(f"Collection '{args.collection}' emptied.")

    built_with = store.indexed_model()           # check BEFORE spending time loading the model
    if built_with and built_with != config.EMBED_MODEL:
        raise SystemExit(f"Collection '{args.collection}' holds vectors from {built_with}; config.EMBED_MODEL "
                         f"is now {config.EMBED_MODEL}.\nVectors from different models cannot be mixed. "
                         "Re-run with --reset, or use a new --collection name.")

    embedder = Embedder(device=args.device)

    started = time.perf_counter()
    results = [index_pdf(p, embedder, store, args.size, args.overlap, not args.plain_chunks) for p in pdfs]
    results = [r for r in results if r]
    total = time.perf_counter() - started
    if not results:
        raise SystemExit("Nothing was indexed.")

    # ---------------- summary: these are numbers worth writing down
    print()
    print("=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"Embedding model:        {embedder.model_name} ({embedder.dimension} numbers per vector)")
    print(f"Device:                 {embedder.device}")
    for r in results:
        print(f"{r['pdf']:<24}{r['pages']} pages -> {r['chunks']} chunks "
              f"(avg {r['avg_tokens']:.0f} tokens, max {r['max_tokens']})")
    embed_s = sum(r["embed_s"] for r in results)
    n_chunks = sum(r["chunks"] for r in results)
    print(f"Embedding time:         {embed_s:.1f} s for {n_chunks} chunks "
          f"({n_chunks / embed_s:.1f} chunks/s)")
    print(f"Total indexing time:    {total:.1f} s (plus {embedder.load_seconds:.1f} s to load the model)")
    print(f"Chunks in collection:   {store.count()}  ('{store.name}')")
    print(f"Database on disk:       {config.CHROMA_DIR.name}/  ({folder_size_mb(config.CHROMA_DIR):.1f} MB)")

    # ---------------- smoke test: does a query come back with a sensible chunk?
    question = args.test_question
    hit = store.search(embedder.embed_query(question), k=1)[0]
    print()
    print(f"Smoke test: \"{question}\"")
    print(f"   best match: {hit['source']}, {pages_label(hit)}, similarity {hit['similarity']:.3f}")
    print(f"   {hit['text'][:160].replace(chr(10), ' ')}...")
    print("\nNext: python 10_search.py")


if __name__ == "__main__":
    main()
