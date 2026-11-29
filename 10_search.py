"""
10_search.py  --  STEP 5: Ask a question, get back the most relevant chunks.

This is "query the index by meaning". Your question is embedded with the same
model as the chunks, and ChromaDB returns the chunks whose vectors are closest.
Every result carries its PDF name and page numbers - that is what the agent
will cite.

Use --compare to see keyword (BM25) results for the same question next to the
semantic ones. Try a question phrased in your own words, e.g.
    "can I get extra attendance if I was sick?"
and see which method finds the condonation rule.

Run with:
    python 10_search.py                                    type questions (blank line quits)
    python 10_search.py "what is the fine for late library books?"
    python 10_search.py --compare                          semantic vs keyword side by side
    python 10_search.py --k 5
    python 10_search.py --mode hybrid+codes+rerank     (part 3: the improved search)
"""

import argparse
import textwrap

from retrieval import config
from retrieval.chunker import pages_label
from retrieval.keyword_search import BM25
from retrieval.retriever import Retriever


def show(title, hits, score_name):
    print(f"\n--- {title} ---")
    if not hits:
        print("   (nothing found)")
    for rank, hit in enumerate(hits, start=1):
        body = " ".join(hit["text"].split())
        print(f"{rank}. {score_name} {hit['score']:.3f} | {hit['source']}, {pages_label(hit)} | {hit['section'][:50]}")
        print(textwrap.indent(textwrap.fill(body[:320] + ("..." if len(body) > 320 else ""), 96), "     "))


def score_of(hit):
    for key, name in (("rerank_score", "rerank"), ("similarity", "similarity"), ("keyword_score", "bm25")):
        if hit.get(key) is not None:
            return hit[key], name
    return 0.0, "score"


def answer(question, retriever, k, bm25=None, chunks=None):
    if hasattr(retriever, "mode"):                       # part 3: HybridRetriever
        hits = retriever.search(question, k)
        print(f"\n--- {retriever.mode.upper()} - {retriever.last_query_ms:.0f} ms"
              + (f" - course codes found: {', '.join(retriever.last_trace['codes'])}"
                 if retriever.last_trace.get("codes") else "") + " ---")
        for rank, hit in enumerate(hits, start=1):
            value, name = score_of(hit)
            body = " ".join(hit["text"].split())
            print(f"{rank}. {name} {value:.3f} | {hit['source']}, {pages_label(hit)} | {hit['section'][:50]}")
            print(textwrap.indent(textwrap.fill(body[:320] + ("..." if len(body) > 320 else ""), 96), "     "))
        return
    hits = retriever.search(question, k)
    for h in hits:
        h["score"] = h["similarity"]
    show(f"SEMANTIC (bge) - {retriever.last_query_ms:.0f} ms", hits, "similarity")

    if bm25 is not None:
        keyword_hits = []
        for index, score in bm25.search(question, k):
            hit = dict(chunks[index])
            hit["score"] = score
            keyword_hits.append(hit)
        show("KEYWORD (BM25)", keyword_hits, "bm25 score")


def main():
    parser = argparse.ArgumentParser(description="Search the indexed documents by meaning.")
    parser.add_argument("question", nargs="?", help="ask one question and exit")
    parser.add_argument("--k", type=int, default=config.TOP_K, help="number of chunks to return")
    parser.add_argument("--compare", action="store_true", help="also show BM25 keyword results")
    parser.add_argument("--collection", default=config.COLLECTION_NAME)
    parser.add_argument("--mode", choices=config.RETRIEVAL_MODES, default=None,
                        help="part 3: use the improved search, e.g. hybrid+codes+rerank")
    args = parser.parse_args()

    if args.mode:
        from retrieval.hybrid import HybridRetriever
        retriever = HybridRetriever(args.collection, mode=args.mode)
        args.compare = False
    else:
        retriever = Retriever(args.collection)
    bm25 = chunks = None
    if args.compare:
        chunks = retriever.store.all_chunks()
        bm25 = BM25([c["text"] for c in chunks])
    print(f"Collection '{args.collection}': {retriever.store.count()} chunks")

    if args.question:
        answer(args.question, retriever, args.k, bm25, chunks)
        return

    print("Type a question and press Enter. A blank line quits.")
    while True:
        try:
            question = input("\nQuestion> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not question:
            break
        answer(question, retriever, args.k, bm25, chunks)


if __name__ == "__main__":
    main()
