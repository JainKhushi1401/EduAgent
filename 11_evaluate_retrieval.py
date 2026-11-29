"""
11_evaluate_retrieval.py  --  The week 2 deliverable: MEASURE retrieval quality.

Same idea as 05_reliability.py. A demo that works once proves little; a
score on questions whose answers we already know proves something.

For every question in the test set (data/eval/*.json) this script:
  1. runs SEMANTIC search (bge-large + ChromaDB) and KEYWORD search (BM25)
     over exactly the same chunks,
  2. records the rank at which the first relevant chunk appears
     (relevant = right page AND contains the known answer phrase),
  3. reports Hit@1, Hit@3, Hit@5 and MRR for both methods, per category,
  4. for the unanswerable questions, looks at how similar the best (wrong)
     chunk still is, and suggests a "nothing relevant found" threshold.

Retrieval quality caps everything built on top of it: if the right chunk is
not retrieved, the agent cannot answer correctly however good the LLM is.

Run with:
    python 11_evaluate_retrieval.py
    python 11_evaluate_retrieval.py --tests data\\eval\\prospectus_eval.json
    python 11_evaluate_retrieval.py --collection size500      (chunk-size experiment)
    python 11_evaluate_retrieval.py --no-instruction          (effect of the BGE query instruction)
    python 11_evaluate_retrieval.py --keyword-only            (BM25 only; runs without the
                                                              embedding model, from the chunks
                                                              saved by 07_chunk_text.py)
"""

import argparse
import csv
import json
import statistics
import time
from datetime import datetime
from pathlib import Path

from retrieval import config
from retrieval.chunker import pages_label
from retrieval.evaluation import (CATEGORIES, KS, best_threshold, first_relevant_rank, load_test_set,
                                  summarise)
from retrieval.keyword_search import BM25

TOP = max(KS)


def pct(hits, n):
    return f"{hits}/{n} ({100.0 * hits / n:.0f}%)" if n else "-"


def rank_text(rank):
    return str(rank) if rank else "-"


def load_chunks_from_json(source_pdf):
    path = config.CHUNKS_DIR / f"{Path(source_pdf).stem}.json"
    if not path.exists():
        raise SystemExit(f"{path} not found. Run 07_chunk_text.py (or 09_build_index.py) first.")
    return json.loads(path.read_text(encoding="utf-8"))["chunks"]


def main():
    parser = argparse.ArgumentParser(description="Measure retrieval quality on questions with known answers.")
    parser.add_argument("--tests", default=str(config.DEFAULT_EVAL), help="test-set JSON file")
    parser.add_argument("--collection", default=config.COLLECTION_NAME)
    parser.add_argument("--keyword-only", action="store_true", help="evaluate BM25 only")
    parser.add_argument("--no-instruction", action="store_true",
                        help="embed questions WITHOUT the BGE search instruction (an ablation)")
    args = parser.parse_args()

    test_set = load_test_set(args.tests)
    questions = test_set["questions"]
    answerable = [q for q in questions if q["category"] != "unanswerable"]
    unanswerable = [q for q in questions if q["category"] == "unanswerable"]
    print(f"Test set: {Path(args.tests).name} - {len(answerable)} answerable, "
          f"{len(unanswerable)} unanswerable questions about {test_set.get('document', '?')}")

    # ------------------------------------------------ the chunks both methods search
    retriever = None
    if args.keyword_only:
        chunks = load_chunks_from_json(test_set["document"])
        label = f"chunks from data/chunks ({len(chunks)})"
    else:
        from retrieval.retriever import Retriever
        retriever = Retriever(args.collection)
        if args.no_instruction:
            retriever.embedder.query_instruction = ""
        chunks = retriever.store.all_chunks()
        label = f"collection '{args.collection}' ({len(chunks)} chunks)"
    bm25 = BM25([c["text"] for c in chunks])
    print(f"Searching: {label}\n")

    # ------------------------------------------------ run every question
    rows = []
    query_ms = []
    for q in questions:
        keyword_hits = [chunks[i] for i, _ in bm25.search(q["question"], TOP)]
        row = {"id": q["id"], "category": q["category"], "question": q["question"],
               "keyword_rank": first_relevant_rank(keyword_hits, q)}
        if retriever:
            started = time.perf_counter()
            hits = retriever.search(q["question"], TOP)
            query_ms.append((time.perf_counter() - started) * 1000)
            row.update({"semantic_rank": first_relevant_rank(hits, q),
                        "top1_similarity": hits[0]["similarity"],
                        "top1_where": f"{pages_label(hits[0])} {hits[0]['section'][:40]}"})
        rows.append(row)

    # ------------------------------------------------ per-question table
    if retriever:
        print(f"{'ID':<4} {'Category':<12} {'Sem':>3} {'Kw':>3} {'Top-1 sim':>9}  Question")
        print(f"{'-' * 4} {'-' * 12} {'-' * 3} {'-' * 3} {'-' * 9}  {'-' * 50}")
    else:
        print(f"{'ID':<4} {'Category':<12} {'Kw':>3}  Question")
        print(f"{'-' * 4} {'-' * 12} {'-' * 3}  {'-' * 50}")
    for r in rows:
        if retriever:
            print(f"{r['id']:<4} {r['category']:<12} {rank_text(r['semantic_rank']):>3} "
                  f"{rank_text(r['keyword_rank']):>3} {r['top1_similarity']:>9.3f}  {r['question'][:62]}")
        else:
            print(f"{r['id']:<4} {r['category']:<12} {rank_text(r['keyword_rank']):>3}  {r['question'][:70]}")
    print("(" + ("Sem / " if retriever else "") + "Kw = rank of the first relevant chunk for "
          + ("semantic / " if retriever else "") + "keyword search; - = not in the top 5)")

    # ------------------------------------------------ summary
    methods = [("keyword", "Keyword (BM25)")] + ([("semantic", "Semantic (bge)")] if retriever else [])
    ans_rows = [r for r in rows if r["category"] != "unanswerable"]
    summary = {m: summarise([r[f"{m}_rank"] for r in ans_rows]) for m, _ in methods}
    by_category = {m: {c: summarise([r[f"{m}_rank"] for r in ans_rows if r["category"] == c])
                       for c in CATEGORIES[:-1]} for m, _ in methods}

    print()
    print("=" * 70)
    print(f"RETRIEVAL QUALITY on {len(ans_rows)} answerable questions")
    print("=" * 70)
    print(f"{'Metric':<10}" + "".join(f"{name:>22}" for _, name in methods))
    for k in KS:
        print(f"{'Hit@' + str(k):<10}" + "".join(f"{pct(summary[m][f'hit@{k}'], len(ans_rows)):>22}"
                                                  for m, _ in methods))
    print(f"{'MRR':<10}" + "".join(f"{summary[m]['mrr']:>22.3f}" for m, _ in methods))

    print("\nHit@3 by question type:")
    for c in CATEGORIES[:-1]:
        n = by_category[methods[0][0]][c]["n"]
        print(f"   {c:<12}" + "".join(f"{pct(by_category[m][c]['hit@3'], n):>22}" for m, _ in methods))

    # ------------------------------------------------ unanswerable questions -> threshold
    threshold = None
    if retriever and unanswerable:
        ans_sims = [r["top1_similarity"] for r in rows if r["category"] != "unanswerable"]
        una_sims = [r["top1_similarity"] for r in rows if r["category"] == "unanswerable"]
        threshold, n_correct = best_threshold(ans_sims, una_sims)
        print("\nBest-match similarity (can we tell when the documents do NOT cover a question?)")
        print(f"   answerable   : min {min(ans_sims):.3f}  median {statistics.median(ans_sims):.3f}  "
              f"max {max(ans_sims):.3f}")
        print(f"   unanswerable : min {min(una_sims):.3f}  median {statistics.median(una_sims):.3f}  "
              f"max {max(una_sims):.3f}")
        if n_correct <= len(ans_sims):          # no better than answering every question
            threshold = None
            print("   No threshold separates the two groups better than answering everything.")
            print("   Keep MIN_SIMILARITY = 0.0 and rely on the 'do not guess' instruction to the LLM.")
        else:
            print(f"   A threshold of {threshold} classifies {n_correct} of {len(rows)} questions correctly")
            print(f"   (answering everything would get {len(ans_sims)} of {len(rows)}).")
            print("   Only a hint from a small test set - check it on your own questions before using it.")

    # ------------------------------------------------ failures worth looking at
    if retriever:
        misses = [r for r in ans_rows if not r["semantic_rank"] or r["semantic_rank"] > 3]
        print(f"\nSemantic search missed the top 3 for {len(misses)} question(s):")
        for r in misses:
            print(f"   {r['id']} {r['question']}")
            print(f"        best match was {r['top1_where']} (similarity {r['top1_similarity']:.3f})")
        if not misses:
            print("   none")

    # ------------------------------------------------ numbers for the slides / report
    def line(label, value):
        print(f"{label:<44}: {value}")

    n = len(ans_rows)
    print()
    print("=" * 70)
    print("NUMBERS FOR THE SLIDES AND REPORT (fill the highlighted cells with these)")
    print("=" * 70)
    line("Test questions (answerable / unanswerable)", f"{n} / {len(unanswerable)}")
    for m, _ in methods:
        s = summary[m]
        tag = "Semantic" if m == "semantic" else "Keyword"
        line(f"{tag} Hit@1", pct(s["hit@1"], n))
        line(f"{tag} Hit@3", pct(s["hit@3"], n))
        line(f"{tag} Hit@5", pct(s["hit@5"], n))
        line(f"{tag} MRR", f"{s['mrr']:.2f}")
        cats = by_category[m]
        line(f"{tag} Hit@3 direct / paraphrase / table",
             ", ".join(f"{cats[c]['hit@3']}/{cats[c]['n']}" for c in CATEGORIES[:-1]))
    if retriever:
        ans_sims = [r["top1_similarity"] for r in ans_rows]
        una_sims = [r["top1_similarity"] for r in rows if r["category"] == "unanswerable"]
        line("Top-1 similarity, answerable (median)", f"{statistics.median(ans_sims):.2f}")
        if una_sims:
            line("Top-1 similarity, unanswerable (highest)", f"{max(una_sims):.2f}")
            line("Suggested MIN_SIMILARITY threshold", threshold if threshold is not None else "none (keep 0.0)")
        line("Average query time (embed + search)",
             f"{statistics.mean(query_ms):.0f} ms on {retriever.embedder.device}")

    # ------------------------------------------------ save
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    name = f"retrieval_eval_{'keyword' if args.keyword_only else args.collection}_{stamp}"
    settings = {"tests": Path(args.tests).name, "collection": args.collection,
                "keyword_only": args.keyword_only, "query_instruction": not args.no_instruction,
                "embed_model": retriever.embedder.model_name if retriever else None,
                "chunks": len(chunks), "top_k_evaluated": TOP}
    (config.RESULTS_DIR / f"{name}.json").write_text(json.dumps(
        {"settings": settings, "summary": summary, "by_category": by_category,
         "threshold": threshold, "rows": rows}, indent=2), encoding="utf-8")
    with open(config.RESULTS_DIR / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved results/{name}.json and .csv")


if __name__ == "__main__":
    main()
