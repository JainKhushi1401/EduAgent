"""
13_compare_retrieval.py  --  PART 3, STEP 1: measure every retrieval idea separately.

At mid-semester, 11_evaluate_retrieval.py compared two methods (keyword and
semantic). This script compares five, each adding ONE idea to the one before:

    keyword               BM25 only                                  (mid-sem baseline)
    semantic              bge-large + ChromaDB                       (mid-sem system)
    hybrid                both rankings merged with Reciprocal Rank Fusion
    hybrid+codes          ... plus course codes in the question matched exactly
    hybrid+codes+rerank   ... plus a cross-encoder re-ordering the candidates

Same questions, same chunks, same relevance rule (right page AND evidence
phrase), so any difference in the numbers comes from the method alone.

It also answers the question the mid-sem results left open: can we tell when
the prospectus does NOT cover a question? With the re-ranker, the best
passage's re-rank score is compared for answerable and unanswerable questions,
and a MIN_RERANK_SCORE threshold is suggested.

Run with (venv active, Ollama NOT needed):
    python 13_compare_retrieval.py --collection prospectus --tests data\\eval\\prospectus_eval.json
    python 13_compare_retrieval.py --collection handbook
    python 13_compare_retrieval.py --collection prospectus --tests data\\eval\\prospectus_eval.json \\
        --modes keyword,hybrid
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
from retrieval.evaluation import CATEGORIES, KS, best_threshold, first_relevant_rank, load_test_set, summarise
from retrieval.hybrid import HybridRetriever, best_score

TOP = max(KS)
SHORT = {"keyword": "Kw", "semantic": "Sem", "hybrid": "Hyb", "hybrid+codes": "+Code", "hybrid+codes+rerank": "+Rank"}


def pct(hits, n):
    return f"{hits}/{n} ({100.0 * hits / n:.0f}%)" if n else "-"


def main():
    parser = argparse.ArgumentParser(description="Compare retrieval methods on questions with known answers.")
    parser.add_argument("--tests", default=str(config.DEFAULT_EVAL), help="test-set JSON file")
    parser.add_argument("--collection", default=config.COLLECTION_NAME)
    parser.add_argument("--modes", default=",".join(config.RETRIEVAL_MODES),
                        help="comma-separated, from: " + ", ".join(config.RETRIEVAL_MODES))
    args = parser.parse_args()

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    for m in modes:
        if m not in config.RETRIEVAL_MODES:
            raise SystemExit(f"Unknown mode '{m}'. Choose from {config.RETRIEVAL_MODES}")

    test_set = load_test_set(args.tests)
    questions = test_set["questions"]
    answerable = [q for q in questions if q["category"] != "unanswerable"]
    unanswerable = [q for q in questions if q["category"] == "unanswerable"]
    print(f"Test set: {Path(args.tests).name} - {len(answerable)} answerable, {len(unanswerable)} unanswerable")
    print(f"Collection: '{args.collection}'   Methods: {', '.join(modes)}\n")

    # ------------------------------------------------ load each method once (sharing the models)
    retrievers = {}
    embedder = reranker = None
    for m in sorted(modes, key=lambda m: 0 if m.endswith("rerank") else 1):   # load the heaviest first
        r = HybridRetriever(args.collection, mode=m, embedder=embedder, reranker=reranker, verbose=embedder is None)
        embedder = embedder or r.embedder
        reranker = reranker or r.reranker
        retrievers[m] = r
    n_chunks = len(next(iter(retrievers.values())).chunks)
    print(f"\nSearching {n_chunks} chunks.\n")

    # ------------------------------------------------ run every question with every method
    rows = []
    times = {m: [] for m in modes}
    for q in questions:
        row = {"id": q["id"], "category": q["category"], "question": q["question"]}
        for m in modes:
            r = retrievers[m]
            started = time.perf_counter()
            hits = r.search(q["question"], TOP)
            times[m].append((time.perf_counter() - started) * 1000)
            row[f"{m}_rank"] = first_relevant_rank(hits, q)
            row[f"{m}_best"] = round(best_score(hits), 4)
            row[f"{m}_top1"] = f"{pages_label(hits[0])} {hits[0]['section'][:40]}" if hits else "-"
        rows.append(row)

    # ------------------------------------------------ per-question table
    head = f"{'ID':<4} {'Category':<12} " + " ".join(f"{SHORT[m]:>5}" for m in modes) + "  Question"
    print(head)
    print("-" * len(head))
    for r in rows:
        ranks = " ".join(f"{(str(r[f'{m}_rank']) if r[f'{m}_rank'] else '-'):>5}" for m in modes)
        print(f"{r['id']:<4} {r['category']:<12} {ranks}  {r['question'][:52]}")
    print("(numbers = rank of the first relevant chunk; - = not in the top 5)")

    # ------------------------------------------------ summary table
    ans_rows = [r for r in rows if r["category"] != "unanswerable"]
    n = len(ans_rows)
    summary = {m: summarise([r[f"{m}_rank"] for r in ans_rows]) for m in modes}
    by_cat = {m: {c: summarise([r[f"{m}_rank"] for r in ans_rows if r["category"] == c])
                  for c in CATEGORIES[:-1]} for m in modes}

    print()
    print("=" * 78)
    print(f"RETRIEVAL QUALITY on {n} answerable questions")
    print("=" * 78)
    width = 21
    print(f"{'':<22}" + "".join(f"{m:>{width}}" for m in modes))
    for k in KS:
        print(f"{'Hit@' + str(k):<22}" + "".join(f"{summary[m][f'hit@{k}']:>{width - 4}}/{n:<3}" for m in modes))
    print(f"{'MRR':<22}" + "".join(f"{summary[m]['mrr']:>{width}.2f}" for m in modes))
    for c in CATEGORIES[:-1]:
        nc = by_cat[modes[0]][c]["n"]
        if nc:
            print(f"{'Hit@3 ' + c:<22}" + "".join(f"{by_cat[m][c]['hit@3']:>{width - 4}}/{nc:<3}" for m in modes))
    print(f"{'Avg time per question':<22}" + "".join(f"{statistics.mean(times[m]):>{width - 3}.0f} ms" for m in modes))

    # ------------------------------------------------ can we detect "not covered"?
    final = modes[-1]
    threshold = None
    if unanswerable:
        ans = [r[f"{final}_best"] for r in ans_rows]
        una = [r[f"{final}_best"] for r in rows if r["category"] == "unanswerable"]
        kind = "re-rank score" if final.endswith("rerank") else "cosine similarity"
        print(f"\nCan '{final}' tell when the documents do NOT cover a question?  (best {kind})")
        print(f"   answerable   : min {min(ans):.3f}  median {statistics.median(ans):.3f}  max {max(ans):.3f}")
        print(f"   unanswerable : min {min(una):.3f}  median {statistics.median(una):.3f}  max {max(una):.3f}")
        threshold, n_correct = best_threshold(ans, una)
        if threshold is None or n_correct <= len(ans):
            threshold = None
            print("   No threshold beats 'answer everything'. Keep the threshold at 0.0 and rely on the prompt.")
        else:
            caught = sum(u < threshold for u in una)
            lost = sum(a < threshold for a in ans)
            setting = "MIN_RERANK_SCORE" if final.endswith("rerank") else "MIN_SIMILARITY"
            print(f"   Threshold {threshold}: catches {caught} of {len(una)} unanswerable questions and wrongly "
                  f"rejects {lost} of {len(ans)} answerable ones.")
            print(f"   To use it, set {setting} = {threshold} in retrieval/config.py")

    # ------------------------------------------------ what still fails
    print(f"\n'{final}' missed the top 3 for:")
    misses = [r for r in ans_rows if not r[f"{final}_rank"] or r[f"{final}_rank"] > 3]
    for r in misses:
        print(f"   {r['id']} {r['question']}\n        best match was {r[f'{final}_top1']}")
    if not misses:
        print("   none")

    # ------------------------------------------------ numbers for the slides / report
    print()
    print("=" * 78)
    print("NUMBERS FOR THE SLIDES AND REPORT")
    print("=" * 78)
    for m in modes:
        s = summary[m]
        cats = ", ".join(f"{by_cat[m][c]['hit@3']}/{by_cat[m][c]['n']}" for c in CATEGORIES[:-1])
        print(f"{m:<20}: Hit@1 {pct(s['hit@1'], n)}, Hit@3 {pct(s['hit@3'], n)}, "
              f"Hit@5 {pct(s['hit@5'], n)}, MRR {s['mrr']:.2f} | Hit@3 direct/paraphrase/table {cats} | "
              f"{statistics.mean(times[m]):.0f} ms")
    if unanswerable:
        print(f"{'suggested threshold':<20}: {threshold if threshold is not None else 'none (keep 0.0)'}")

    # ------------------------------------------------ save
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    name = f"compare_{args.collection}_{stamp}"
    (config.RESULTS_DIR / f"{name}.json").write_text(json.dumps(
        {"tests": Path(args.tests).name, "collection": args.collection, "modes": modes, "chunks": n_chunks,
         "summary": summary, "by_category": by_cat, "threshold": threshold,
         "avg_ms": {m: statistics.mean(times[m]) for m in modes}, "rows": rows}, indent=2), encoding="utf-8")
    with open(config.RESULTS_DIR / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved results/{name}.json and .csv")


if __name__ == "__main__":
    main()
