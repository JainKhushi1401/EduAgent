"""
21_analyse_feedback.py  --  PART 3, STEP 6: what did our classmates think?

The web app (20_web_app.py) appends every rating to data/feedback/ratings.jsonl.
This script turns those ratings into the numbers for the final report:

    how many answers were rated Correct / Partly correct / Wrong
    whether the cited page supported the answer
    average usefulness (1-5)
    the same, split by the tool the agent used (search, eligibility, progress, none)
    every answer rated Wrong, to read and explain

and it saves the classmates' QUESTIONS as the start of a BLIND TEST SET:
data/eval/blind_candidates.json. These questions were written by people who
never saw our chunks, so they are a fairer test than the ones we wrote. To use
them for retrieval scores, fill in "pages" and "evidence" for each (look the
answer up in the PDF), set "category", save as data/eval/blind_eval.json and run
    python 13_compare_retrieval.py --collection prospectus --tests data\\eval\\blind_eval.json

Run with:
    python 21_analyse_feedback.py
"""

import csv
import json
from collections import Counter, defaultdict

from retrieval import config

FEEDBACK = config.DATA_DIR / "feedback" / "ratings.jsonl"
ORDER = ["Correct", "Partly correct", "Wrong", "Don't know"]


def main():
    if not FEEDBACK.exists():
        raise SystemExit(f"{FEEDBACK} not found - collect ratings with 20_web_app.py first.")
    ratings = [json.loads(line) for line in FEEDBACK.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not ratings:
        raise SystemExit("No ratings yet.")

    raters = {r["rater"] for r in ratings}
    print(f"{len(ratings)} ratings from {len(raters)} raters "
          f"({ratings[0]['time'][:10]} to {ratings[-1]['time'][:10]})\n")

    def table(rows, title):
        n = len(rows)
        c = Counter(r["correct"] for r in rows)
        judged = [r for r in rows if r["correct"] != "Don't know"]
        good = sum(1 for r in judged if r["correct"] == "Correct")
        partly = sum(1 for r in judged if r["correct"] == "Partly correct")
        pages = [r for r in rows if r.get("page_supports") in ("Yes", "No")]
        page_yes = sum(1 for r in pages if r["page_supports"] == "Yes")
        useful = [r["usefulness"] for r in rows if r.get("usefulness")]
        print(f"{title} ({n} ratings)")
        print("   " + ", ".join(f"{k}: {c.get(k, 0)}" for k in ORDER))
        if judged:
            print(f"   correct {good}/{len(judged)} ({100 * good / len(judged):.0f}%), "
                  f"correct or partly {good + partly}/{len(judged)} ({100 * (good + partly) / len(judged):.0f}%)")
        if pages:
            print(f"   cited page supports the answer: {page_yes}/{len(pages)} ({100 * page_yes / len(pages):.0f}%)")
        if useful:
            print(f"   usefulness: {sum(useful) / len(useful):.1f} / 5")
        print()

    table(ratings, "ALL ANSWERS")
    by_tool = defaultdict(list)
    for r in ratings:
        tools = [c["name"] for c in r.get("tool_calls", [])] or ["no tool"]
        main_tool = next((t for t in ("check_eligibility", "degree_progress", "search_documents") if t in tools),
                         tools[0])
        by_tool[main_tool].append(r)
    for tool, rows in sorted(by_tool.items(), key=lambda x: -len(x[1])):
        table(rows, f"answers using {tool}")

    wrong = [r for r in ratings if r["correct"] == "Wrong"]
    print(f"ANSWERS RATED WRONG ({len(wrong)}) - read each and decide why: retrieval? tool choice? the model?")
    for r in wrong:
        tools = ", ".join(c["name"] for c in r.get("tool_calls", [])) or "none"
        print(f" - [{r['rater']}] {r['question']}\n     tools: {tools} | pages: {r.get('cited_pages')}\n"
              f"     answer: {r['answer'][:160]}" + (f"\n     comment: {r['comment']}" if r.get("comment") else ""))
    print()

    # ---- everything as a CSV for the report's appendix
    out = config.RESULTS_DIR / "feedback_summary.csv"
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["time", "rater", "question", "answer", "tools", "cited_pages", "correct", "page_supports",
                    "usefulness", "comment"])
        for r in ratings:
            w.writerow([r["time"], r["rater"], r["question"], r["answer"],
                        ", ".join(c["name"] for c in r.get("tool_calls", [])), r.get("cited_pages"),
                        r["correct"], r.get("page_supports"), r.get("usefulness"), r.get("comment")])
    print(f"Saved {out.relative_to(config.PROJECT_DIR)}")

    # ---- the blind test set, to be completed by hand
    seen, questions = set(), []
    for r in ratings:
        q = " ".join(r["question"].split())
        if q.lower() in seen:
            continue
        seen.add(q.lower())
        questions.append({"id": f"B{len(questions) + 1:02d}", "category": "?", "question": q,
                          "answer": "", "evidence": [], "pages": [],
                          "agent_answer": r["answer"][:300], "rated": r["correct"]})
    blind = config.EVAL_DIR / "blind_candidates.json"
    blind.write_text(json.dumps({
        "document": "prospectus.pdf",
        "description": "Questions written by classmates (blind). For each: set category (direct / table / "
                       "paraphrase / unanswerable), write the answer, copy a short evidence phrase from the PDF, "
                       "and the page(s). Delete agent_answer and rated, then save as blind_eval.json.",
        "questions": questions}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {blind.relative_to(config.PROJECT_DIR)} with {len(questions)} distinct questions "
          "- complete it by hand to make the blind test set.")


if __name__ == "__main__":
    main()
