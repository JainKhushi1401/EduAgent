"""
19_evaluate_answers.py  --  PART 3, STEP 5: are the FINAL ANSWERS right?

11_ and 13_ measured retrieval: was the right passage found? This script
measures what a student actually sees. For every question of the test set it
asks the full agent (fresh conversation each time) and checks:

    facts     the answer contains every required fact (data/eval/<name>_answer_keys.json)
    page      the answer cites at least one page where the answer really is
    refusal   for the 5 questions the prospectus does not cover, the answer says so
              (and for the 29 it does cover, it does NOT wrongly refuse)

It also writes results/answers_<...>.csv with one row per question and empty
"human_correct" / "human_note" columns. Open it in Excel, read each answer and
fill those in: the automatic check is a string match and can be fooled, so the
number you report should be the one you checked by hand.

Run with (Ollama running; about 10-20 s per question):
    python 19_evaluate_answers.py --collection prospectus --tests data\\eval\\prospectus_eval.json
    python 19_evaluate_answers.py --collection prospectus --tests data\\eval\\prospectus_eval.json --mode semantic
          (the mid-sem retrieval under the same agent: shows what better retrieval is worth end to end)
"""

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

from agent.agent import EduAgent
from agent.scoring import facts_found, is_refusal
from retrieval import config
from retrieval.evaluation import load_test_set


def main():
    parser = argparse.ArgumentParser(description="End-to-end answer evaluation.")
    parser.add_argument("--collection", default="prospectus")
    parser.add_argument("--tests", default=str(config.EVAL_DIR / "prospectus_eval.json"))
    parser.add_argument("--keys", default=None, help="answer keys (default: <tests>_answer_keys.json)")
    parser.add_argument("--mode", default=config.RETRIEVAL_MODE, choices=config.RETRIEVAL_MODES)
    parser.add_argument("--only", default=None, help="comma-separated question ids, e.g. T03,P09")
    args = parser.parse_args()

    tests = load_test_set(args.tests)
    keys_path = Path(args.keys) if args.keys else Path(args.tests).with_name(
        Path(args.tests).stem.replace("_eval", "") + "_answer_keys.json")
    if not keys_path.exists():
        raise SystemExit(f"{keys_path} not found: write the answer keys for this test set first.")
    keys = json.loads(keys_path.read_text(encoding="utf-8"))["keys"]
    questions = tests["questions"]
    if args.only:
        wanted = {x.strip() for x in args.only.split(",")}
        questions = [q for q in questions if q["id"] in wanted]

    agent = EduAgent(args.collection, mode=args.mode)
    print(f"{len(questions)} questions, collection '{args.collection}', retrieval {args.mode}\n")

    rows = []
    for q in questions:
        agent.reset()
        turn = agent.ask(q["question"])
        answerable = q["category"] != "unanswerable"
        refused = is_refusal(turn.answer)
        row = {"id": q["id"], "category": q["category"], "question": q["question"],
               "expected": q.get("answer") or "(not in the document - should refuse)",
               "answer": turn.answer, "tools": ", ".join(turn.tools_used) or "none",
               "pages_cited": ", ".join(map(str, turn.cited_pages)), "seconds": round(turn.ms / 1000, 1)}
        if answerable:
            found, needed, missing = facts_found(turn.answer, keys.get(q["id"], []))
            row["facts_ok"] = found == needed and needed > 0
            row["page_ok"] = bool(set(turn.cited_pages) & set(q.get("pages") or []))
            row["wrong_refusal"] = refused and not row["facts_ok"]
            mark = "OK  " if row["facts_ok"] else "MISS"
            extra = f"missing {missing}" if missing else ""
        else:
            row["refused_ok"] = refused
            mark = "OK  " if refused else "MISS"
            extra = "" if refused else "should have said the prospectus does not cover this"
        row.update({"human_correct": "", "human_note": ""})
        rows.append(row)
        print(f"{mark} {q['id']:<4} {q['question'][:60]:<60} tools: {row['tools']}")
        print(f"      {turn.answer[:150].replace(chr(10), ' ')}")
        if extra:
            print(f"      ! {extra}")

    ans = [r for r in rows if "facts_ok" in r]
    una = [r for r in rows if "refused_ok" in r]

    def pct(k, xs):
        n = sum(1 for r in xs if r[k])
        return f"{n}/{len(xs)} ({100 * n / len(xs):.0f}%)" if xs else "-"

    print()
    print("=" * 70)
    print("NUMBERS FOR THE SLIDES AND REPORT (automatic check - confirm in the CSV)")
    print("=" * 70)
    print(f"Answerable: answer contains the facts         : {pct('facts_ok', ans)}")
    print(f"Answerable: cites a correct page              : {pct('page_ok', ans)}")
    print(f"Answerable: wrongly said 'not covered'        : {pct('wrong_refusal', ans)}")
    print(f"Unanswerable: correctly said 'not covered'    : {pct('refused_ok', una)}")
    for cat in ("direct", "table", "paraphrase"):
        sub = [r for r in ans if r["category"] == cat]
        if sub:
            print(f"   facts correct, {cat:<11}                 : {pct('facts_ok', sub)}")
    print(f"Average time per answer                       : {sum(r['seconds'] for r in rows) / len(rows):.1f} s")

    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    name = f"answers_{args.collection}_{args.mode.replace('+', '-')}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    fields = ["id", "category", "question", "expected", "answer", "tools", "pages_cited", "seconds",
              "facts_ok", "page_ok", "wrong_refusal", "refused_ok", "human_correct", "human_note"]
    with open(config.RESULTS_DIR / name, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"\nSaved results/{name} - open it, read each answer and fill 'human_correct' (yes/partly/no).")


if __name__ == "__main__":
    main()
