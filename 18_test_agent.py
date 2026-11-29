"""
18_test_agent.py  --  PART 3, STEP 3: does the finished agent pick the right tool,
and do follow-up questions work?

The week-1 measurement (05_reliability.py), repeated for five tools, plus a new
one for conversations:

  TOOL CHOICE   single questions in a fresh conversation: was an acceptable
                tool called? ("none" = the model should answer by itself)
  ANSWERS       does the answer contain the required facts / refuse when the
                document does not cover the question?
  FOLLOW-UPS    multi-turn conversations: does turn 2 ("and how many credits
                is it?") get the right answer using turn 1?

Cases: data/eval/agent_tests.json. Every case is a full model call, so this
takes a few minutes. Run each collection you have built.

Run with (Ollama running):
    python 18_test_agent.py --collection prospectus
    python 18_test_agent.py --collection handbook
    python 18_test_agent.py --collection prospectus --repeat 3     (models vary run to run)
"""

import argparse
import json
from datetime import datetime

from agent.agent import EduAgent
from agent.scoring import facts_found, is_refusal
from retrieval import config


def check_turn(turn, case):
    """Returns (tool_ok or None, answer_ok or None, notes)."""
    notes = []
    tool_ok = None
    if "expect_tool" in case:
        used = turn.tools_used or ["none"]
        tool_ok = any(t in case["expect_tool"] for t in used)
        if not tool_ok:
            notes.append(f"used {used}, expected one of {case['expect_tool']}")
    answer_ok = None
    if case.get("refuse"):
        answer_ok = is_refusal(turn.answer)
        if not answer_ok:
            notes.append("should have said the documents do not cover this")
    elif case.get("must_contain"):
        found, needed, missing = facts_found(turn.answer, case["must_contain"])
        answer_ok = found == needed
        if not answer_ok:
            notes.append(f"answer lacks {missing}")
    return tool_ok, answer_ok, notes


def main():
    parser = argparse.ArgumentParser(description="Tool choice, answers and follow-ups of the finished agent.")
    parser.add_argument("--collection", default="prospectus")
    parser.add_argument("--tests", default=str(config.EVAL_DIR / "agent_tests.json"))
    parser.add_argument("--mode", default=config.RETRIEVAL_MODE, choices=config.RETRIEVAL_MODES)
    parser.add_argument("--repeat", type=int, default=1, help="run everything N times")
    args = parser.parse_args()

    all_tests = json.loads(open(args.tests, encoding="utf-8").read())
    key = "handbook" if "handbook" in args.collection else "prospectus"
    tests = all_tests[key]
    agent = EduAgent(args.collection, mode=args.mode)
    print(f"Collection '{args.collection}', retrieval {args.mode}, model {config.LLM_MODEL}, tests '{key}'\n")

    tool_score, answer_score, convo_score = [], [], []
    log = []
    for run in range(args.repeat):
        if args.repeat > 1:
            print(f"--- run {run + 1} of {args.repeat} ---")
        print("SINGLE QUESTIONS")
        for case in tests["single"]:
            agent.reset()
            turn = agent.ask(case["q"])
            tool_ok, answer_ok, notes = check_turn(turn, case)
            if tool_ok is not None:
                tool_score.append(tool_ok)
            if answer_ok is not None:
                answer_score.append(answer_ok)
            mark = "PASS" if (tool_ok is not False and answer_ok is not False) else "FAIL"
            print(f"  {mark}  {case['q'][:64]:<64}  tools: {', '.join(turn.tools_used) or 'none'}")
            for n in notes:
                print(f"        - {n}")
            log.append({"run": run + 1, "type": "single", **case, **turn.as_dict(),
                        "tool_ok": tool_ok, "answer_ok": answer_ok})

        print("\nCONVERSATIONS (follow-up questions)")
        for convo in tests["conversations"]:
            agent.reset()
            ok_all = True
            print(f"  [{convo['name']}]")
            for case in convo["turns"]:
                turn = agent.ask(case["q"])
                tool_ok, answer_ok, notes = check_turn(turn, case)
                ok = tool_ok is not False and answer_ok is not False
                ok_all = ok_all and ok
                tools = ", ".join(turn.tools_used) or "none"
                print(f"    {'ok ' if ok else 'BAD'}  You: {case['q'][:56]:<56}  tools: {tools}")
                print(f"         EduAgent: {turn.answer[:110].replace(chr(10), ' ')}")
                for n in notes:
                    print(f"         - {n}")
                log.append({"run": run + 1, "type": "conversation", "conversation": convo["name"], **case,
                            **turn.as_dict(), "tool_ok": tool_ok, "answer_ok": answer_ok})
            convo_score.append(ok_all)
        print()

    def pct(xs):
        return f"{sum(xs)}/{len(xs)} ({100 * sum(xs) / len(xs):.0f}%)" if xs else "-"

    print("=" * 70)
    print("NUMBERS FOR THE SLIDES AND REPORT")
    print("=" * 70)
    print(f"Right tool chosen (single questions)     : {pct(tool_score)}")
    print(f"Answer contains the facts / refuses      : {pct(answer_score)}")
    print(f"Conversations fully correct (follow-ups) : {pct(convo_score)}")

    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    name = f"agent_test_{args.collection}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    (config.RESULTS_DIR / name).write_text(json.dumps(log, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nEvery answer saved in results/{name}")


if __name__ == "__main__":
    main()
