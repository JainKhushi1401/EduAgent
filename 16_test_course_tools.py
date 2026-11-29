"""
16_test_course_tools.py  --  PART 3, STEP 2: are the two new tools RIGHT?

The same idea as 05_reliability.py and 11_evaluate_retrieval.py: run cases
whose correct answer we worked out by hand, and count. These tools are plain
code, so the target is 100% - any failure is a bug to fix before the model
ever sees the tool.

Cases: data/eval/course_tool_tests.json (each says which page it was checked against).
No Ollama and no embedding model needed; runs in a second.

Run with:
    python 16_test_course_tools.py
"""

import json

from agent.course_db import check_eligibility, degree_progress, load_course_db
from retrieval import config

TESTS = config.EVAL_DIR / "course_tool_tests.json"


def main():
    cases = json.loads(TESTS.read_text(encoding="utf-8"))
    dbs = {}

    def db(name):
        if name not in dbs:
            path = config.DATA_DIR / "courses" / f"{name}.json"
            if not path.exists():
                raise SystemExit(f"{path} not found. Run: python 14_build_course_db.py data\\pdfs\\{name}.pdf")
            dbs[name] = load_course_db(path)
        return dbs[name]

    passed = failed = 0

    print("ELIGIBILITY CHECKER (tool 4)")
    for c in cases["eligibility"]:
        r = check_eligibility(db(c["db"]), c["course"], c["completed"])
        problems = []
        if r["verdict"] != c["expect"]:
            problems.append(f"verdict {r['verdict']}, expected {c['expect']}")
        if "missing" in c and sorted(r.get("missing", [])) != sorted(c["missing"]):
            problems.append(f"missing {r.get('missing')}, expected {c['missing']}")
        if "expect_course" in c and not r["course"].startswith(c["expect_course"]):
            problems.append(f"found {r['course']}, expected {c['expect_course']}")
        ok = not problems
        passed, failed = passed + ok, failed + (not ok)
        print(f"  {'PASS' if ok else 'FAIL'}  {c['id']}  {c['course']:<26} -> {r['verdict']:<24} {c['why']}")
        for p in problems:
            print(f"          {p}")

    print("\nDEGREE-PROGRESS CALCULATOR (tool 5)")
    for c in cases["progress"]:
        r = degree_progress(db(c["db"]), c["completed"], c.get("ccc_credits", 0), c.get("uwe_credits", 0))
        rows = {row["key"]: row for row in r["rows"]}
        problems = []
        for key, (done, left) in c.get("expect", {}).items():
            row = rows.get(key)
            if not row or row["done"] != done or row["remaining"] != left:
                got = (row["done"], row["remaining"]) if row else None
                problems.append(f"{key}: got (done, left) = {got}, expected {(done, left)}")
        if "expect_total_done" in c and r["total_done"] != c["expect_total_done"]:
            problems.append(f"total done {r['total_done']}, expected {c['expect_total_done']}")
        specs = {s["name"]: s for s in r["specialisations"]}
        for name, (counted, left) in c.get("expect_specialisation", {}).items():
            s = specs.get(name)
            if not s or s["counted"] != counted or s["remaining"] != left:
                got = (s["counted"], s["remaining"]) if s else None
                problems.append(f"{name}: got (counted, left) = {got}, expected {(counted, left)}")
        ok = not problems
        passed, failed = passed + ok, failed + (not ok)
        print(f"  {'PASS' if ok else 'FAIL'}  {c['id']}  {len(c['completed'])} courses done  {c['why']}")
        for p in problems:
            print(f"          {p}")

    total = passed + failed
    print(f"\nRESULT: {passed}/{total} cases correct ({100 * passed / total:.0f}%)")
    if failed:
        print("Fix the failures before giving the tools to the agent.")


if __name__ == "__main__":
    main()
