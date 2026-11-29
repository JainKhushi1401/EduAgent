"""
14_build_course_db.py  --  PART 3, STEP 2: turn the course tables into a small database.

Reads the parsed document (data/parsed/<name>.json, written by 06 or 09) and
writes data/courses/<name>.json with one entry per course:

    code, title, credits, L:T:P, category, semester, specialisation baskets,
    prerequisites (if the document has them), and the PAGE each fact came from

plus the credit requirements per category and the specialisation rule. The
eligibility checker and degree-progress calculator (tools 4 and 5) only read
this file - they never guess.

It also prints a CONSISTENCY REPORT: places where the document contradicts
itself (the same course with two titles, two semesters, category credits that
do not add up to the stated total). Those are real findings to report.

The ECE prospectus has no prerequisite column. This script therefore creates
data/courses/<name>_prerequisites.csv (once) with one row per course. Fill
the "prerequisites" column from the department's course information, e.g.
    ECE302,ECE203,Department course list 2026
and the tools pick it up automatically. Rows left empty stay "not listed".

Run with:
    python 14_build_course_db.py                                   the sample handbook
    python 14_build_course_db.py data\\pdfs\\prospectus.pdf          our prospectus
"""

import argparse
import csv
import json
from pathlib import Path

from agent.course_db import build_course_db
from retrieval import config

COURSES_DIR = config.DATA_DIR / "courses"


def load_parsed(pdf):
    parsed = config.PARSED_DIR / f"{Path(pdf).stem}.json"
    if parsed.exists():
        return json.loads(parsed.read_text(encoding="utf-8"))
    from retrieval.pdf_parser import parse_pdf
    print(f"{parsed.name} not found - parsing {Path(pdf).name} first ...")
    return parse_pdf(pdf)


def main():
    parser = argparse.ArgumentParser(description="Build the course database from a parsed PDF.")
    parser.add_argument("pdf", nargs="?", default=str(config.DEFAULT_PDF))
    args = parser.parse_args()

    doc = load_parsed(args.pdf)
    db = build_course_db(doc)
    COURSES_DIR.mkdir(parents=True, exist_ok=True)
    out = COURSES_DIR / f"{Path(args.pdf).stem}.json"
    out.write_text(json.dumps(db, indent=2, ensure_ascii=False), encoding="utf-8")

    courses = db["courses"].values()
    print(f"Document: {db['document']}")
    print(f"Courses found: {len(db['courses'])}")
    by_cat = {}
    for c in courses:
        by_cat[c["category"] or "(no category)"] = by_cat.get(c["category"] or "(no category)", 0) + 1
    for cat, n in sorted(by_cat.items(), key=lambda x: -x[1]):
        print(f"   {cat:<30} {n}")
    with_pre = sum(1 for c in courses if c["prerequisites"] is not None)
    print(f"Courses with prerequisite information: {with_pre} of {len(db['courses'])}")
    if db["requirements"]:
        total = db["total_required"]
        print(f"Credit requirements ({len(db['requirements'])} categories, stated total "
              f"{total['credits'] if total else '?'}):")
        for r in db["requirements"]:
            print(f"   {r['name']:<45} {r['credits']:>4}   (p. {r['page']})")
    if db["baskets"]:
        print("Specialisation baskets:")
        for name, codes in db["baskets"].items():
            print(f"   {name:<45} {len(codes)} courses")
    if db["specialisation_rule"]:
        r = db["specialisation_rule"]
        print(f"Specialisation rule: at least {r['min_credits']} credits from one basket, up to "
              f"{r['max_misc_credits']} of them from '{r['misc_name']}' electives (p. {r['page']})")

    print("\nCONSISTENCY REPORT (the document contradicts itself here):")
    for w in db["warnings"]:
        print(f"   ! {w}")
    if not db["warnings"]:
        print("   nothing found")

    # a prerequisites sheet to fill in by hand, if the document has none
    sheet = COURSES_DIR / f"{Path(args.pdf).stem}_prerequisites.csv"
    if with_pre == 0 and not sheet.exists():
        with open(sheet, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["code", "title", "semester", "prerequisites", "source"])
            for c in courses:
                w.writerow([c["code"], c["title"], c["semester"] or "", "", ""])
        print(f"\nThe document lists no prerequisites. Created {sheet.relative_to(config.PROJECT_DIR)}:")
        print("   fill the 'prerequisites' column (e.g. ECE203 or 'ECE103, ECE203' or None) and 'source',")
        print("   then the eligibility checker uses it. No need to re-run this script.")
    print(f"\nSaved {out.relative_to(config.PROJECT_DIR)}")
    print("Next: python 15_try_course_tools.py")


if __name__ == "__main__":
    main()
