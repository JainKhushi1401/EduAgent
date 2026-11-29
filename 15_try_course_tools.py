"""
15_try_course_tools.py  --  PART 3, STEP 2: see exactly what tools 4 and 5 return.

Before the agent uses a tool, look at its output yourself: this text is what
the model will read. (Week 1 lesson: test each tool on its own first.)

Run with:
    python 15_try_course_tools.py                     examples on the prospectus
    python 15_try_course_tools.py --db sample_handbook examples on the sample handbook
    python 15_try_course_tools.py --eligible ECE302 --done ECE203 ECE103
    python 15_try_course_tools.py --progress --done ECE101 MAT103 PHY101 --ccc 3
"""

import argparse

from agent.course_db import check_eligibility, degree_progress, eligibility_text, load_course_db, progress_text
from retrieval import config


def main():
    parser = argparse.ArgumentParser(description="Try the eligibility and degree-progress tools without the LLM.")
    parser.add_argument("--db", default="prospectus", help="prospectus or sample_handbook")
    parser.add_argument("--eligible", help="course code or title to check")
    parser.add_argument("--done", nargs="*", default=[], help="completed course codes")
    parser.add_argument("--semester", type=int, help="the student's current semester")
    parser.add_argument("--progress", action="store_true", help="show degree progress for --done")
    parser.add_argument("--ccc", type=int, default=0, help="CCC credits completed")
    parser.add_argument("--uwe", type=int, default=0, help="UWE credits completed")
    args = parser.parse_args()

    path = config.DATA_DIR / "courses" / f"{args.db}.json"
    if not path.exists():
        raise SystemExit(f"{path} not found. Run first:  python 14_build_course_db.py data\\pdfs\\{args.db}.pdf")
    db = load_course_db(path)

    if args.eligible or args.progress:
        if args.eligible:
            print(eligibility_text(check_eligibility(db, args.eligible, args.done, args.semester)))
        if args.progress:
            print(progress_text(degree_progress(db, args.done, args.ccc, args.uwe)))
        return

    if args.db == "sample_handbook":
        examples = [("CS301", ["CS201", "CS203"]), ("Computer Vision", ["CS305"]), ("CS391", ["CS201", "CS202"])]
        progress = (["CS201", "CS203", "CS205", "CS207", "MA201", "HS201"], 0, 0)
    else:
        examples = [("ECE302", ["ECE203", "ECE103"]), ("Quantum Computing", ["ECE303"]), ("ECE999", [])]
        progress = (["ECE101", "CSD101", "MAT103", "PHY101", "MAT104", "PHY102", "ECE103", "ECE102",
                     "ECE357", "ECE360", "ECE367", "ECE355"], 6, 3)

    for course, done in examples:
        print("=" * 78)
        print(f"check_eligibility(course={course!r}, completed={done})")
        print("-" * 78)
        print(eligibility_text(check_eligibility(db, course, done)))
    print("=" * 78)
    print(f"degree_progress(completed={progress[0]}, ccc_credits={progress[1]}, uwe_credits={progress[2]})")
    print("-" * 78)
    print(progress_text(degree_progress(db, *progress)))


if __name__ == "__main__":
    main()
