"""
course_db.py  --  PART 3, STEP 2: the course tables as data, and two tools that COMPUTE.

Why not just let the model read the tables?
    "I have done ECE103 and ECE203, can I take ECE302?"  and
    "How many Major Elective credits do I still need?"
are lookups plus arithmetic over many table rows. A 7B model reading four
retrieved chunks will often miss a row or add wrongly, and it cannot know that
a row it never saw exists. Code that has ALL the rows does not make those
mistakes. So we split the work:

    our code   finds the courses, applies the rules, adds up the credits
    the model  decides when to call the tool, and explains the result in words

This file has three parts:
    1. build_course_db()   parsed prospectus pages -> one dictionary of courses,
                           credit requirements and specialisation baskets,
                           every fact remembering the page it came from
    2. check_eligibility() tool 4: "can I take course X?"
    3. degree_progress()   tool 5: credits done / still needed per category

It reads the table rows that the PDF parser already produced
("[caption] Key: value; Key: value; ..."), so it works for any document whose
course tables have a course-code column - the sample handbook as well as the
ECE prospectus.
"""

import csv
import difflib
import json
import re
from collections import defaultdict
from pathlib import Path

CODE = re.compile(r"\b([A-Z]{2,4})\s?(\d{3}[A-Z]?)\b")
SEMESTER_WORDS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5,
                  "sixth": 6, "seventh": 7, "eighth": 8}
ROW_PREFIX = re.compile(r"^\[([^\]]+)\]\s*")
# "Computer Vision (CS323, prerequisite CS305)" - a prerequisite written in a sentence
PROSE_PREREQ = re.compile(r"([A-Z][A-Za-z &/-]+?) \(([A-Z]{2,4}\d{3}), prerequisites? ([^)]+)\)")


# ======================================================================
# Small helpers
# ======================================================================

def norm_code(text):
    """'ece 302' / 'ECE-302' / 'ECE302' -> 'ECE302' (None if there is no code)."""
    if not text:
        return None
    m = CODE.search(str(text).upper().replace("-", " "))
    return (m.group(1) + m.group(2)) if m else None


def codes_in(text):
    return [a + b for a, b in CODE.findall(str(text).upper())]


def parse_row(line):
    """'[caption] A: 1; B: x' -> (caption, {'A': '1', 'B': 'x'}). Not a table row -> (caption, {})."""
    caption = ""
    m = ROW_PREFIX.match(line)
    if m:
        caption, line = m.group(1).strip(), line[m.end():]
    fields = {}
    for part in line.split("; "):
        if ": " in part:
            key, value = part.split(": ", 1)
            if len(key) <= 120:
                fields[key.strip()] = value.strip()
    return caption, fields


def to_int(text):
    m = re.search(r"\d+", str(text or ""))
    return int(m.group()) if m else None


def split_specialisations(text):
    """'1. A 2. B' -> ['A', 'B'];  'A' -> ['A']."""
    if not text:
        return []
    parts = re.split(r"\s*\d\.\s+", " " + text)
    return [p.strip() for p in parts if p.strip()]


def category_from_caption(caption):
    c = caption.lower()
    if "engineering science" in c:
        return "ES"
    if "basic science" in c:
        return "BS"
    if "major core" in c:
        return "Major Core"
    if "core common" in c or c.startswith("ccc"):
        return "CCC"
    return None


# ======================================================================
# 1. Building the database from the parsed document
# ======================================================================

def build_course_db(doc):
    """doc = the output of pdf_parser.parse_pdf (or data/parsed/<name>.json)."""
    courses = {}
    seen = defaultdict(list)        # code -> every (field, value, page) we saw, for consistency checks
    requirements, baskets = [], defaultdict(set)
    total_required = None
    semester_heading = None
    warnings = []
    prose = []
    column_specs = defaultdict(set)     # specialisations named in the electives table, per course

    def add(code, page, **facts):
        course = courses.setdefault(code, {"code": code, "title": None, "credits": None, "ltp": None,
                                           "category": None, "semester": None, "specialisations": [],
                                           "prerequisites": None, "prerequisite_text": None,
                                           "min_credits_before": None, "pages": {}})
        for key, value in facts.items():
            if value is None or value == "" or (value == [] and key != "prerequisites"):
                continue            # ([] for prerequisites means "none", which IS information)
            seen[code].append((key, value, page))
            if key == "specialisations":
                for s in value:
                    if s not in course["specialisations"]:
                        course["specialisations"].append(s)
                course["pages"].setdefault("specialisations", page)
            elif course.get(key) is None or course.get(key) == "" or (course.get(key) == [] and key != "prerequisites"):
                course[key] = value
                course["pages"][key] = page

    for page in doc["pages"]:
        p = page["page"]
        for raw in page["text"].split("\n"):
            line = raw.strip()
            if not line:
                continue
            h = re.match(r"^#\s*(.+)$", line)
            if h:
                m = re.search(r"semester\s+(\d)", h.group(1), re.I)
                semester_heading = int(m.group(1)) if m else semester_heading
                continue
            caption, f = parse_row(line)
            if not f:
                prose.append((p, line))
                continue

            # ---- credit requirements: "Category: Major Core; Credits: 50" / "Course category: X; Minimum credits: N"
            cat_name = f.get("Category") or f.get("Course category")
            cat_credits = f.get("Credits") or f.get("Minimum credits")
            if cat_name and cat_credits and not (f.get("Course Code") or f.get("Code")):
                short = re.search(r"\(([A-Z]{2,4})\)", cat_name)
                name = cat_name.strip()
                if name.lower().startswith("total"):
                    total_required = (to_int(cat_credits), p)
                else:
                    requirements.append({"name": name, "short": short.group(1) if short else name,
                                         "credits": to_int(cat_credits), "page": p})
                continue
            if "total number of credits" in caption.lower() and f.get("S. No.", "").lower().startswith("total"):
                total_required = (to_int(f.get("Credits")), p)
                continue
            if f.get("S. No.", "").lower().startswith("total"):
                total_required = (to_int(f.get("Credits")), p)
                continue

            code = norm_code(f.get("Course Code") or f.get("Code"))
            if not code:
                continue
            if re.search(r"non-?ECE", line, re.I):
                continue        # e.g. "ECE101 ... (non-ECE)": the slot for students of other branches
            title_key = next((k for k in f if k.lower() in ("course title", "major elective courses")
                              or k.lower().startswith("basket of courses")), None)
            title = f.get(title_key) if title_key else None
            facts = {"title": title, "credits": to_int(f.get("Credits")),
                     "ltp": f.get("L:T:P") or f.get("L-T-P")}

            # semester: a column, a caption like "[Fifth Semester]", or a heading "4.3 Semester 5"
            sem = to_int(f.get("Semester Offered"))
            cap_sem = re.match(r"^(\w+) semester$", caption.strip(), re.I)
            if sem is None and cap_sem and cap_sem.group(1).lower() in SEMESTER_WORDS:
                sem = SEMESTER_WORDS[cap_sem.group(1).lower()]
            if sem is None and not caption and semester_heading:
                sem = semester_heading
            facts["semester"] = sem

            # category
            category = category_from_caption(caption)
            if title_key and title_key.lower() == "major elective courses":
                category = "Major Elective"
            if title and re.search(r"\bminor project\b", title, re.I):
                category = "Minor Project"
            if title and re.search(r"\bmajor project\b", title, re.I):
                category = "Major Project / Internship"
            if title and re.match(r"^UWE\b", title):
                category, facts["title"] = "UWE", re.sub(r"^UWE\s*\((.*)\)$", r"\1", title)
            if title and re.match(r"^CCC\d*\b", title):
                category = "CCC"
                inner = re.search(r"\((.*)\)", title)
                facts["title"] = inner.group(1) if inner else title
            facts["category"] = category

            # specialisation baskets
            specs = split_specialisations(f.get("Specialization"))
            if specs:
                column_specs[code].update(s for s in specs if s != "Miscellaneous")
            if title_key and title_key.lower().startswith("basket of courses"):
                m = re.search(r"'([^']+)'", title_key)
                if m:
                    specs = [m.group(1)]
                    baskets[m.group(1)].add(code)
            facts["specialisations"] = specs

            # prerequisites (the sample handbook has a column; the ECE prospectus does not)
            if "Prerequisite" in f:
                text = f["Prerequisite"]
                facts["prerequisite_text"] = text
                if text.strip().lower() in ("none", "nil", "-"):
                    facts["prerequisites"] = []
                elif codes_in(text):
                    facts["prerequisites"] = codes_in(text)
                m = re.search(r"at least (\d+) credits", text, re.I)
                if m:
                    facts["min_credits_before"] = int(m.group(1))
                    facts["prerequisites"] = []
            add(code, p, **facts)

    # prerequisites written in prose: "Computer Vision (CS323, prerequisite CS305)"
    for p, line in prose:
        for title, code, pre in PROSE_PREREQ.findall(line):
            add(code, p, title=title.strip(), prerequisites=codes_in(pre), prerequisite_text=pre.strip())

    # syllabus pages: lines like "[ECE301: Control Systems] ..." -> page of the course's syllabus
    for page in doc["pages"]:
        for m in re.finditer(r"^\[([A-Z]{2,4}\s?\d{3}[A-Z]?)\s*:", page["text"], re.M):
            code = norm_code(m.group(1))
            if code in courses:
                courses[code]["pages"].setdefault("syllabus", page["page"])

    # ---- consistency checks: the same course described differently in two tables
    for code, facts in seen.items():
        for key in ("title", "credits", "semester"):
            values = {}
            for k, v, p in facts:
                if k == key:
                    values.setdefault(str(v).strip().lower() if key == "title" else v, []).append(p)
            if key == "title" and len(values) > 1:
                titles = [v for v in values]
                close = all(difflib.SequenceMatcher(None, titles[0], t).ratio() > 0.6 for t in titles[1:])
                if close:
                    continue
            if len(values) > 1:
                where = "; ".join(f"{v} (p. {', '.join(map(str, sorted(set(ps))))})" for v, ps in values.items())
                warnings.append(f"{code}: different {key} in different tables: {where}")

    if requirements and total_required:
        listed = sum(r["credits"] or 0 for r in requirements)
        if listed != total_required[0]:
            warnings.append(f"The category credits add up to {listed}, but the stated total is "
                            f"{total_required[0]} (p. {total_required[1]}).")

    electives = {c for c, v in courses.items() if v["category"] == "Major Elective"}
    for name, codes in baskets.items():
        for code in sorted(codes - electives):
            if courses[code]["category"] is None:
                warnings.append(f"{code} is in the '{name}' basket but not in the list of Major Electives.")

    in_baskets = defaultdict(set)
    for name, codes in baskets.items():
        for code in codes:
            in_baskets[code].add(name)
    for code in sorted(set(column_specs) | set(in_baskets)):
        a, b = column_specs.get(code, set()), in_baskets.get(code, set())
        if a and a != b:
            only_table = ", ".join(sorted(a - b)) or "-"
            only_basket = ", ".join(sorted(b - a)) or "-"
            warnings.append(f"{code}: the electives table and the specialisation baskets disagree "
                            f"(only in the table: {only_table}; only in the baskets: {only_basket}).")

    # ---- specialisation rule (prose on the "Specialization" page of the prospectus)
    rule = None
    text_all = " ".join(page["text"] for page in doc["pages"])
    m = re.search(r"minimum of (\d+) credits from a particular speciali[sz]ation", text_all, re.I)
    if m:
        misc = re.search(r"(\d+) credits may optionally be earned from electives under\W+Miscellaneous", text_all, re.I)
        page_no = next((pg["page"] for pg in doc["pages"] if m.group(0)[:30].lower() in pg["text"].lower()), None)
        rule = {"min_credits": int(m.group(1)), "max_misc_credits": int(misc.group(1)) if misc else 0,
                "misc_name": "Miscellaneous", "page": page_no,
                "optional": bool(re.search(r"graduate without any particular speciali[sz]ation", text_all, re.I))}

    return {
        "document": doc["source"],
        "courses": dict(sorted(courses.items())),
        "requirements": requirements,
        "total_required": {"credits": total_required[0], "page": total_required[1]} if total_required else None,
        "baskets": {name: sorted(codes) for name, codes in baskets.items()},
        "specialisation_rule": rule,
        "warnings": warnings,
    }


# ======================================================================
# Loading, plus prerequisites the department gives us separately
# ======================================================================

def load_course_db(path):
    db = json.loads(Path(path).read_text(encoding="utf-8"))
    extra = Path(path).with_name(Path(path).stem + "_prerequisites.csv")
    db["extra_prerequisites_file"] = None
    if extra.exists():
        n = 0
        with open(extra, newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                code = norm_code(row.get("code"))
                pre = (row.get("prerequisites") or "").strip()
                if not code or code not in db["courses"] or not pre:
                    continue
                course = db["courses"][code]
                course["prerequisite_text"] = pre
                course["prerequisites"] = [] if pre.lower() in ("none", "nil", "-") else codes_in(pre)
                m = re.search(r"at least (\d+) credits", pre, re.I)
                if m:
                    course["min_credits_before"] = int(m.group(1))
                course["prerequisite_source"] = (row.get("source") or extra.name).strip()
                n += 1
        db["extra_prerequisites_file"] = extra.name if n else None
    return db


def find_course(db, query):
    """A course by code ('ECE302', 'ece 302') or by (part of) its title. Returns (course, suggestions)."""
    code = norm_code(query)
    if code and code in db["courses"]:
        return db["courses"][code], []
    q = str(query).strip().lower()
    titles = {c["title"].lower(): c for c in db["courses"].values() if c.get("title")}
    for t, c in titles.items():
        if q and (q == t or (len(q) > 5 and q in t)):
            return c, []
    close = difflib.get_close_matches(q, list(titles), n=3, cutoff=0.6)
    if len(close) >= 1 and difflib.SequenceMatcher(None, q, close[0]).ratio() > 0.85:
        return titles[close[0]], []
    return None, [f"{titles[t]['code']} {titles[t]['title']}" for t in close]


def label(course):
    return f"{course['code']} {course.get('title') or ''}".strip()


def cite(db, course, field):
    page = course["pages"].get(field)
    return f"({db['document']}, p. {page})" if page else ""


def _completed_codes(completed):
    out = []
    for item in completed or []:
        for code in codes_in(item) or ([norm_code(item)] if norm_code(item) else []):
            if code not in out:
                out.append(code)
    return out


# ======================================================================
# 2. TOOL 4 - check_eligibility
# ======================================================================

def check_eligibility(db, course, completed=None, current_semester=None):
    """Can a student who has completed `completed` take `course`? Returns a dict; to_text() makes it readable."""
    done = _completed_codes(completed)
    target, suggestions = find_course(db, course)
    if target is None:
        return {"verdict": "unknown_course", "course": course, "suggestions": suggestions,
                "reasons": [f"'{course}' is not in the course tables of {db['document']}."]}

    reasons, facts = [], []
    credits = f"{target['credits']} credits" if target.get("credits") else "credits not listed"
    facts.append(f"{label(target)}: {credits}"
                 + (f", L:T:P {target['ltp']}" if target.get("ltp") else "")
                 + (f", offered in semester {target['semester']}" if target.get("semester") else "")
                 + (f", category {target['category']}" if target.get("category") else "")
                 + f" {cite(db, target, 'credits') or cite(db, target, 'title')}")
    if target.get("specialisations"):
        facts.append(f"Counts towards the specialisation(s): {', '.join(target['specialisations'])} "
                     f"{cite(db, target, 'specialisations')}")

    unknown_done = [c for c in done if c not in db["courses"]]
    if unknown_done:
        facts.append(f"Not in the course tables (ignored): {', '.join(unknown_done)}")

    if target["code"] in done:
        return {"verdict": "already_completed", "course": label(target), "facts": facts,
                "reasons": [f"You have already completed {label(target)}."], "missing": []}

    missing = []
    verdict = "eligible"
    pre = target.get("prerequisites")
    if pre is None:
        verdict = "no_prerequisites_listed"
        if target.get("prerequisite_text"):
            reasons.append(f"The prerequisite is given only as \"{target['prerequisite_text']}\" "
                           f"{cite(db, target, 'prerequisite_text')}, so it cannot be checked automatically.")
        else:
            reasons.append(f"{db['document']} does not list prerequisites for {target['code']}. "
                           "Confirm with the department or the course instructor.")
    else:
        for p in pre:
            if p in done:
                reasons.append(f"Prerequisite {label(db['courses'].get(p, {'code': p}))}: completed.")
            else:
                missing.append(p)
                reasons.append(f"Prerequisite {label(db['courses'].get(p, {'code': p}))}: NOT completed.")
        if not pre and target.get("min_credits_before") is None:
            reasons.append(f"{target['code']} has no prerequisite courses {cite(db, target, 'prerequisite_text')}.")
        if missing:
            verdict = "not_eligible"
        src = target.get("prerequisite_source")
        if src:
            facts.append(f"Prerequisites from {src} (not from the prospectus).")
        elif pre:
            where = cite(db, target, "prerequisite_text") or cite(db, target, "title")
            facts.append(f"Prerequisites as listed {where}")

    need = target.get("min_credits_before")
    if need:
        earned = sum((db["courses"][c].get("credits") or 0) for c in done if c in db["courses"])
        if earned >= need:
            reasons.append(f"Needs at least {need} credits completed; your listed courses add up to {earned}.")
        else:
            verdict = "not_eligible"
            reasons.append(f"Needs at least {need} credits completed; your listed courses add up to only "
                           f"{earned} (courses not in the tables, e.g. electives, are not counted).")

    if current_semester and target.get("semester"):
        if int(current_semester) < target["semester"]:
            reasons.append(f"It is normally taken in semester {target['semester']}; you are in semester "
                           f"{current_semester}.")

    return {"verdict": verdict, "course": label(target), "facts": facts, "reasons": reasons,
            "missing": missing}


def eligibility_text(result):
    """The tool result the LLM reads."""
    words = {"eligible": "ELIGIBLE", "not_eligible": "NOT ELIGIBLE", "already_completed": "ALREADY COMPLETED",
             "no_prerequisites_listed": "CANNOT DECIDE - NO PREREQUISITES LISTED",
             "unknown_course": "COURSE NOT FOUND"}
    lines = [f"VERDICT: {words.get(result['verdict'], result['verdict'])} - {result['course']}"]
    for r in result.get("reasons", []):
        lines.append(f"- {r}")
    for f in result.get("facts", []):
        lines.append(f"- {f}")
    if result.get("suggestions"):
        lines.append("- Did you mean: " + "; ".join(result["suggestions"]))
    lines.append("Computed by code from the course tables. Explain this result; do not change the verdict.")
    return "\n".join(lines)


# ======================================================================
# 3. TOOL 5 - degree_progress
# ======================================================================

def degree_progress(db, completed=None, ccc_credits=0, uwe_credits=0):
    """Credits done and still needed per category, plus progress towards each specialisation."""
    done = _completed_codes(completed)
    known = [c for c in done if c in db["courses"]]
    unknown = [c for c in done if c not in db["courses"]]

    by_cat = defaultdict(int)
    courses_by_cat = defaultdict(list)
    for code in known:
        c = db["courses"][code]
        cat = c.get("category") or "Uncategorised"
        by_cat[cat] += c.get("credits") or 0
        courses_by_cat[cat].append(code)
    by_cat["CCC"] += int(ccc_credits or 0)
    by_cat["UWE"] += int(uwe_credits or 0)

    rows = []
    for req in db["requirements"]:
        key = _requirement_key(req)
        have = by_cat.get(key, 0)
        rows.append({"category": req["name"], "key": key, "required": req["credits"], "done": have,
                     "remaining": max((req["credits"] or 0) - have, 0), "courses": courses_by_cat.get(key, []),
                     "page": req["page"]})
    matched = {r["key"] for r in rows}
    for cat, have in by_cat.items():
        if cat not in matched and have:
            rows.append({"category": cat, "key": cat, "required": None, "done": have, "remaining": None,
                         "courses": courses_by_cat.get(cat, []), "page": None})

    total_done = sum(by_cat.values())
    total = db.get("total_required") or {}
    listed_total = sum(r["required"] or 0 for r in rows)

    specs = []
    rule = db.get("specialisation_rule")
    if rule:
        misc = sum(db["courses"][c].get("credits") or 0 for c in known
                   if "Miscellaneous" in (db["courses"][c].get("specialisations") or []))
        misc_counted = min(misc, rule["max_misc_credits"])
        for name, codes in sorted(db["baskets"].items()):
            got = [c for c in known if c in codes]
            credits = sum(db["courses"][c].get("credits") or 0 for c in got)
            counted = credits + misc_counted
            specs.append({"name": name, "basket_credits": credits, "misc_counted": misc_counted,
                          "counted": counted, "needed": rule["min_credits"],
                          "remaining": max(rule["min_credits"] - counted, 0), "courses": got})
        specs.sort(key=lambda s: -s["counted"])

    return {"document": db["document"], "rows": rows, "total_done": total_done,
            "total_required": total.get("credits"), "total_page": total.get("page"),
            "listed_total": listed_total, "unknown": unknown, "specialisations": specs, "rule": rule,
            "ccc_uwe_given": bool(ccc_credits or uwe_credits)}


def _requirement_key(req):
    name = req["name"].lower()
    if "core common" in name:
        return "CCC"
    if "university wide" in name:
        return "UWE"
    if "basic science" in name:
        return "BS"
    if "engineering science" in name:
        return "ES"
    if "major core" in name:
        return "Major Core"
    if "major elective" in name:
        return "Major Elective"
    if "minor project" in name:
        return "Minor Project"
    if "major project" in name or "internship" in name:
        return "Major Project / Internship"
    return req["short"]


def progress_text(r):
    doc = r["document"]
    lines = ["DEGREE PROGRESS (computed by code from the course tables)",
             f"{'Category':<34}{'needed':>7}{'done':>6}{'left':>6}"]
    for row in r["rows"]:
        need = "-" if row["required"] is None else row["required"]
        left = "-" if row["remaining"] is None else row["remaining"]
        lines.append(f"{row['category'][:33]:<34}{need:>7}{row['done']:>6}{left:>6}"
                     + (f"   ({', '.join(row['courses'])})" if row["courses"] else ""))
    total = r["total_required"]
    lines.append(f"{'TOTAL':<34}{total if total else '-':>7}{r['total_done']:>6}"
                 f"{max(total - r['total_done'], 0) if total else '-':>6}")
    if total and r["listed_total"] and r["listed_total"] != total:
        lines.append(f"NOTE: the categories add up to {r['listed_total']} but the stated total is {total} "
                     f"({doc}, p. {r['total_page']}). Mention this; confirm with the department.")
    if r["rows"] and r["rows"][0].get("page"):
        lines.append(f"Credit requirements: {doc}, p. {r['rows'][0]['page']}.")
    if not r["ccc_uwe_given"] and any(row["key"] in ("CCC", "UWE") for row in r["rows"]):
        lines.append("CCC and UWE courses have no course codes in the tables, so they are counted as 0 "
                     "unless the student says how many CCC/UWE credits they have.")
    if r["unknown"]:
        lines.append(f"Not in the course tables, not counted: {', '.join(r['unknown'])}")
    if r["specialisations"]:
        rule = r["rule"]
        lines.append(f"SPECIALISATION ({rule['min_credits']} credits from one basket, of which up to "
                     f"{rule['max_misc_credits']} may be Miscellaneous electives; {doc}, p. {rule['page']}):")
        for s in r["specialisations"]:
            parts = s["courses"] + ([f"{s['misc_counted']} Miscellaneous credits"] if s["misc_counted"] else [])
            lines.append(f"- {s['name']}: {s['counted']} of {s['needed']} counted"
                         + (f" ({' + '.join(parts)})" if parts else "")
                         + (" - requirement met" if s["remaining"] == 0 else f" - {s['remaining']} more needed"))
    lines.append("Explain these numbers; do not recompute them.")
    return "\n".join(lines)
