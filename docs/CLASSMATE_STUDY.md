# EduAgent – classmate evaluation (Part 3, step 6)

**Goal:** find out how well EduAgent answers *real* questions from students who did not build it, and collect those questions as a *blind test set*.

**Who:** 10–15 classmates from ECE (any year). About 15 minutes each.

**What we store:** the question, the answer, which tools were used, the pages cited, and the rating. No names: each person gets a rater code (R01, R02, …). Keep the list matching codes to names on paper, not in the project folder.

## Before the session (once)

1. `python 20_web_app.py --collection prospectus` and open http://127.0.0.1:7860
2. Check the "Rate this answer" panel saves (a line appears in `data/feedback/ratings.jsonl`).
3. Have the prospectus PDF open in another window so raters can check pages.

## The session (per classmate)

1. Give them their rater code and say: *"Ask anything you would really want to know about the B.Tech ECE programme: courses, credits, electives, specialisations, syllabi, whether you can take a course. Ask at least 6 questions. Include at least one follow-up (‘and how many credits is that?’), one ‘can I take X?’, and one thing you think the prospectus doesn’t say."*
2. Do not suggest wording and do not show them our test questions.
3. After **each** answer they open "Rate this answer", type their code, and choose:

| Field | Choose | Meaning |
|---|---|---|
| Was the answer correct? | Correct | Everything in it is right and it answers the question |
| | Partly correct | Right but incomplete, or one detail wrong |
| | Wrong | The main point is wrong, or it says "not covered" when the PDF does cover it |
| | Don't know | They cannot judge (that's fine — we check these ourselves) |
| Does the cited page support it? | Yes / No / No page cited | Click the page link: is the fact really on that page? |
| How useful? | 1–5 | 1 = useless, 3 = OK, 5 = exactly what I needed |

4. Press "New conversation" before the next person.

## After all sessions

```
python 21_analyse_feedback.py
```

It prints the numbers for the report (share correct, page support, usefulness, split by tool) and lists every answer rated Wrong. It also writes `data/eval/blind_candidates.json`: complete it (category, answer, evidence phrase, page) and save as `data/eval/blind_eval.json`, then:

```
python 13_compare_retrieval.py --collection prospectus --tests data\eval\blind_eval.json
```

**Report honestly:** the number of raters, ratings, and how many were "Don't know". A small study (10–15 people) gives an indication, not a proof.
