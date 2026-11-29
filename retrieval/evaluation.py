"""
evaluation.py  --  measuring retrieval quality (used by 11_evaluate_retrieval.py).

A test set is a JSON file of questions whose answers we already know:

    {"id": "P03", "category": "paraphrase",
     "question": "By when do I have to hand in my doctor's note after an illness?",
     "answer": "Within 7 days of rejoining classes.",
     "evidence": ["within 7 days of rejoining"],
     "pages": [7]}

A retrieved chunk counts as RELEVANT only if it comes from one of the listed
pages AND contains at least one of the evidence phrases. "Right page, wrong
paragraph" does not count.

Metrics, computed over the answerable questions:
    Hit@k   share of questions with at least one relevant chunk in the top k
    MRR     mean of 1/rank of the first relevant chunk (0 if none in the top 5)
            1.0 = always ranked first, 0.5 = typically second, ...

Unanswerable questions (not covered by the document) have no relevant chunk.
For them we record how similar the best - necessarily wrong - chunk is, to
choose a similarity threshold below which the agent should say "not found".
"""

import json
import re
import unicodedata
from pathlib import Path

CATEGORIES = ["direct", "paraphrase", "table", "unanswerable"]
KS = (1, 3, 5)


def normalise(text):
    """Lower-case, unify dashes and spaces, so evidence matching is not fooled by typography."""
    text = unicodedata.normalize("NFKC", text).lower()
    text = re.sub("[\N{EN DASH}\N{EM DASH}\N{MINUS SIGN}]", "-", text)
    return re.sub(r"\s+", " ", text).strip()


def load_test_set(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    ids = set()
    for q in data["questions"]:
        for field in ("id", "category", "question"):
            if not q.get(field):
                raise SystemExit(f"Test question {q} has no '{field}'.")
        if q["category"] not in CATEGORIES:
            raise SystemExit(f"{q['id']}: category must be one of {CATEGORIES}")
        if q["category"] != "unanswerable" and not q.get("evidence"):
            raise SystemExit(f"{q['id']}: answerable questions need at least one evidence phrase")
        if q["id"] in ids:
            raise SystemExit(f"Duplicate question id {q['id']}")
        ids.add(q["id"])
    return data


def is_relevant(chunk, question):
    if question["category"] == "unanswerable":
        return False
    pages = set(question.get("pages") or [])
    chunk_pages = set(range(int(chunk["page_start"]), int(chunk["page_end"]) + 1))
    if pages and not pages & chunk_pages:
        return False
    text = normalise(chunk["text"])
    return any(normalise(phrase) in text for phrase in question["evidence"])


def first_relevant_rank(hits, question):
    for rank, hit in enumerate(hits, start=1):
        if is_relevant(hit, question):
            return rank
    return None


def summarise(ranks):
    """ranks = first-relevant rank (or None) for each answerable question."""
    n = len(ranks)
    summary = {"n": n}
    for k in KS:
        summary[f"hit@{k}"] = sum(1 for r in ranks if r is not None and r <= k)
    summary["mrr"] = (sum(1.0 / r for r in ranks if r is not None) / n) if n else 0.0
    return summary


def best_threshold(answerable_scores, unanswerable_scores):
    """Similarity threshold that best separates 'the documents cover this' from 'they do not'.

    Returns (threshold, number_of_questions_classified_correctly)."""
    values = sorted(set(answerable_scores) | set(unanswerable_scores))
    if not values or not unanswerable_scores:
        return None, None
    candidates = [values[0] - 0.01] + [(a + b) / 2 for a, b in zip(values, values[1:])] + [values[-1] + 0.01]

    def correct(t):
        return sum(s >= t for s in answerable_scores) + sum(s < t for s in unanswerable_scores)

    best = max(candidates, key=lambda t: (correct(t), -abs(t - 0.5)))
    return round(best, 3), correct(best)
