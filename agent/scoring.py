"""
scoring.py  --  PART 3, STEP 5: deciding automatically whether an ANSWER is right.

Retrieval scores (Hit@k) say whether the right page was FOUND. A student only
sees the final answer, so we also check the answer itself:

  correct facts   every required fact appears (data/eval/*_answer_keys.json)
  cited a page    the answer cites at least one page where the answer really is
  refusal         for questions the document does not cover, the answer says so

Simple string checks, so they are fast, repeatable and explainable - but they
can be fooled (an answer that mentions "163" in a wrong sentence still passes).
That is why 19_evaluate_answers.py also writes a CSV for a human check, and why
classmates rate answers in the web app.
"""

import re

from retrieval.evaluation import normalise

REFUSAL = re.compile(
    r"(do(es)? not (cover|contain|mention|include|provide|specify|list|have|say|state)|"
    r"not (covered|mentioned|available|listed|specified|found|stated|provided|included)|"
    r"no (information|details|mention|data|passage)|couldn'?t find|could not find|cannot find|can't find|"
    r"unable to find|isn'?t (in|covered|mentioned)|is not (in|covered|mentioned))", re.I)


def contains(answer, alternative):
    a, alt = normalise(answer), normalise(alternative)
    if alt.isdigit():
        return re.search(rf"(?<![\d.]){alt}(?![\d])", a) is not None
    return alt in a


def facts_found(answer, keys):
    """keys = [[alt, alt], [alt]]  ->  (number of facts found, number required, missing facts)."""
    missing = [group for group in keys if not any(contains(answer, alt) for alt in group)]
    return len(keys) - len(missing), len(keys), missing


def is_refusal(answer):
    return bool(REFUSAL.search(answer or ""))
