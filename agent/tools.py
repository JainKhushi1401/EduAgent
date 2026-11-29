"""
tools.py  --  PART 3: all five tools in one place.

    tool 1  get_current_time     (week 1)
    tool 2  web_search           (week 1)
    tool 3  search_documents     (mid-sem; now uses the improved retrieval)
    tool 4  check_eligibility    NEW - "can I take course X?", decided by code
    tool 5  degree_progress      NEW - credits done / still needed, added up by code

Each tool is two things, exactly as in week 1:
    an ordinary Python function that does the work, and
    a DESCRIPTION the model reads to decide when to call it.
The descriptions are still the main control surface - when the model picks the
wrong tool, change the wording here and measure again with 18_test_agent.py.

A tool never raises an error into the agent loop: it returns a short message
the model can pass on ("course not found", "search failed ...").
"""

import re
import time
from datetime import datetime

from retrieval import config
from retrieval.hybrid import format_hits_for_llm, relevant_hits

from .course_db import check_eligibility, degree_progress, eligibility_text, progress_text


def _as_list(value):
    """The model sometimes sends ["ECE203", "ECE103"], sometimes "ECE203, ECE103". Accept both."""
    if value is None:
        return []
    if isinstance(value, str):
        return [v for v in re.split(r"[,;/]|\band\b", value) if v.strip()]
    return [str(v) for v in value]


def _as_int(value, default=0):
    try:
        return int(str(value).strip()) if value not in (None, "") else default
    except ValueError:
        m = re.search(r"\d+", str(value))
        return int(m.group()) if m else default


class Toolbox:
    """Holds what the tools need (the retriever, the course database) and runs them by name."""

    def __init__(self, retriever, course_db=None):
        self.retriever = retriever
        self.course_db = course_db
        self.last_hits = []            # passages found by the last search_documents call (for citations)

    # ------------------------------------------------------------------ the functions

    def get_current_time(self):
        return datetime.now().strftime("%A, %d %B %Y, %I:%M %p")

    def web_search(self, query):
        try:
            from ddgs import DDGS
            with DDGS() as ddgs:
                hits = list(ddgs.text(query, max_results=3))
        except Exception as e:
            return f"Search failed: {e}"
        if not hits:
            return "No results found."
        return "\n".join(f"{h.get('title', '')}: {h.get('body', '')[:200]}" for h in hits)

    def search_documents(self, query):
        hits = self.retriever.search(str(query), config.TOP_K)
        self.last_hits = relevant_hits(hits)
        return format_hits_for_llm(hits)

    def check_eligibility(self, course, completed_courses=None, current_semester=None):
        if not self.course_db:
            return "The course database is not available for this document. Use search_documents instead."
        result = check_eligibility(self.course_db, str(course), _as_list(completed_courses),
                                   _as_int(current_semester, None) if current_semester else None)
        return eligibility_text(result)

    def degree_progress(self, completed_courses=None, ccc_credits=0, uwe_credits=0):
        if not self.course_db:
            return "The course database is not available for this document. Use search_documents instead."
        result = degree_progress(self.course_db, _as_list(completed_courses),
                                 _as_int(ccc_credits), _as_int(uwe_credits))
        return progress_text(result)

    # ------------------------------------------------------------------ running one call

    def run(self, name, arguments):
        """Run a tool by name. Returns (result_text, milliseconds)."""
        function = getattr(self, name, None) if name in TOOL_NAMES else None
        started = time.perf_counter()
        if function is None:
            result = f"Error: no such tool '{name}'"
        else:
            try:
                result = function(**(arguments or {}))
            except TypeError as e:
                result = f"Tool called with wrong arguments: {e}"
            except Exception as e:                      # a tool must never crash the agent
                result = f"Tool raised an error: {e}"
        return str(result), (time.perf_counter() - started) * 1000


# ======================================================================
# The descriptions the model reads
# ======================================================================

COURSE_LIST = {"type": "array", "items": {"type": "string"},
               "description": "Course codes the student has ALREADY COMPLETED, e.g. ['ECE203', 'ECE103']. "
                              "Empty list if none were mentioned."}

TOOLS = [
    {"type": "function", "function": {
        "name": "get_current_time",
        "description": "Returns the current date and time. Use this for questions about today's date, the "
                       "current time, or what day of the week it is.",
        "parameters": {"type": "object", "properties": {}, "required": []}}},
    {"type": "function", "function": {
        "name": "web_search",
        "description": "Searches the web for current news and recent events outside the university. Do not use it "
                       "for definitions, general knowledge, arithmetic, or anything about this programme or "
                       "university (rules, courses, credits, fees, staff, hostel, placements): those go to "
                       "search_documents only, even when search_documents found nothing.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "The search query"}}, "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "search_documents",
        "description": "Searches the official programme documents (prospectus / handbook) and returns the most "
                       "relevant passages with page numbers. Use it for any fact about the programme: courses, "
                       "syllabi, textbooks, credits, semesters, specialisations, rules, calendar or timetable - "
                       "and also fees, staff, hostel or placements, to check whether the documents mention them. "
                       "The query must be self-contained: in a follow-up question, replace words like 'it' or "
                       "'that course' with the course name or code from the conversation.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string",
                      "description": "What to look for, e.g. 'credits of the Minor Project ECE498'"}},
            "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "check_eligibility",
        "description": "Decides whether a student may take a course, from the course tables and its "
                       "prerequisites. Use it whenever the student asks if they CAN take, register for, or are "
                       "eligible for a course, usually saying which courses they have done.",
        "parameters": {"type": "object", "properties": {
            "course": {"type": "string",
                       "description": "The course the student wants to take: a code like 'ECE302' or its title"},
            "completed_courses": COURSE_LIST,
            "current_semester": {"type": "integer",
                                 "description": "The student's current semester (1-8), only if they said it"}},
            "required": ["course"]}}},
    {"type": "function", "function": {
        "name": "degree_progress",
        "description": "Adds up the credits a student has completed in each category of the curriculum and "
                       "shows how many are still needed, including progress towards each specialisation. Use it "
                       "when the student lists courses they have done and asks how many credits they have or "
                       "still need, or how close they are to a specialisation. Never add up credits yourself.",
        "parameters": {"type": "object", "properties": {
            "completed_courses": COURSE_LIST,
            "ccc_credits": {"type": "integer",
                            "description": "Core Common Curriculum (CCC) credits completed, if the student said"},
            "uwe_credits": {"type": "integer",
                            "description": "University Wide Elective (UWE) credits completed, if the student said"}},
            "required": ["completed_courses"]}}},
]

TOOL_NAMES = [t["function"]["name"] for t in TOOLS]
