"""
agent.py  --  PART 3, STEP 3: the EduAgent class - five tools and a memory.

What is new compared with 12_agent_with_documents.py:

1. FIVE TOOLS (tools.py). The loop is still the week-1 loop:
       model asks for a tool -> our code runs it -> result goes back -> repeat
   until the model writes an answer (or MAX_ITERATIONS is reached).

2. FOLLOW-UP QUESTIONS. 12_ started every question with an empty message list,
   so "and how many credits is that?" meant nothing. Now the agent keeps the
   conversation (self.history) and sends it with every new question.

   The model's context is 8,192 tokens and one search result is ~1,000 of them,
   so the history cannot grow for ever. Two rules keep it small:
     * only the last HISTORY_TURNS question/answer pairs are kept;
     * tool results from older turns are cut to OLD_RESULT_CHARS characters
       (the previous turn's to RECENT_RESULT_CHARS): the model already used
       them, and its answer, which is kept in full, contains what mattered.

3. A TRACE OF EVERY TURN. ask() returns not just the answer but which tools
   were called with which arguments, what they returned, the pages retrieved
   and how long each step took. The web app shows this; the tests check it.
"""

import re
import time
from pathlib import Path

from retrieval import config
from retrieval.chunker import pages_label

from .course_db import find_course, load_course_db
from .tools import TOOLS, Toolbox

HISTORY_TURNS = 3          # question/answer pairs remembered
OLD_RESULT_CHARS = 300     # tool results of older turns are cut to this length ...
RECENT_RESULT_CHARS = 1500  # ... except the previous turn's, which follow-ups often need

SYSTEM_PROMPT = (
    "You are EduAgent, an academic assistant for students of this programme. "
    "Use the tools: search_documents for facts in the programme documents; check_eligibility when a student asks "
    "whether they can take a course; degree_progress when they ask how many credits they have or still need; "
    "get_current_time for today's date; web_search only for current news. Answer questions you can answer "
    "yourself (simple arithmetic, greetings) without tools. "
    "Answer ONLY from what the tools return, and cite the page of each fact like (p. 7). If the passages do not "
    "contain the answer, say that the documents do not cover it - never guess, never take a number from a passage "
    "about something else, and do not look it up on the web instead. When a tool says a result was "
    "computed by code, explain that result and do not change it. "
    "This is a conversation: use earlier questions and answers to understand follow-ups such as 'and how many "
    "credits is it?', and write complete search queries that name the course. If a follow-up asks for a fact that "
    "is not in the earlier passages, call search_documents again instead of answering from them. Keep answers short."
)


# ======================================================================
# Routing obvious questions in code (added after testing)
# ======================================================================
# Testing showed that the 7B model sometimes answers "how far am I from a specialisation?"
# by searching the documents and adding up credits itself - wrongly - instead of calling
# degree_progress. For the two questions our tools exist for, the intent is easy to
# recognise with a pattern, so code calls the tool first and the model only explains the
# result. Everything else is still decided by the model.

CODE = re.compile(r"\b([A-Za-z]{2,4})[\s-]?(\d{3}[A-Za-z]?)\b")
ELIGIBLE = re.compile(r"\b(can i (take|register|enrol|enroll|opt for|choose)|am i (eligible|allowed)|eligib\w*|"
                      r"allowed to (take|register))\b", re.I)
TARGET = re.compile(r"\b(?:take|register(?: for)?|enrol(?:l)?(?: in)?|eligible (?:for|to take|to register for)|"
                    r"allowed to take|opt for|choose)\s+(?:the\s+|a\s+)?(.+?)(?:\?|$|\s+if\s|\s+since\s|\s+as\s|\.)",
                    re.I)
PROGRESS = re.compile(r"(how (far|close|many)|\bneed|\brequire|\bleft\b|remaining|progress|"
                      r"specialis|specializ|closest)", re.I)
COMPLETED = re.compile(r"\b(finished|completed|done|passed|cleared|taken)\b", re.I)


def _codes(text):
    out = []
    for letters, digits in CODE.findall(text):
        code = (letters + digits).upper()
        if code not in out:
            out.append(code)
    return out


def route(question, course_db):
    """(tool name, arguments) when the question clearly asks for tool 4 or 5, else None."""
    if not course_db:
        return None
    codes = _codes(question)
    if ELIGIBLE.search(question):
        m = TARGET.search(question)
        if m:
            target_text = m.group(1).strip()
            target_codes = _codes(target_text)
            target = target_codes[0] if target_codes else target_text
            course, _ = find_course(course_db, target)
            if course:
                done = [c for c in codes if c != course["code"]]
                return "check_eligibility", {"course": course["code"], "completed_courses": done}
        return None
    # only when the student says what they have DONE ("I've completed ECE357 ..."), so that
    # "Which specialisation does ECE352 count towards?" still goes to document search
    if codes and COMPLETED.search(question) and (PROGRESS.search(question) or "?" not in question):
        args = {"completed_courses": codes}
        for key, word in (("ccc_credits", "CCC"), ("uwe_credits", "UWE")):
            m = re.search(rf"(\d+)\s*(?:credits?\s*(?:of|in)?\s*)?{word}", question, re.I)
            if m:
                args[key] = int(m.group(1))
        return "degree_progress", args
    return None


class Turn:
    """Everything that happened while answering one question."""

    def __init__(self, question):
        self.question = question
        self.answer = ""
        self.tool_calls = []        # [{"name", "arguments", "result", "ms"}]
        self.passages = []          # retrieved chunks shown to the model (for the citations panel)
        self.cited_pages = []       # page numbers the answer itself mentions
        self.ms = 0.0
        self.stopped = False        # True if the iteration limit was hit

    @property
    def tools_used(self):
        return [c["name"] for c in self.tool_calls]

    def as_dict(self):
        return {"question": self.question, "answer": self.answer, "tool_calls": self.tool_calls,
                "passages": [{"source": p["source"], "pages": pages_label(p), "page_start": p["page_start"],
                              "section": p.get("section", ""), "text": p["text"][:400]} for p in self.passages],
                "cited_pages": self.cited_pages, "ms": round(self.ms), "stopped": self.stopped}


def course_db_for(retriever):
    """The course database of the document in this collection (data/courses/<pdf name>.json), if built."""
    sources = sorted({c["source"] for c in retriever.chunks})
    for source in sources:
        path = config.DATA_DIR / "courses" / f"{Path(source).stem}.json"
        if path.exists():
            return load_course_db(path)
    return None


def cited_pages(answer):
    """Page numbers written in the answer: (p. 7), (pp. 4-5), p. 10 and 12 ..."""
    pages = []
    for m in re.finditer(r"\bpp?\.\s*(\d+)(?:\s*(?:-|–|to)\s*(\d+))?((?:\s*(?:,|and|&)\s*\d+)*)", answer):
        a = int(m.group(1))
        b = int(m.group(2)) if m.group(2) else a
        found = list(range(a, b + 1)) if 0 <= b - a <= 10 else [a, b]
        found += [int(x) for x in re.findall(r"\d+", m.group(3) or "")]
        for p in found:
            if p not in pages:
                pages.append(p)
    return pages


class EduAgent:

    def __init__(self, collection=config.COLLECTION_NAME, mode=config.RETRIEVAL_MODE, model=config.LLM_MODEL,
                 retriever=None, chat=None, verbose=False):
        if retriever is None:
            from retrieval.hybrid import HybridRetriever
            retriever = HybridRetriever(collection, mode=mode, verbose=verbose)
        self.retriever = retriever
        self.course_db = course_db_for(retriever)
        self.toolbox = Toolbox(retriever, self.course_db)
        self.model = model
        self.verbose = verbose
        self.history = []                    # list of turns; each turn is a list of messages
        if chat is None:
            import ollama
            chat = ollama.chat
        self._chat = chat

    @property
    def documents(self):
        return sorted({c["source"] for c in self.retriever.chunks})

    def reset(self):
        """Forget the conversation (the 'New conversation' button)."""
        self.history = []

    # ------------------------------------------------------------------ memory

    def _messages_for_model(self, new_messages):
        """System prompt + the last HISTORY_TURNS turns (older tool results shortened) + this turn."""
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        kept = self.history[-HISTORY_TURNS:]
        for n, turn_messages in enumerate(kept):
            limit = RECENT_RESULT_CHARS if n == len(kept) - 1 else OLD_RESULT_CHARS
            for m in turn_messages:
                if m["role"] == "tool" and len(m["content"]) > limit:
                    m = dict(m, content=m["content"][:limit] + " ... [shortened]")
                messages.append(m)
        return messages + new_messages

    # ------------------------------------------------------------------ one question

    def ask(self, question):
        turn = Turn(question)
        started = time.perf_counter()
        new = [{"role": "user", "content": question}]

        routed = route(question, self.course_db)
        if routed:                                   # obvious tool-4/5 question: code calls the tool first
            name, args = routed
            if self.verbose:
                print(f"   [routed] calling {name}({args})")
            result, ms = self.toolbox.run(name, args)
            turn.tool_calls.append({"name": name, "arguments": args, "result": result, "ms": round(ms),
                                    "routed": True})
            new.append({"role": "assistant", "content": "",
                        "tool_calls": [{"function": {"name": name, "arguments": args}}]})
            new.append({"role": "tool", "content": result, "name": name})

        for i in range(config.MAX_ITERATIONS):
            response = self._chat(model=self.model, messages=self._messages_for_model(new), tools=TOOLS)
            message = response["message"]
            content = message.get("content") or ""
            tool_calls = message.get("tool_calls") or []
            calls = []
            for call in tool_calls:
                fn = call["function"]
                calls.append({"name": fn["name"], "arguments": dict(fn.get("arguments") or {})})
            new.append({"role": "assistant", "content": content,
                        **({"tool_calls": [{"function": c} for c in calls]} if calls else {})})

            if not calls:
                turn.answer = content.strip()
                break

            for c in calls:
                if self.verbose:
                    print(f"   [step {i + 1}] calling {c['name']}({c['arguments']})")
                self.toolbox.last_hits = []
                result, ms = self.toolbox.run(c["name"], c["arguments"])
                if c["name"] == "search_documents":
                    for h in self.toolbox.last_hits:
                        if h["id"] not in {p["id"] for p in turn.passages}:
                            turn.passages.append(h)
                    if self.verbose:
                        labels = [f"{h['source']} {pages_label(h)}" for h in self.toolbox.last_hits]
                        print("            found: " + ("; ".join(labels) if labels else "nothing relevant"))
                turn.tool_calls.append({**c, "result": result, "ms": round(ms)})
                new.append({"role": "tool", "content": result, "name": c["name"]})
        else:
            turn.stopped = True
            turn.answer = f"Stopped: hit the limit of {config.MAX_ITERATIONS} steps without a final answer."

        turn.cited_pages = cited_pages(turn.answer)
        turn.ms = (time.perf_counter() - started) * 1000
        self.history.append(new)
        return turn
