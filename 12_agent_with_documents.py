"""
12_agent_with_documents.py  --  The retriever becomes the agent's third tool.

Do this AFTER 11_evaluate_retrieval.py gives numbers you are happy with.

Week 1's agent could read the clock and search the web. Here it also gets
search_documents: the retriever from steps 1-5, wrapped as a tool in exactly
the same way. The agent loop itself is unchanged from 04_two_tools.py - that
is the point of building everything as tools.

Nothing new about who does what:
    the model only produces text: "call search_documents with query X"
    OUR code runs the search and returns the best chunks with page numbers
    the model writes the answer and cites the pages

Run with:
    python 12_agent_with_documents.py           the demo questions
    python 12_agent_with_documents.py --chat    ask your own questions
    python 12_agent_with_documents.py --prospectus   demo questions for the ECE prospectus
    python 12_agent_with_documents.py --collection handbook                 sample handbook
    python 12_agent_with_documents.py --collection prospectus --prospectus  our prospectus
"""

import argparse
import re
import time
from datetime import datetime

import ollama
from ddgs import DDGS

from retrieval import config
from retrieval.retriever import Retriever, format_hits_for_llm
from retrieval.vector_store import VectorStore

MODEL = config.LLM_MODEL
MAX_ITERATIONS = config.MAX_ITERATIONS

SYSTEM_PROMPT = (
    "You are EduAgent, an academic assistant for students. "
    "For questions about the programme's rules, courses, credits, attendance, examinations, grading, "
    "projects, academic calendar or timetable, call search_documents and answer ONLY from the passages "
    "it returns, citing the page of each fact like (p. 7). If the passages do not contain the answer, "
    "say that the documents do not cover it - never guess. Keep answers short."
)

RETRIEVER = None      # loaded once in main(); loading the embedding model takes a few seconds


# ===============================================================
# THE TOOLS - ordinary Python functions
# ===============================================================

def get_current_time():
    return datetime.now().strftime("%A, %d %B %Y, %I:%M %p")


def web_search(query):
    try:
        with DDGS() as ddgs:
            hits = list(ddgs.text(query, max_results=3))
    except Exception as e:
        return f"Search failed: {e}"
    if not hits:
        return "No results found."
    return "\n".join(f"{h.get('title', '')}: {h.get('body', '')[:200]}" for h in hits)


def search_documents(query):
    """NEW: semantic search over the indexed PDFs (steps 1-5)."""
    hits = RETRIEVER.search(query, config.TOP_K)
    return format_hits_for_llm(hits)


AVAILABLE_TOOLS = {
    "get_current_time": get_current_time,
    "web_search": web_search,
    "search_documents": search_documents,
}


# ===============================================================
# THE TOOL DESCRIPTIONS - still the main control surface
# ===============================================================

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": (
                "Returns the current date and time. Use this for questions about today's date, "
                "the current time, or what day of the week it is."
            ),
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            # Rewritten along the lines of the week-1 fix (current or changing information only).
            # If your exact revised wording differs, paste yours here.
            "description": (
                "Searches the web for current or frequently changing information: news, prices, "
                "recent events, or who currently holds a position. Do not use it for definitions, "
                "general knowledge, arithmetic, or questions about this programme's rules, courses "
                "or timetable."
            ),
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "The search query"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_documents",
            "description": (
                "Searches the official programme documents (student handbook / prospectus, academic "
                "calendar, class timetable) and returns the most relevant passages with page numbers. "
                "Use this for any question about the programme's rules and facts: courses, credits, "
                "prerequisites, attendance, examinations, grading, projects, calendar dates, the "
                "timetable or instructors. Do not use it for general knowledge, arithmetic or news."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "What to look for, e.g. 'minimum attendance requirement'",
                    }
                },
                "required": ["query"],
            },
        },
    },
]


# ===============================================================
# THE AGENT LOOP - same as 04_two_tools.py, plus a system prompt
# ===============================================================

def run(question, verbose=True):
    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": question}]
    tools_used = []

    for i in range(MAX_ITERATIONS):
        response = ollama.chat(model=MODEL, messages=messages, tools=TOOLS)
        message = response["message"]
        messages.append(message)

        tool_calls = message.get("tool_calls")
        if not tool_calls:
            return message.get("content", ""), tools_used

        for call in tool_calls:
            name = call["function"]["name"]
            args = call["function"].get("arguments") or {}
            tools_used.append(name)
            if verbose:
                print(f"   [turn {i + 1}] calling {name}({args})")

            function = AVAILABLE_TOOLS.get(name)
            if function is None:
                result = f"Error: no such tool '{name}'"
            else:
                try:
                    result = function(**args)
                except Exception as e:
                    result = f"Tool raised an error: {e}"

            if verbose and name == "search_documents":
                # only the "[1] prospectus.pdf, p. 10" label lines, not table rows that also start with "["
                cited = [line for line in str(result).splitlines() if re.match(r"\[\d+\] ", line)]
                print("            returned: " + ("; ".join(cited) if cited else str(result)[:80]))
            messages.append({"role": "tool", "content": str(result), "name": name})

    return f"Stopped: hit the iteration limit of {MAX_ITERATIONS}.", tools_used


# ===============================================================

DEMO_QUESTIONS = [
    ("What is the minimum attendance I need to write the end-semester exam?", "search_documents"),
    ("Which course do we have on Wednesday at 11:00?", "search_documents (a table row)"),
    ("What is the monthly fee for the hostel mess?", "search_documents -> should say 'not covered'"),
    ("What day is it today?", "get_current_time"),
    ("What is 15 plus 27?", "no tool"),
    ("How many days are left until the end-semester examinations begin?",
     "get_current_time AND search_documents - two dependent steps (next month's topic)"),
]


# For the real prospectus (index it first, e.g. into a collection called "prospectus":
#     python 09_build_index.py data\pdfs\prospectus.pdf --collection prospectus
# then simply:  python 12_agent_with_documents.py --prospectus)
PROSPECTUS_QUESTIONS = [
    ("In which semester is the Minor Project and how many credits is it?",
     "search_documents -> ECE498, seventh semester, 3 credits (p. 10)"),
    ("I want to specialise in Embedded Systems. Which electives can I take?",
     "search_documents -> the Embedded Systems basket (p. 12)"),
    ("What textbook is used for Signals and Systems?",
     "search_documents -> Oppenheim, Willsky & Nawab (p. 16)"),
    ("What is the tuition fee for the B.Tech ECE programme?",
     "search_documents -> should say the documents do not cover it"),
    ("What day is it today?", "get_current_time"),
    ("What is 15 plus 27?", "no tool"),
]


def check_ollama():
    """Fail early with a clear message if Ollama is not running or the model is missing."""
    try:
        listed = ollama.list()
    except Exception:
        raise SystemExit("\nCannot reach Ollama. Start it first: open the Ollama app, "
                         "or run  ollama serve  in another terminal, then try again.") from None
    models = getattr(listed, "models", None) or (listed.get("models", []) if isinstance(listed, dict) else [])
    names = set()
    for m in models:
        name = getattr(m, "model", None) or (m.get("model") or m.get("name") if isinstance(m, dict) else None)
        if name:
            names.add(name)
            names.add(name.split(":")[0])
    if names and MODEL not in names and MODEL.split(":")[0] not in names:
        raise SystemExit(f"\nOllama is running but has no model called '{MODEL}'.\n"
                         f"Create it from the Modelfile:   ollama create {MODEL} -f Modelfile\n"
                         f"(Models you have: {', '.join(sorted(names))})")


def main():
    global RETRIEVER
    parser = argparse.ArgumentParser(description="EduAgent with three tools.")
    parser.add_argument("--chat", action="store_true", help="ask your own questions")
    parser.add_argument("--prospectus", action="store_true",
                        help="run the demo questions written for the ECE prospectus")
    parser.add_argument("--collection", default=None,
                        help="which document collection to search, e.g. handbook or prospectus")
    args = parser.parse_args()

    # Which collection to search. --prospectus on its own means the "prospectus" collection.
    collection = args.collection
    if collection is None:
        collection = "prospectus" if args.prospectus else config.COLLECTION_NAME
    if VectorStore(collection).count() == 0:
        pdf = r"data\pdfs\prospectus.pdf" if collection == "prospectus" else r"data\pdfs\sample_handbook.pdf"
        raise SystemExit(
            f"\nThe collection '{collection}' is empty, so there is nothing to search yet.\n"
            f"Build it first (takes a minute or two):\n"
            f"    python 09_build_index.py {pdf} --collection {collection}\n"
            f"Then run this script again.")

    check_ollama()
    RETRIEVER = Retriever(collection)
    print(f"Documents: {RETRIEVER.store.count()} chunks in '{RETRIEVER.store.name}'. Model: {MODEL}\n")

    if args.chat:
        print("Ask a question (blank line quits).")
        while True:
            try:
                question = input("\nYou> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not question:
                break
            answer, used = run(question)
            print(f"EduAgent> {answer}")
        return

    for question, expected in (PROSPECTUS_QUESTIONS if args.prospectus else DEMO_QUESTIONS):
        print("=" * 70)
        print("Q:", question)
        print("   expected:", expected)
        started = time.perf_counter()
        answer, used = run(question)
        print("   tools used:", used if used else "none")
        print(f"A: {answer}")
        print(f"   ({time.perf_counter() - started:.1f} s)\n")


if __name__ == "__main__":
    main()
