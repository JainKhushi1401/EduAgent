"""
04_two_tools.py  --  Two tools, so the model has to actually CHOOSE.

This is your "basic web search and stuff" milestone.

With only one tool, the model can't really get it wrong. With two,
it has to decide which one fits the question - and that decision is
the behaviour your whole project depends on.

Note the max_iterations limit. Put that in from day one. An agent
with no iteration cap will loop forever on an ambiguous question.

Run with:  python 04_two_tools.py
"""

from datetime import datetime

import ollama
from ddgs import DDGS

MODEL = "qwen-agent"
MAX_ITERATIONS = 5


# ===============================================================
# THE TOOLS - ordinary Python functions
# ===============================================================

def get_current_time():
    """No arguments. Returns a formatted date/time string."""
    return datetime.now().strftime("%A, %d %B %Y, %I:%M %p")


def web_search(query):
    """Searches DuckDuckGo. No API key needed."""
    try:
        with DDGS() as ddgs:
            hits = list(ddgs.text(query, max_results=3))
    except Exception as e:
        return "Search failed: {}".format(e)

    if not hits:
        return "No results found."

    lines = []
    for h in hits:
        title = h.get("title", "")
        body = h.get("body", "")[:200]
        lines.append("{}: {}".format(title, body))
    return "\n".join(lines)


AVAILABLE_TOOLS = {
    "get_current_time": get_current_time,
    "web_search": web_search,
}


# ===============================================================
# THE TOOL DESCRIPTIONS
# These are what the model reads. If tool selection is bad,
# fix these before blaming the model.
# ===============================================================

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": (
                "Returns the current date and time. Use this for questions about "
                "today's date, the current time, or what day of the week it is."
            ),
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": (
                "Searches the web for current information. Use this for facts about "
                "people, companies, news, recent events, or anything you are not "
                "certain about. Do not use it for simple arithmetic or definitions."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query to send to the search engine",
                    }
                },
                "required": ["query"],
            },
        },
    },
]


# ===============================================================
# THE AGENT LOOP
# ===============================================================

def run(question, verbose=True):
    """
    Runs the reason -> act -> observe loop until the model gives
    a final answer or we hit the iteration limit.

    Returns (answer, tools_used).
    """
    messages = [{"role": "user", "content": question}]
    tools_used = []

    for i in range(MAX_ITERATIONS):
        response = ollama.chat(model=MODEL, messages=messages, tools=TOOLS)
        message = response["message"]
        messages.append(message)

        tool_calls = message.get("tool_calls")

        # No tool wanted -> this is the final answer
        if not tool_calls:
            return message.get("content", ""), tools_used

        for call in tool_calls:
            name = call["function"]["name"]
            args = call["function"].get("arguments") or {}
            tools_used.append(name)

            if verbose:
                print("   [turn {}] calling {}({})".format(i + 1, name, args))

            function = AVAILABLE_TOOLS.get(name)
            if function is None:
                result = "Error: no such tool '{}'".format(name)
            else:
                try:
                    result = function(**args)
                except Exception as e:
                    result = "Tool raised an error: {}".format(e)

            messages.append({"role": "tool", "content": str(result), "name": name})

    return "Stopped: hit the iteration limit of {}.".format(MAX_ITERATIONS), tools_used


# ===============================================================

def main():
    questions = [
        "What day is it today?",                 # should use get_current_time
        "Who is the current CEO of Infosys?",    # should use web_search
        "What is 15 plus 27?",                   # should use NO tool at all
    ]

    for q in questions:
        print("=" * 60)
        print("Q:", q)
        answer, used = run(q)
        print("   tools used:", used if used else "none")
        print("A:", answer)
        print()


if __name__ == "__main__":
    main()
