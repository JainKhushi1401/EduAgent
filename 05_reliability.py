"""
05_reliability.py  --  The actual week 1 deliverable.

Anyone can install Ollama. What your professor will care about is
whether you MEASURED something.

This runs a fixed set of questions where you already know which tool
should fire, and counts how often the model got it right.

That number decides whether a 7B model is good enough for the project:

    90% or above   ->  fine, carry on as planned
    70% to 90%     ->  workable, improve the tool descriptions
    below 70%      ->  real problem, try a bigger model or redesign

Run with:  python 05_reliability.py
(Takes a few minutes - each case is a full model call, some with search.)
"""

import time
from datetime import datetime

import ollama
from ddgs import DDGS

MODEL = "qwen-agent"
MAX_ITERATIONS = 5


# ===============================================================
# Same tools as 04. Duplicated on purpose so this file runs
# standalone - a filename starting with a digit cannot be imported
# normally in Python.
# ===============================================================

def get_current_time():
    return datetime.now().strftime("%A, %d %B %Y, %I:%M %p")


def web_search(query):
    try:
        with DDGS() as ddgs:
            hits = list(ddgs.text(query, max_results=3))
    except Exception as e:
        return "Search failed: {}".format(e)
    if not hits:
        return "No results found."
    return "\n".join(
        "{}: {}".format(h.get("title", ""), h.get("body", "")[:200]) for h in hits
    )


AVAILABLE_TOOLS = {
    "get_current_time": get_current_time,
    "web_search": web_search,
}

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
                    "query": {"type": "string", "description": "The search query"}
                },
                "required": ["query"],
            },
        },
    },
]


def run(question):
    messages = [{"role": "user", "content": question}]
    tools_used = []

    for _ in range(MAX_ITERATIONS):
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
            function = AVAILABLE_TOOLS.get(name)
            if function is None:
                result = "Error: no such tool"
            else:
                try:
                    result = function(**args)
                except Exception as e:
                    result = "Tool error: {}".format(e)
            messages.append({"role": "tool", "content": str(result), "name": name})

    return "Hit iteration limit.", tools_used


# ===============================================================
# TEST CASES
# Second value is the tool that SHOULD fire. None means the model
# should answer directly without any tool.
#
# Add more of your own - 20 cases is better than 10.
# ===============================================================

CASES = [
    ("What day is it today?",                        "get_current_time"),
    ("What's the time right now?",                   "get_current_time"),
    ("What is today's date?",                        "get_current_time"),
    ("Tell me the current day of the week.",         "get_current_time"),
    ("What month are we in?",                        "get_current_time"),
    ("Who won the last cricket world cup?",          "web_search"),
    ("What is the latest version of Python?",        "web_search"),
    ("Find recent news about AI regulation.",        "web_search"),
    ("Who is the CEO of Tata Motors?",               "web_search"),
    ("What is the population of Dehradun?",          "web_search"),
    ("What is 15 plus 27?",                          None),
    ("Explain what a variable is in programming.",   None),
    ("Write a one line python function that adds two numbers.", None),
    ("What does the word 'prerequisite' mean?",      None),
]


def main():
    print("Running {} test cases against {}\n".format(len(CASES), MODEL))

    correct = 0
    failures = []

    for i, (question, expected) in enumerate(CASES, start=1):
        answer, used = run(question)
        actual = used[0] if used else None

        ok = (actual == expected)
        if ok:
            correct += 1
            mark = "PASS"
        else:
            mark = "FAIL"
            failures.append((question, expected, actual))

        print("{:>2}. [{}] {}".format(i, mark, question))
        print("      expected: {}   got: {}".format(expected, actual))

        time.sleep(1)   # DuckDuckGo rate-limits rapid requests

    total = len(CASES)
    pct = 100.0 * correct / total

    print()
    print("=" * 60)
    print("TOOL SELECTION ACCURACY:  {}/{}  =  {:.0f}%".format(correct, total, pct))
    print("=" * 60)

    if failures:
        print("\nFailures worth looking at:")
        for q, exp, act in failures:
            print("  - '{}'".format(q))
            print("      expected {}, got {}".format(exp, act))
        print("\nBefore blaming the model, try rewriting the tool descriptions")
        print("to include the exact phrasing these questions use.")

    print("\nWrite this number down. It is your week 1 result.")


if __name__ == "__main__":
    main()
