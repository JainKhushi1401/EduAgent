"""
02_one_tool.py  --  What does a tool call actually look like?

This is the most important script of week 1. It does NOT run the tool.
It only shows you what the model produces when it wants a tool used.

Read the printed JSON carefully. You will see that the model did not
tell you the time. It produced a REQUEST asking for get_current_time
to be called. Nothing executed.

That is the single most important fact about how agents work:
    the model only ever produces text
    your code does the executing

Run with:  python 02_one_tool.py
"""

import json
from datetime import datetime

import ollama

MODEL = "qwen-agent"


# ---------------------------------------------------------------
# This is a completely ordinary Python function.
# The model can never run it. Only we can.
# ---------------------------------------------------------------
def get_current_time():
    return datetime.now().strftime("%A, %d %B %Y, %I:%M %p")


# ---------------------------------------------------------------
# This is the DESCRIPTION of that function, written in the format
# the model understands. The model reads this and decides whether
# the tool is relevant.
#
# The "description" field is the single biggest lever you have over
# whether the model picks the right tool. Vague description = bad
# tool selection.
# ---------------------------------------------------------------
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": (
                "Returns the current date and time. Use this when the user asks "
                "about today's date, the current time, or what day of the week it is."
            ),
            "parameters": {
                "type": "object",
                "properties": {},   # this tool takes no arguments
                "required": [],
            },
        },
    }
]


def main():
    messages = [{"role": "user", "content": "What day is it today?"}]

    response = ollama.chat(model=MODEL, messages=messages, tools=TOOLS)

    print("=" * 60)
    print("RAW MODEL OUTPUT")
    print("=" * 60)
    print(json.dumps(response["message"], indent=2, default=str))
    print()

    tool_calls = response["message"].get("tool_calls")

    if tool_calls:
        print("SUCCESS - the model asked for a tool.")
        for call in tool_calls:
            print("   It wants to call:", call["function"]["name"])
            print("   With arguments:  ", call["function"].get("arguments", {}))
        print()
        print("Notice: the time was NOT answered. The model only asked.")
        print("Running the function is our job - see 03_loop.py")
    else:
        print("NO TOOL CALL - the model answered directly instead:")
        print(response["message"].get("content"))
        print()
        print("If this happens, the tool description is probably too vague.")


if __name__ == "__main__":
    main()
