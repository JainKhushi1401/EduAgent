"""
03_loop.py  --  Completing the cycle: decide, execute, explain.

02_one_tool.py stopped at the model asking for a tool.
This script actually runs the function and gives the answer back
to the model so it can explain the result.

Those three steps are the agent loop in its simplest form:

    1. DECIDE   the model says which tool it wants
    2. EXECUTE  our code runs the real function
    3. EXPLAIN  the result goes back to the model, which writes the answer

Everything else in the project is this, with more tools and more turns.

Run with:  python 03_loop.py
"""

from datetime import datetime

import ollama

MODEL = "qwen-agent"


def get_current_time():
    return datetime.now().strftime("%A, %d %B %Y, %I:%M %p")


# Maps the name the model uses -> the real Python function
AVAILABLE_TOOLS = {
    "get_current_time": get_current_time,
}

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": (
                "Returns the current date and time. Use this when the user asks "
                "about today's date, the current time, or what day of the week it is."
            ),
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    }
]


def main():
    messages = [{"role": "user", "content": "What day is it today?"}]

    # ---------- STEP 1: the model decides ----------
    print("STEP 1 - asking the model what it wants to do")
    response = ollama.chat(model=MODEL, messages=messages, tools=TOOLS)
    messages.append(response["message"])

    tool_calls = response["message"].get("tool_calls", [])

    if not tool_calls:
        print("The model answered directly, no tool needed:")
        print(response["message"]["content"])
        return

    # ---------- STEP 2: we execute ----------
    print("STEP 2 - running the tool ourselves")
    for call in tool_calls:
        name = call["function"]["name"]
        function = AVAILABLE_TOOLS[name]
        result = function()
        print("   ran {}() -> {}".format(name, result))

        # The result goes back into the conversation as a 'tool' message
        messages.append({"role": "tool", "content": str(result), "name": name})

    # ---------- STEP 3: the model explains ----------
    print("STEP 3 - asking the model to explain the result")
    final = ollama.chat(model=MODEL, messages=messages, tools=TOOLS)

    print()
    print("FINAL ANSWER:")
    print(final["message"]["content"])


if __name__ == "__main__":
    main()
