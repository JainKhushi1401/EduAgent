"""
01_chat.py  --  Does Python talk to Ollama at all?

This is the simplest possible test. No tools, no loop.
If this prints a sentence, your setup is correct.

Run with:  python 01_chat.py
"""

import ollama

MODEL = "qwen-agent"   # the model you created with the Modelfile


def main():
    print("Sending a message to the model...\n")

    response = ollama.chat(
        model=MODEL,
        messages=[
            {"role": "user", "content": "Explain in two sentences what a course prerequisite is."}
        ],
    )

    print("MODEL SAID:")
    print(response["message"]["content"])


if __name__ == "__main__":
    main()
