"""
17_agent.py  --  PART 3, STEP 3: the finished agent in the terminal.

Five tools, the improved retrieval, and a memory for follow-up questions.
(12_agent_with_documents.py stays as it was at mid-semester, for comparison.)

Run with (Ollama running, venv active):
    python 17_agent.py --collection prospectus                 chat (blank line quits, 'new' forgets)
    python 17_agent.py --collection prospectus --demo          a scripted conversation with follow-ups
    python 17_agent.py --collection handbook --demo            the same on the sample handbook
    python 17_agent.py --collection prospectus --mode semantic the mid-sem retrieval, to compare
"""

import argparse

from agent.agent import EduAgent
from retrieval import config
from retrieval.vector_store import VectorStore

DEMO = {
    "prospectus": [
        "In which semester is the Minor Project?",
        "And how many credits is it?",
        "I have done ECE203 and ECE103. Can I take ECE302?",
        "I've completed ECE357, ECE360 and ECE367. How far am I from the Embedded Systems specialisation?",
        "What is the tuition fee for the programme?",
        "What day is it today?",
    ],
    "handbook": [
        "Which course is on Wednesday at 11:00?",
        "Who teaches it?",
        "I have passed CS201 and CS203. Can I register for Operating Systems?",
        "What is the minimum attendance needed for the end-semester exam?",
        "What is the monthly fee for the hostel mess?",
    ],
}


def check_ready(collection, model):
    if VectorStore(collection).count() == 0:
        pdf = "prospectus.pdf" if collection == "prospectus" else "sample_handbook.pdf"
        raise SystemExit(f"\nThe collection '{collection}' is empty. Build it first:\n"
                         f"    python 09_build_index.py data\\pdfs\\{pdf} --collection {collection}")
    try:
        import ollama
        names = {m.model for m in ollama.list().models}
    except Exception:
        raise SystemExit("\nCannot reach Ollama. Open the Ollama app (or run 'ollama serve'), "
                         "then try again.") from None
    if not ({model, model + ":latest"} & names):
        raise SystemExit(f"\nOllama has no model '{model}'. Create it:  ollama create {model} -f Modelfile")


def show(turn):
    for c in turn.tool_calls:
        print(f"   tool: {c['name']}({c['arguments']})  {c['ms']} ms")
    if turn.passages:
        print("   pages retrieved: " + ", ".join(f"p. {p['page_start']}" for p in turn.passages))
    print(f"EduAgent> {turn.answer}")
    print(f"   ({turn.ms / 1000:.1f} s)")


def main():
    parser = argparse.ArgumentParser(description="EduAgent: five tools and follow-up questions.")
    parser.add_argument("--collection", default=config.COLLECTION_NAME, help="e.g. prospectus or handbook")
    parser.add_argument("--mode", default=config.RETRIEVAL_MODE, choices=config.RETRIEVAL_MODES)
    parser.add_argument("--demo", action="store_true", help="run the scripted conversation")
    args = parser.parse_args()

    check_ready(args.collection, config.LLM_MODEL)
    agent = EduAgent(args.collection, mode=args.mode, verbose=True)
    db = agent.course_db
    print(f"\nDocuments: {', '.join(agent.documents)} ({len(agent.retriever.chunks)} chunks, retrieval: {args.mode})")
    print(f"Course database: {db['document'] + ' (' + str(len(db['courses'])) + ' courses)' if db else 'none'}")
    print(f"Model: {config.LLM_MODEL}\n")

    if args.demo:
        script = DEMO.get(args.collection, DEMO["prospectus"])
        for q in script:
            print("=" * 78)
            print(f"You> {q}")
            show(agent.ask(q))
        return

    print("Ask a question. Blank line quits; type 'new' to start a new conversation.")
    while True:
        try:
            q = input("\nYou> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q:
            break
        if q.lower() == "new":
            agent.reset()
            print("(conversation forgotten)")
            continue
        show(agent.ask(q))


if __name__ == "__main__":
    main()
