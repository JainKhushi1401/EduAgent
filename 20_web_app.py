"""
20_web_app.py  --  PART 3, STEP 4: EduAgent in the browser.

A page with three parts, so anyone watching can follow what the agent does:

    left    the chat (follow-up questions work; "New conversation" forgets)
    right   SOURCES   - every page the answer used, as a link that opens the
                        PDF at exactly that page
            WHAT THE AGENT DID - each tool call: name, arguments, time, and the
                        start of what the tool returned
    below   RATE THIS ANSWER - for the classmates' evaluation; every rating is
            appended to data/feedback/ratings.jsonl (analyse with 21_analyse_feedback.py)

Built with Gradio: a Python library that turns Python functions into a web
page. No HTML or JavaScript to write; it runs on this laptop only.

Run with (Ollama running, venv active):
    python 20_web_app.py --collection prospectus
then open  http://127.0.0.1:7860  in a browser.
    python 20_web_app.py --collection handbook           the sample handbook
    python 20_web_app.py --collection prospectus --lan   let classmates on the same Wi-Fi open it
"""

import argparse
import html
import json
import threading
import uuid
from datetime import datetime
from urllib.parse import quote

import gradio as gr

from agent.agent import EduAgent
from retrieval import config

FEEDBACK = config.DATA_DIR / "feedback" / "ratings.jsonl"

EXAMPLES = {
    "prospectus": [
        "In which semester is the Minor Project, and how many credits is it?",
        "I have done ECE203 and ECE103. Can I take ECE302?",
        "I've completed ECE357, ECE360 and ECE367. How far am I from the Embedded Systems specialisation?",
        "Which elective is about solar panels?",
        "What is the tuition fee?",
    ],
    "handbook": [
        "Which course is on Wednesday at 11:00?",
        "I have passed CS201 and CS203. Can I register for Operating Systems?",
        "How many classes can I skip before I'm barred from the final exam?",
        "What is the monthly fee for the hostel mess?",
    ],
}

CSS = """
.small {font-size: 0.86rem;}
.src a {font-weight: 600;}
.steps code {white-space: pre-wrap;}
footer {display: none !important;}
"""


def pdf_link(source, page):
    """URL that opens the PDF at a page (browsers' PDF viewers understand #page=N)."""
    path = (config.PDF_DIR / source).resolve().as_posix()
    return f"/gradio_api/file={quote(path)}#page={page}"


def sources_markdown(turn):
    if turn is None:
        return "*Ask a question - the pages used will appear here.*"
    lines = []
    if turn.cited_pages:
        doc = turn.passages[0]["source"] if turn.passages else None
        if doc is None and turn.tool_calls:
            doc = next((d for d in AGENT.documents), None)
        if doc:
            links = " · ".join(f"[p. {p}]({pdf_link(doc, p)})" for p in turn.cited_pages)
            lines.append(f"**Pages cited in the answer:** {links}")
    if turn.passages:
        lines.append("\n**Passages the agent read** (click to open the PDF at that page):")
        for i, p in enumerate(turn.passages, start=1):
            snippet = " ".join(p["text"].split())[:180]
            score = ""
            if p.get("rerank_score") is not None:
                score = f" · relevance {p['rerank_score']:.2f}"
            elif p.get("similarity") is not None:
                score = f" · similarity {p['similarity']:.2f}"
            pages = (f"p. {p['page_start']}" if p["page_start"] == p["page_end"]
                     else f"pp. {p['page_start']}-{p['page_end']}")
            lines.append(f"{i}. [{p['source']}, {pages}]({pdf_link(p['source'], p['page_start'])})"
                         f" - *{html.escape(p.get('section') or '')[:60]}*{score}  \n"
                         f"<span class='small'>{html.escape(snippet)}...</span>")
    if not lines:
        lines.append("*No document pages were used for this answer.*")
    return "\n".join(lines)


def steps_markdown(turn):
    if turn is None:
        return "*Each tool call will be listed here.*"
    if not turn.tool_calls:
        return f"No tool called - the model answered by itself. ({turn.ms / 1000:.1f} s)"
    lines = []
    for i, c in enumerate(turn.tool_calls, start=1):
        args = json.dumps(c["arguments"], ensure_ascii=False)
        preview = c["result"][:350].replace("```", "'''")
        lines.append(f"**{i}. `{c['name']}`** {args} - {c['ms']} ms\n```text\n{preview}"
                     f"{' ...' if len(c['result']) > 350 else ''}\n```")
    lines.append(f"Total time: {turn.ms / 1000:.1f} s")
    return "\n".join(lines)


# ======================================================================
# The agent (loaded once) and the callbacks
# ======================================================================

AGENT = None
LOCK = threading.Lock()        # one question at a time: the laptop runs one model


def respond(message, chat, history, last):
    message = (message or "").strip()
    if not message:
        return "", chat, history, last, gr.update(), gr.update()
    with LOCK:
        AGENT.history = list(history)          # this browser tab's own conversation
        turn = AGENT.ask(message)
        history = list(AGENT.history)
    chat = chat + [{"role": "user", "content": message}, {"role": "assistant", "content": turn.answer}]
    return "", chat, history, turn, sources_markdown(turn), steps_markdown(turn)


def new_conversation():
    return [], [], None, sources_markdown(None), steps_markdown(None), "Conversation cleared."


def save_rating(last, rater, correct, page_ok, useful, comment, session):
    if last is None:
        return "Ask a question first, then rate the answer."
    if not correct:
        return "Please choose whether the answer was correct."
    FEEDBACK.parent.mkdir(parents=True, exist_ok=True)
    record = {"time": datetime.now().isoformat(timespec="seconds"), "session": session,
              "rater": (rater or "").strip() or "anonymous", "collection": COLLECTION, "mode": MODE,
              "correct": correct, "page_supports": page_ok, "usefulness": useful,
              "comment": (comment or "").strip(), **last.as_dict()}
    with open(FEEDBACK, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return f"Saved - thank you! ({datetime.now().strftime('%H:%M:%S')})"


def build_ui(collection):
    db = AGENT.course_db
    info = (f"Documents: **{', '.join(AGENT.documents)}** · {len(AGENT.retriever.chunks)} passages · "
            f"retrieval: {MODE} · model: {config.LLM_MODEL}"
            + (f" · course database: {len(db['courses'])} courses" if db else ""))
    with gr.Blocks(title="EduAgent") as demo:
        gr.Markdown("# EduAgent\nAsk about courses, credits, syllabi and rules. Answers come only from the "
                    f"programme documents and cite their pages.  \n<span class='small'>{info}</span>")
        history = gr.State([])
        last = gr.State(None)
        session = gr.State(lambda: uuid.uuid4().hex[:8])
        with gr.Row():
            with gr.Column(scale=3):
                chat = gr.Chatbot(height=470, label="Conversation", buttons=["copy"])
                with gr.Row():
                    box = gr.Textbox(placeholder="Type a question and press Enter", scale=5, show_label=False)
                    send = gr.Button("Send", variant="primary", scale=1)
                clear = gr.Button("New conversation", size="sm")
                gr.Examples(EXAMPLES.get("handbook" if "handbook" in collection else "prospectus"), inputs=box)
            with gr.Column(scale=2):
                with gr.Accordion("Sources", open=True):
                    sources = gr.Markdown(sources_markdown(None), elem_classes=["src"])
                with gr.Accordion("What the agent did", open=True):
                    steps = gr.Markdown(steps_markdown(None), elem_classes=["steps"])
        with gr.Accordion("Rate this answer (classmate evaluation)", open=False):
            with gr.Row():
                rater = gr.Textbox(label="Your rater code (e.g. R07)", scale=1)
                correct = gr.Radio(["Correct", "Partly correct", "Wrong", "Don't know"],
                                   label="Was the answer correct?", scale=2)
                page_ok = gr.Radio(["Yes", "No", "No page cited"], label="Does the cited page support it?", scale=2)
                useful = gr.Slider(1, 5, value=3, step=1, label="How useful? (1-5)", scale=1)
            comment = gr.Textbox(label="Comment (optional)", lines=1)
            rate = gr.Button("Save rating")
            status = gr.Markdown("")

        outputs = [box, chat, history, last, sources, steps]
        box.submit(respond, [box, chat, history, last], outputs)
        send.click(respond, [box, chat, history, last], outputs)
        clear.click(new_conversation, None, [chat, history, last, sources, steps, status])
        rate.click(save_rating, [last, rater, correct, page_ok, useful, comment, session], status)
    return demo


def main():
    global AGENT, COLLECTION, MODE
    parser = argparse.ArgumentParser(description="EduAgent web app.")
    parser.add_argument("--collection", default="prospectus")
    parser.add_argument("--mode", default=config.RETRIEVAL_MODE, choices=config.RETRIEVAL_MODES)
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--lan", action="store_true", help="also reachable from other devices on this network")
    args = parser.parse_args()
    COLLECTION, MODE = args.collection, args.mode

    print("Loading EduAgent (embedding model, re-ranker, course database) ...")
    AGENT = EduAgent(args.collection, mode=args.mode)
    demo = build_ui(args.collection)
    gr.set_static_paths(paths=[config.PDF_DIR])
    demo.launch(server_name="0.0.0.0" if args.lan else "127.0.0.1", server_port=args.port,
                allowed_paths=[str(config.PDF_DIR)], theme=gr.themes.Soft(), css=CSS, inbrowser=not args.lan)


COLLECTION, MODE = "prospectus", config.RETRIEVAL_MODE

if __name__ == "__main__":
    main()
