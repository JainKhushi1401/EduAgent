# EduAgent – complete code (Parts 1, 2 and 3)

ECE498 Minor Project, Shiv Nadar University · Daran Ranjjan K R (2310110094), Khushi Jain (2310110148) · Supervisor: Prof. Kumar Saurav

An academic assistant that runs entirely on the laptop: **Qwen2.5-7B** (via Ollama, custom model `qwen-agent`) chooses between **five tools** and answers only from the programme documents, citing pages.

## Run order

| # | File | What it does | Needs Ollama | Needs embedding model |
|---|---|---|:-:|:-:|
| **Part 1 – the agent (week 1)** |||||
| 01–05 | `01_chat.py` … `05_reliability.py` | chat, one tool, the loop, two tools, tool-choice reliability | ✔ | |
| **Part 2 – document search (until mid-sem)** |||||
| 06 | `06_parse_pdf.py` | PDF → text per page (tables as rows) | | |
| 07 | `07_chunk_text.py` | pages → overlapping chunks | | |
| 08 | `08_what_is_an_embedding.py` | what a vector is | | ✔ |
| 09 | `09_build_index.py` | parse + chunk + embed + store in ChromaDB | | ✔ |
| 10 | `10_search.py` | search by meaning (`--mode` for Part 3 search) | | ✔ |
| 11 | `11_evaluate_retrieval.py` | Hit@k / MRR, keyword vs semantic | | ✔ |
| 12 | `12_agent_with_documents.py` | the mid-sem agent (3 tools) | ✔ | ✔ |
| **Part 3 – after mid-sem** |||||
| 13 | `13_compare_retrieval.py` | keyword / semantic / hybrid / +codes / +re-ranker, side by side | | ✔ |
| 14 | `14_build_course_db.py` | course tables → `data/courses/<pdf>.json` + consistency report | | |
| 15 | `15_try_course_tools.py` | see what the eligibility and progress tools return | | |
| 16 | `16_test_course_tools.py` | hand-checked cases for tools 4 and 5 (target 100%) | | |
| 17 | `17_agent.py` | the finished agent: 5 tools + follow-up questions | ✔ | ✔ |
| 18 | `18_test_agent.py` | tool choice, answers, multi-turn conversations | ✔ | ✔ |
| 19 | `19_evaluate_answers.py` | are the final answers right? (+ CSV for a human check) | ✔ | ✔ |
| 20 | `20_web_app.py` | the web app (Gradio): chat, page links, tool panel, ratings | ✔ | ✔ |
| 21 | `21_analyse_feedback.py` | classmates' ratings → numbers + blind test set | | |

The full step-by-step instructions are in **EduAgent_Part3_Implementation_Guide.pdf**.

## Folders

```
retrieval/   Part 2 pipeline + Part 3 hybrid search (hybrid.py) and re-ranker (reranker.py)
agent/       Part 3: course database + tools 4/5 (course_db.py), all tools (tools.py),
             the agent with memory (agent.py), answer checks (scoring.py)
data/pdfs/       the PDFs (sample_handbook.pdf, prospectus.pdf)
data/eval/       test sets: retrieval (…_eval.json), answer keys, tool cases, agent tests
data/courses/    written by 14_ (and the prerequisites sheet you fill in)
data/feedback/   written by the web app (ratings.jsonl)
docs/            setup guide (week 1), week 2 and prospectus guides, classmate study protocol
results/         every evaluation run is saved here
chroma_db/       the vector database (built by 09_)
```

## Changed files compared with the mid-sem code

`retrieval/config.py` (new settings), `retrieval/chunker.py` (table-aware chunks), `07_`, `09_` (`--plain-chunks`), `10_` (`--mode`), `12_` (clearer Ollama error). Everything else in Part 2 is unchanged; Part 3 files are new.
