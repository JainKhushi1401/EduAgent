# EduAgent Week 2: PDF → Vector Database

**Machine:** the same laptop (RTX 3050, 6 GB)
**Time needed:** about 60–90 minutes, most of it downloading (packages about 0.7 GB, embedding model about 1.3 GB)
**Goal:** a PDF is parsed *with page numbers*, cut into overlapping chunks, turned into vectors with **BAAI/bge-large-en-v1.5**, stored in **ChromaDB**, searched by meaning, and **measured** against a keyword baseline.

Same rule as week 1: work through this in order, and every part ends with a **checkpoint**. Don't move on until it passes.

---

## The pipeline you are building

```
                 STEP 1            STEP 2                 STEP 3                STEP 4
 PDF  ──────►  parse  ──────►  chunk  ──────────►  embed  ──────────►  store in ChromaDB
              (06)            (07)                (08)                (09 does 1-4 in one go)
              text per page   ≤1000 characters,   1024 numbers         chroma_db/ folder on disk
              + page number   200 overlap,        per chunk            (vectors + text + page nos.)
                              section + pages

                 STEP 5                                         STEP 6
 question ──►  embed the question ──► nearest chunks ──►  measure it (11)  ──►  third tool for the agent (12)
              (10)                    + page numbers        Hit@k, MRR vs         search_documents
                                                            keyword search
```

Each numbered script introduces exactly **one** new idea, like 01–05 did. The reusable code lives in the `retrieval/` folder (Python cannot import files whose names start with a digit).

---

## Part 0 — What you received and where it goes

Copy everything into your existing project folder `C:\Users\hp\eduagent`, next to `01_chat.py`…`05_reliability.py`:

```
eduagent\
│  01_chat.py … 05_reliability.py      (week 1, unchanged)
│  Modelfile                           (unchanged)
│  requirements.txt                    ← REPLACE the old one (3 new packages)
│  WEEK2_GUIDE.md                      ← this file
│  06_parse_pdf.py                     STEP 1  PDF → text per page
│  07_chunk_text.py                    STEP 2  pages → overlapping chunks
│  08_what_is_an_embedding.py          STEP 3  what a vector looks like
│  09_build_index.py                   STEPS 1-4  PDF → ChromaDB
│  10_search.py                        STEP 5  search by meaning
│  11_evaluate_retrieval.py            STEP 6  the measurement (week 2 deliverable)
│  12_agent_with_documents.py          STEP 7  the retriever as the agent's 3rd tool
│
├─ retrieval\                          shared code, one file per pipeline stage
│     config.py                        ← ALL settings (chunk size, model, top-k…) in one place
│     pdf_parser.py  chunker.py  embedder.py  vector_store.py  retriever.py
│     keyword_search.py  evaluation.py  __init__.py
│
└─ data\
   ├─ pdfs\sample_handbook.pdf         a 12-page SYNTHETIC programme handbook (fictional)
   └─ eval\sample_handbook_eval.json   33 test questions with known answers
```

**Why a synthetic handbook?** We asked Prof. Saurav whether we may use the real prospectus. Until that is settled, this fictional handbook has the same kinds of content (rules, credit tables, an academic calendar, a class timetable), so the whole pipeline can be built and measured now. Swapping in the real PDF later is Part 9.

**Checkpoint:** `dir` shows the new scripts, the `retrieval` folder and the `data` folder.

---

## Part 1 — Install the new packages

Open Command Prompt:

```
cd C:\Users\hp\eduagent
venv\Scripts\activate
pip install -r requirements.txt
```

This adds three packages (plus their dependencies, about 0.7 GB in total):

| Package | What it does for us |
|---|---|
| `pdfplumber` | reads PDFs character by character, finds tables |
| `sentence-transformers` | runs the embedding model locally (pulls in PyTorch) |
| `chromadb` | the vector database, stored in a folder on disk |

Expect 10–20 minutes on college Wi-Fi.

> **PyTorch will be the CPU-only version. That is intentional.** qwen-agent already uses about 5.5 GB of the 6 GB GPU. bge-large needs about 1.3 GB more, so putting it on the GPU would push something off the GPU: the same silent slow-down we found with the context window in week 1. The embedding model runs on the CPU and the GPU stays with the LLM. (Part 10 covers the optional GPU speed-up for indexing.)

**Checkpoint:**

```
pip list
```

shows `pdfplumber`, `sentence-transformers`, `chromadb` and `torch`.

---

## Part 2 — Step 1: parse the PDF

```
python 06_parse_pdf.py
```

A PDF does not store paragraphs. It stores characters with x/y positions, fonts and sizes. This script rebuilds readable text page by page and keeps the page number with every page. That page number is what later lets EduAgent say "see p. 7".

You should see:

```
Pages: 12   characters: 20,107   tables: 10
Removed as running header/footer (repeated on most pages):
    b.tech programme handbook #–# | synthetic document for eduagent testing page #
    sample institute of technology – department of computer science and engineering
```

followed by page 2 in full. Now look at the timetable page:

```
python 06_parse_pdf.py --show 11
```

Each timetable row has become **one self-contained line**:

```
Day: Wednesday; 09:00–09:55: CS303 Computer Networks; 10:00–10:55: CS301 Operating Systems; 11:00–11:55: CS307 Compiler Design; ...
```

This is deliberate. A chunk may contain only part of a table, so every row repeats its column headers and still makes sense on its own.

**Checkpoint, all four must be true:**

| Check | What you want |
|---|---|
| Page count | 12, matching the PDF viewer |
| Header/footer | the two repeated lines are listed as removed |
| Headings | section titles appear as `# 5.2 Minimum attendance` |
| Tables | rows read like the example above, not jumbled words |

The output is saved in `data\parsed\sample_handbook.json`. Open it and read a page or two. **Everything later depends on this text.** If it is wrong here, no embedding model can fix it.

---

## Part 3 — Step 2: cut the pages into chunks

```
python 07_chunk_text.py
```

Why chunk at all?
1. The embedding model reads **at most 512 tokens**. Anything longer is silently cut off.
2. qwen-agent has an **8,192-token** context (our week-1 constraint). It can take a few passages, not a whole prospectus.
3. A vector for one short passage about **one** topic is sharper than a vector for a page that mixes five.

Why overlap? If an answer sits right on a chunk boundary, it would be split in half. With 200 characters of overlap, any sentence shorter than that appears **whole** in at least one chunk.

You should see:

```
Settings: size=1000 characters, overlap=200 characters
Chunks: 49   from 12 pages   (sections found: 47)
Length in characters: min 100, average 419, max 946
```

Then a list of every chunk with its pages and section, and an **overlap demonstration**: three rows of the academic calendar appear at the end of one chunk and again at the start of the next, marked `[[ ]]` (183 characters).

Chunks never cross a section heading, so each chunk stays on one topic. A chunk that continues a section starts with that section's heading, so it still says what it is about.

**Checkpoint:** 49 chunks; the overlap block shows the same calendar rows in both chunks; every chunk has a page number.

> Try `python 07_chunk_text.py --size 500 --overlap 100` and watch the count go up. Part 10 turns this into a measured experiment.

---

## Part 4 — Step 3: see what an embedding is

```
python 08_what_is_an_embedding.py
```

**The first run downloads bge-large-en-v1.5 (about 1.3 GB)** into your user folder (`C:\Users\hp\.cache\huggingface`). Later runs load it from disk in a few seconds.

In week 1, `02_one_tool.py` showed that a tool call is just text. This script shows the same kind of fact for retrieval: **an embedding is just a list of 1,024 numbers.** You will see the first few numbers and the vector's length, which is exactly 1.0 because we normalise every vector, so cosine similarity becomes a dot product.

Then comes the important part. The question

> *How many classes can I skip before I'm barred from the final exam?*

is compared with three handbook sentences:

| Sentence | Words shared with the question |
|---|---|
| attendance rule ("at least 75% attendance… end-semester examination") | **none** |
| library opening hours | none |
| minor-project evaluation ("…a **final** evaluation…") | **final** |

Keyword matching would pick the project sentence because it shares a word. **Look at which sentence the embedding scores highest.** It should be the attendance rule: right on meaning, with no words in common. That is the whole reason we use embeddings.

**Checkpoint:** "Vector: 1024 numbers", length 1.0000, and the attendance rule ranks first.

> If the attendance rule does not rank first, write that down. It is a finding, and 11 will tell you whether it is a one-off.

---

## Part 5 — Step 4: build the vector database

```
python 09_build_index.py
```

This runs steps 1–4 in one go: parse → chunk → embed every chunk → store in ChromaDB. It also checks that no chunk is longer than the 512 tokens the model can read.

Embedding 49 chunks with bge-large **on the CPU** takes roughly one to a few minutes, depending on your processor. You only do this once per document: the vectors are saved in the `chroma_db` folder, and the agent only reads them.

At the end:

```
SUMMARY
Embedding model:        BAAI/bge-large-en-v1.5 (1024 numbers per vector)
...
Chunks in collection:   49  ('eduagent_docs')

Smoke test: "What is the minimum attendance required to write the end-semester exam?"
   best match: sample_handbook.pdf, p. 7, ...
```

**Checkpoint:** 49 chunks in the collection, no "longer than the model can read" warning, and the smoke test's best match is on **p. 7**.

**Write down:** the embedding time and chunks per second. That is your indexing speed on this laptop.

> Re-running 09 is safe. It deletes that PDF's old chunks first, so you never get duplicates. `--reset` empties the whole collection.

---

## Part 6 — Step 5: search by meaning

```
python 10_search.py
```

Type questions and press Enter (a blank line quits). Try these:

```
what is the fine for returning a library book late?
can I get extra attendance if I was sick?
which course is on Wednesday at 11?
who teaches computer networks?
```

Every result shows its similarity, PDF, **page** and section. Now compare against keyword search:

```
python 10_search.py --compare
```

Each question now also shows BM25 keyword results. Look for questions where the two methods disagree. Those are the interesting cases for the presentation.

**Checkpoint:** answers come back with page numbers, and each query takes well under a second (the time is printed).

---

## Part 7 — Step 6: measure it (the week 2 deliverable)

As in week 1, anyone can make a demo work once. **Measuring** is what makes it project work.

`data\eval\sample_handbook_eval.json` holds **33 questions whose answers we already know**:

| Type | How many | What it tests |
|---|---|---|
| direct | 8 | uses the handbook's own wording |
| paraphrase | 12 | everyday wording ("skip classes", "doctor's note", "ChatGPT") |
| table | 8 | the answer is in a table row (timetable, grades, calendar, courses) |
| unanswerable | 5 | not in the handbook at all (hostel mess fee, placements…) |

A retrieved chunk counts as **relevant** only if it is on the right page **and** contains the known answer phrase. "Right page, wrong paragraph" does not count.

**7.1 — The baseline first (no embedding model needed):**

```
python 11_evaluate_retrieval.py --keyword-only
```

You should get **exactly** these numbers. Keyword search is pure arithmetic, so it is identical on every machine:

```
Keyword Hit@1                               : 18/28 (64%)
Keyword Hit@3                               : 23/28 (82%)
Keyword Hit@5                               : 24/28 (86%)
Keyword MRR                                 : 0.74
Keyword Hit@3 direct / paraphrase / table   : 8/8, 7/12, 8/8
```

Read this before going on. Keyword search is **perfect on direct and table questions** (they share exact words like "B+", "Wednesday", "CS301") and **weak on paraphrased ones** (7 of 12). That gap is what semantic search is supposed to close.

**7.2 — Semantic vs keyword:**

```
python 11_evaluate_retrieval.py
```

You get a per-question table (the rank of the first relevant chunk for each method), then:
- **Hit@1 / Hit@3 / Hit@5 and MRR** for both methods, side by side
- **Hit@3 by question type**: does semantic search win on paraphrases? Does it lose anything on tables?
- **Best-match similarity** for answerable vs unanswerable questions, and a suggested threshold below which the agent should say "not found"
- the questions semantic search **missed**, with where its best match came from
- a block headed **NUMBERS FOR THE SLIDES AND REPORT**

**Write down the whole NUMBERS block.** Those values go into the highlighted cells of the mid-sem report and slides.

**What the result means:**

| Semantic Hit@3 | Verdict |
|---|---|
| 85% or more | Good. Build the agent tool on it (Part 8). |
| 70–85% | Workable. Look at the misses. Chunk size and parsing are the usual causes. |
| Below 70% | A real problem. Check parsing first (06), then try other chunk sizes (Part 10). |

If the suggested threshold looks sensible (answerable questions clearly above, unanswerable below), put it in `retrieval\config.py` as `MIN_SIMILARITY`. Results are also saved in `results\` as JSON and CSV (open the CSV in Excel).

**Checkpoint:** you have both columns of numbers written down and have looked at every miss.

> **Be honest about what this shows.** The 33 questions were written together with the synthetic handbook, so treat this as a check that the pipeline works, not as proof that EduAgent works on real documents. The real test is Part 9, with questions written *before* looking at the chunks.

---

## Part 8 — Step 7 (after Part 7 passes): the agent's third tool

Make sure Ollama is running (llama icon in the system tray), then:

```
python 12_agent_with_documents.py
```

The week-1 agent loop is unchanged. It now has a third tool, `search_documents`, wrapped exactly like `get_current_time` and `web_search`. The model still only produces text ("call search_documents with query X"). **Our code** runs the search and hands back the top 4 chunks with page numbers, and the model writes the answer with citations.

Six demo questions run:

| Question | Should use |
|---|---|
| minimum attendance for the end-semester exam | `search_documents`, answer cites p. 7 |
| course on Wednesday at 11:00 | `search_documents` (a table row, p. 11) |
| hostel mess fee | `search_documents`, then says the documents don't cover it |
| what day is it today | `get_current_time` |
| 15 plus 27 | no tool |
| days left until the end-semester exams | `get_current_time` **and** `search_documents`: two dependent steps |

The last one is a preview of the next phase: can a 7B model plan two dependent tool calls? Whatever happens, write it down.

To ask your own questions: `python 12_agent_with_documents.py --chat`

While it runs, `nvidia-smi` should show only the LLM on the GPU, with the embedding model on the CPU.

**Checkpoint:** the document questions call `search_documents` and the answers cite pages.

> The `web_search` description in 12 is written along the lines of our week-1 fix. If your exact revised wording differs, paste yours in.

---

## Part 9 — Using the real prospectus (once approved)

1. Put the PDF in `data\pdfs\`, e.g. `data\pdfs\prospectus.pdf`
2. **Inspect the parsing first:** `python 06_parse_pdf.py data\pdfs\prospectus.pdf`
   - pages flagged "no text layer" are scans; they need OCR, which we don't do yet
   - two-column pages and complicated tables are the usual trouble spots, so look at them with `--show N`
3. Index it: `python 09_build_index.py data\pdfs\prospectus.pdf` (or `--all` for every PDF in the folder)
4. Write a test set, `data\eval\prospectus_eval.json`, in the same format:

```json
{
  "document": "prospectus.pdf",
  "questions": [
    {"id": "Q01", "category": "direct",
     "question": "What is the minimum CGPA for a minor degree?",
     "answer": "7.5",
     "evidence": ["minimum cgpa of 7.5"],
     "pages": [14]},
    {"id": "U01", "category": "unanswerable",
     "question": "What is the hostel mess fee?",
     "answer": null, "evidence": [], "pages": []}
  ]
}
```

   - `evidence` is 3–8 words copied from the text **as 06 prints it** (not from the PDF viewer, since extraction can differ slightly). A chunk counts as relevant if it contains any one of the phrases.
   - `pages` is optional. If you leave it empty, the evidence alone decides.
   - **Write the questions before looking at the chunks**, and have each of you write questions for sections the other one parsed. Otherwise the test set is biased towards what already works.
   - Aim for 30+ questions, including at least 5 unanswerable ones and plenty of paraphrases.
5. Measure: `python 11_evaluate_retrieval.py --tests data\eval\prospectus_eval.json`

---

## Part 10 — Experiments worth running (each is one or two commands)

These turn "we built it" into "we chose it for a measured reason". Each one makes a good table in the report.

| Experiment | Commands |
|---|---|
| **Chunk size** 500 vs 1000 vs 1500 | `python 09_build_index.py --collection size500 --size 500 --overlap 100` then `python 11_evaluate_retrieval.py --collection size500` (repeat with 1500 / 300) |
| **Query instruction** on vs off | `python 11_evaluate_retrieval.py --no-instruction` and compare with the normal run |
| **Model size** large vs base vs small | in `retrieval\config.py` set `EMBED_MODEL = "BAAI/bge-base-en-v1.5"`, then `python 09_build_index.py --collection base --reset` and `python 11_evaluate_retrieval.py --collection base`. Record Hit@3 **and** indexing time: is large worth it on a CPU? |
| **Top-k for the agent** | `TOP_K` in config.py: 3, 4 or 6 chunks. More chunks give a better chance of including the answer but use more of the 8K context |

**Optional GPU speed-up for indexing only:** install the CUDA build of PyTorch using the command from https://pytorch.org/get-started/locally/ (Windows, Pip, your CUDA version). Then free the GPU with `ollama stop qwen-agent` and run `python 09_build_index.py --device cuda`. Keep `EMBED_DEVICE = "cpu"` in config.py for querying while the agent is running.

---

## What to show your professor

1. **06 output:** a timetable page before and after (rows become self-contained lines, headers and footers removed)
2. **07's overlap block:** the same text at the end of one chunk and the start of the next
3. **08's table:** the attendance rule wins on meaning with zero shared words, while keyword matching picks the wrong sentence
4. **11's comparison:** keyword vs semantic, especially the **paraphrase** row, and the list of misses
5. **12:** the agent answering from the handbook **with a page citation**, and refusing the hostel question

**Lead with item 4.** A measured comparison against a baseline is the week 2 result.

---

## Quick reference

Every new session:

```
cd C:\Users\hp\eduagent
venv\Scripts\activate
```

| Command | Does |
|---|---|
| `python 06_parse_pdf.py [pdf] [--show N]` | parse and inspect |
| `python 07_chunk_text.py [pdf] [--size N --overlap N]` | chunk and inspect |
| `python 08_what_is_an_embedding.py` | the embedding demo |
| `python 09_build_index.py [pdf] [--all] [--reset] [--collection X]` | build or refresh the database |
| `python 10_search.py ["question"] [--compare] [--k N]` | search |
| `python 11_evaluate_retrieval.py [--tests F] [--collection X] [--keyword-only]` | measure |
| `python 12_agent_with_documents.py [--chat]` | the three-tool agent |

All settings (chunk size, overlap, model, top-k, threshold) are in `retrieval\config.py`.

---

## Troubleshooting

**`ModuleNotFoundError: No module named 'pdfplumber'`** (or sentence_transformers, chromadb): the venv isn't active, or Part 1 didn't finish. Run `venv\Scripts\activate`, then `pip install -r requirements.txt`.

**pip fails while installing chromadb or torch:** usually Python 3.13 or newer. Check with `python --version`. Python 3.12 is the safe choice (see the week-1 guide).

**A warning about "symlinks" while downloading the model:** harmless on Windows. It only means the cache uses a little more disk space.

**The model download stops or is very slow:** run 08 again; it resumes. College firewalls sometimes block huggingface.co, so try a phone hotspot once. After that the model is on disk.

**Indexing is very slow:** bge-large on a laptop CPU is slow but only runs once. For a large prospectus, try `bge-base-en-v1.5` (Part 10) and measure what you lose.

**"This collection was built with X, but config.EMBED_MODEL is Y":** vectors from different models can't be compared. Rebuild with `python 09_build_index.py --reset`, or use a separate `--collection`.

**"The collection 'eduagent_docs' is empty":** run `python 09_build_index.py` first.

**"database is locked" or permission errors on `chroma_db`:** run one script at a time, and keep the project folder **outside OneDrive**, because syncing locks the database files.

**A page is flagged "no text layer - probably a scanned image":** that page is a picture of text. Parsing it needs OCR, which is future work. Note which pages are affected.

**Garbled or interleaved text on some pages:** usually a two-column layout or a table without ruling lines. Note it with the page number. It's a limitation worth reporting.

**`12_agent_with_documents.py` hangs on the web question:** DuckDuckGo rate-limits. Wait 30 seconds and retry.
