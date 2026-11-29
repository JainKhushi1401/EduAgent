# EduAgent — Part 9: Using the real ECE prospectus

This guide covers the Shiv Nadar University *B.Tech ECE Prospectus 2024–2028* (42 pages). It assumes Parts 1–8 of `WEEK2_GUIDE.md` already work on the sample handbook. Run every command from `C:\Users\hp\eduagent` with the venv active.

The expected numbers below come from running the same code on the same PDF. On your laptop, parsing, chunking and keyword search should give the same numbers. Semantic-search numbers will be new, because they are the result you are measuring.

---

## Step 0 — Install the updated parser (required)

The real prospectus showed four problems that the sample handbook never had. We fixed all four in `retrieval\pdf_parser.py`:

| What went wrong on the real PDF | What the parser does now |
|---|---|
| Most tables start with a title row above the column headers (e.g. `Seventh Semester`, `Engineering Science (ES)`). The title was read as the header, so every row lost its column names. | Detects the title row and puts it in front of each row: `[Seventh Semester] Course Code: ECE498; Course Title: Minor Project; L:T:P: 0-0-3; Credits: 3` |
| Syllabus tables continue onto the next page with no title, so the continued rows lost the course code. | Carries the title and headers over from the previous page (e.g. ECE101 Unit VII on page 13 still says `[ECE101: ...]`). |
| Pages 2–3 are set in 12 pt with Word line spacing. Every line became a "heading" and its own paragraph. | Headings that are not bold now need to be at least 1.3 × the body size. A run of 3 or more lines is always a paragraph. The paragraph gap is measured against the page's normal line spacing. |
| Many syllabi are one-column boxes (`ECE301: Control Systems` / units / books), so the book lists did not say which course they belonged to. | Each line after a course title is prefixed with it: `[ECE301: Control Systems] • Textbooks: 1. M. Gopal ...` |

**Do this:**

1. Replace `retrieval\pdf_parser.py` with the one in this zip.
2. Copy `prospectus_eval.json` into `data\eval\`.
3. Re-check that the sample handbook is unchanged:

   ```powershell
   python 06_parse_pdf.py
   python 07_chunk_text.py
   python 11_evaluate_retrieval.py --keyword-only
   ```

   **Expected:**
   - Still **49 chunks**.
   - Keyword Hit@1/3/5 still **18 / 23 / 24**, MRR **0.74**.

   The only difference in the parsed text is that the cover subtitle on page 1 is no longer marked as a heading. Your semantic numbers (24/27/28, MRR 0.91) stay valid. You do not need to rebuild the handbook index.

---

## Step 1 — Put the PDF in place

```powershell
copy "C:\path\to\Prospectus_Electrical_and_Computer_Engineering_Program.pdf" data\pdfs\prospectus.pdf
```

Use the short name `prospectus.pdf`. The test set refers to it by that name (`"document": "prospectus.pdf"`).

---

## Step 2 — Parse it and inspect the result before going further

```powershell
python 06_parse_pdf.py data\pdfs\prospectus.pdf
```

**Expected:**

```
Pages: 42   characters: 126,996   tables: 71   time: ~12 s
Removed as running header/footer (repeated on most pages):
    department
    electrical engineering
    of
```

The three removed lines are the "DEPARTMENT OF ELECTRICAL ENGINEERING" logo at the top of every page. Removing them is correct. No page should have a warning; page 25 is short (560 characters) because it is mostly a book list.

Now look at a few pages in full, and check each one against the PDF:

```powershell
python 06_parse_pdf.py data\pdfs\prospectus.pdf --show 3
python 06_parse_pdf.py data\pdfs\prospectus.pdf --show 10
python 06_parse_pdf.py data\pdfs\prospectus.pdf --show 13
```

| Page | What you should see |
|---|---|
| 3 | `[Total number of Credits: 163] S. No.: 5; Category: Major Core; Credits: 50` (one line per category) |
| 10 | `[Seventh Semester] S. No.: 7; Course Code: ECE498; Course Title: Minor Project; L:T:P: 0-0-3; Credits: 3` |
| 13 | It starts with `[ECE101: Basics of Electrical & Electronic Circuits] Unit: Unit VII:; ...`. This is the page-crossing table, and it keeps its course code. |

Two known oddities are harmless and come from the PDF itself:

- page 3, row 1 ends in `; 42`;
- page 8 has `Principles of Communication Engineering Semester Credits` (two merged cells).

---

## Step 3 — Chunk it

```powershell
python 07_chunk_text.py data\pdfs\prospectus.pdf
```

**Expected:**

```
Chunks: 175   from 42 pages   (sections found: 10)
Length in characters: min 48, average 861, max 999
Rough size in tokens: average 215, max 250   (limit of the embedding model: 512)
```

That is about 3.5 times the sample handbook (49 chunks). Pages 12–42 are syllabi, so roughly 70% of the chunks are course content.

---

## Step 4 — Build a separate index for the prospectus

Keep the prospectus in its **own collection** while you evaluate it. That way the handbook chunks cannot take up places in the results.

```powershell
python 09_build_index.py data\pdfs\prospectus.pdf --collection prospectus --test-question "How many credits is the minor project?"
```

**Expected:**

- `175 chunks` stored in collection `'prospectus'`.
- Embedding on CPU takes roughly 3–4 times as long as the handbook did (bge-large processes chunks at a steady rate), so about 1–3 minutes on your laptop. Add `--device cuda` to use the RTX 3050. Write down the time, because it is a slide number.
- The smoke test's best match should be page 10 (`[Seventh Semester] ... ECE498; Course Title: Minor Project`) or page 3 (`Category: Minor Project; Credits: 3`).

---

## Step 5 — Try some searches by hand

```powershell
python 10_search.py --collection prospectus --compare
```

Try these. They are a good mix for the demo:

- `How many credits do I need to graduate?` → page 3, 163
- `Which course teaches Verilog?` → ECE103 Digital Electronics, page 14
- `Which electives count towards the Embedded Systems specialisation?` → page 12 basket
- `Which course is about solar panels?` → ECE352 Photovoltaic Power Generation, pages 5 and 23
- `What is the course code of Quantum Computing?` → ECE375. Watch keyword search win this one easily.

---

## Step 6 — Measure it (the main result)

```powershell
python 11_evaluate_retrieval.py --collection prospectus --tests data\eval\prospectus_eval.json
```

### About the test set (34 questions)

| Type | Count | Example |
|---|---|---|
| direct | 10 | "Which hardware description language is taught in Digital Electronics (ECE103)?" |
| table | 9 | "How many credits are taken in the fifth semester?" |
| paraphrase | 10 | "Where will I learn about neural networks and backprop?" |
| unanswerable | 5 | fees, HoD name, attendance, placements, minimum CGPA. None of these are in the prospectus. |

Every evidence phrase was checked automatically against the parsed text, and each one is in at least one chunk.

> **Be honest in the report:** these questions were drafted with AI help and then checked against the prospectus. Before the final evaluation, Daran and Kushi should each add **5 or more questions written without looking at the chunks** (see Step 8).

### Expected keyword (BM25) column — exact

```
Keyword Hit@1                               : 12/29 (41%)
Keyword Hit@3                               : 20/29 (69%)
Keyword Hit@5                               : 25/29 (86%)
Keyword MRR                                 : 0.58
Keyword Hit@3 direct / paraphrase / table   : 10/10, 5/10, 5/9
```

Keyword search is clearly weaker here than on the handbook (MRR 0.58 against 0.74). The real prospectus is harder: 175 chunks, dozens of near-identical table rows, and student-style wording.

### Semantic column — this is your result

What to look for when you read it:

1. **Paraphrase.** On the handbook, semantic search was much better (11/12 against 7/12). Check whether that still holds on real text.
2. **Table.** Keyword gets only 5/9 at Hit@3. Look at which table questions semantic search misses. Questions such as T07 ("course code of Quantum Computing") depend on exact names and codes. If keyword wins some of these and semantic wins others, that is your evidence for **hybrid search** (BM25 + vectors) as the next step.
3. **Unanswerable.** Look at the best-match similarity for U01–U05 against the answerable questions. On the handbook the two ranges overlapped (answerable median 0.70, unanswerable maximum 0.61). Check whether a threshold works here.
4. **Failures.** For every question semantic misses, open the top result in `results\retrieval_eval_prospectus_*.csv` and record the reason: wrong course, table row split across chunks, or something else. Two or three real examples make a strong slide.

---

## Step 7 — Point the agent at the prospectus

The agent (`12_agent_with_documents.py`) searches the default collection, `eduagent_docs`, which still holds the **fictional handbook**. The two documents contradict each other (160 against 163 credits, different course codes). Clear the default collection and fill it with the prospectus:

```powershell
python 09_build_index.py data\pdfs\prospectus.pdf --reset
python 12_agent_with_documents.py --chat
```

Questions to try (the built-in demo questions are about the handbook, so use `--chat`):

- `How many credits is the minor project and in which semester?` → ECE498, 3 credits, 7th semester, with a page citation
- `I want to specialise in Embedded Systems. Which electives can I take?`
- `What textbook is used for Signals and Systems?` → Oppenheim, Willsky & Nawab
- `What is the tuition fee?` → it should say the prospectus does not cover this, **not** invent a number
- `What is today's date and which semester's courses should a 3rd-year student be taking now?` → uses two tools

> If you want the handbook back for a comparison, rebuild it with `python 09_build_index.py --reset`.

---

## Step 8 — Add your own blind questions (before the final evaluation)

Each of you, **without opening the parsed text or chunks**, writes 5 questions a real ECE student would ask. Then, for each question:

1. Find the answer in the PDF.
2. Search `data\parsed\prospectus.json` for a short exact phrase (5–10 words) that contains the answer.
3. Add an entry to `data\eval\prospectus_eval.json`:

```json
{"id": "K01", "category": "paraphrase",
 "question": "Can I do a course on drones or robots?",
 "answer": "ECE357 Introduction to Robotics (semester 5, 4 credits).",
 "evidence": ["ece357; major elective courses: introduction to robotics"],
 "pages": []}
```

- `"pages": []` means "any page". The evaluator then checks only the evidence phrase.
- Use IDs `D11…` / `K01…` (Kushi) / `R01…` (Daran) so you can tell the sources apart.
- Copy evidence phrases **from the parsed JSON**, not from the PDF. Table rows look different after parsing (`Course Code: ECE357; ...`).

Re-run Step 6. Report the AI-drafted and blind questions separately if their scores differ much. That difference is itself a finding.

---

## Numbers to bring to the next meeting with Prof. Saurav

| | Sample handbook | Real prospectus |
|---|---|---|
| Pages / chunks | 6 / 49 | 42 / 175 |
| Indexing time (CPU) | *(your value)* | *(Step 4)* |
| Keyword Hit@3 / MRR | 23/28, 0.74 | 20/29, 0.58 |
| Semantic Hit@3 / MRR | 27/28, 0.91 | *(Step 6)* |
| Paraphrase Hit@3 (kw → sem) | 7/12 → 11/12 | 5/10 → *(Step 6)* |

The parser problems in the Step 0 table are good "challenges on real documents" content for the presentation.
