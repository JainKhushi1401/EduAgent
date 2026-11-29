"""
retrieval  --  the document-retrieval component of EduAgent.

The numbered scripts (06_... to 12_...) are the things you run. This package
holds the reusable code they share, one module per stage of the pipeline:

    pdf_parser.py      STEP 1  PDF      -> text per page (page numbers kept)
    chunker.py         STEP 2  pages    -> overlapping chunks (page range kept)
    embedder.py        STEP 3  text     -> vector of numbers (bge-large-en-v1.5)
    vector_store.py    STEP 4  vectors  -> ChromaDB on disk
    retriever.py       STEP 5  question -> the most similar chunks, with citations
    keyword_search.py  BM25 keyword search (the mid-sem baseline; part of hybrid search since part 3)
    hybrid.py          STEP 6  part 3: hybrid search, course-code matching, "not covered" decision
    reranker.py        STEP 6b part 3: cross-encoder that re-orders the candidate passages

(Scripts whose names start with a digit cannot be imported in Python, which is
why the shared code lives here instead of in the numbered files.)
"""

import sys

# Windows consoles and redirected output sometimes cannot print characters
# such as en-dashes from a PDF. Replace them with '?' instead of crashing.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(errors="replace")
    except Exception:
        pass
