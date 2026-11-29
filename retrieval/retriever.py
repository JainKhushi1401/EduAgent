"""
retriever.py  --  STEP 5: question -> the most relevant chunks, with page citations.

This joins step 3 and step 4:

    question --(embed_query)--> vector --(VectorStore.search)--> top-k chunks

It is also exactly what the agent will call as its third tool,
search_documents (see 12_agent_with_documents.py).
"""

import time

from . import config
from .chunker import pages_label
from .embedder import Embedder
from .vector_store import VectorStore


class Retriever:

    def __init__(self, collection_name=config.COLLECTION_NAME, embedder=None, verbose=True):
        self.store = VectorStore(collection_name)
        if self.store.count() == 0:
            raise SystemExit(f"The collection '{collection_name}' is empty. "
                             "Build it first:  python 09_build_index.py")
        model_name = embedder.model_name if embedder else config.EMBED_MODEL
        built_with = self.store.indexed_model()      # check BEFORE spending time loading the model
        if built_with and built_with != model_name:
            raise SystemExit(
                f"This collection was built with {built_with}, but config.EMBED_MODEL is "
                f"{model_name}.\nVectors from different models cannot be compared. "
                "Rebuild with:  python 09_build_index.py --reset")
        self.embedder = embedder or Embedder(model_name, verbose=verbose)
        self.last_query_ms = 0.0

    def search(self, question, k=config.TOP_K):
        started = time.perf_counter()
        vector = self.embedder.embed_query(question)
        hits = self.store.search(vector, k)
        self.last_query_ms = (time.perf_counter() - started) * 1000
        return hits


def format_hits_for_llm(hits, min_similarity=config.MIN_SIMILARITY):
    """The text the LLM receives as the result of the search_documents tool."""
    hits = [h for h in hits if h["similarity"] >= min_similarity]
    if not hits:
        return ("No relevant passages were found in the programme documents. "
                "Tell the user the documents do not cover this; do not guess.")
    lines = [f"{len(hits)} passages from the programme documents, most relevant first. "
             "Answer only from these passages and cite the page numbers."]
    for i, hit in enumerate(hits, start=1):
        lines.append("")
        lines.append(f"[{i}] {hit['source']}, {pages_label(hit)}")
        lines.append(hit["text"])
    return "\n".join(lines)
