"""
hybrid.py  --  STEP 6 (part 3): better retrieval by combining what we already have.

The mid-semester evaluation on the prospectus showed that the two search
methods fail on DIFFERENT questions:

    semantic search  good at everyday wording ("solar panels" -> Photovoltaic),
                     weak on exact codes and numbers ("ECE375", "29 credits")
    keyword search   good at exact codes and rare words,
                     blind to different wording

So instead of choosing one, we use both and add two more ideas. Each idea is a
separate switch, so 13_compare_retrieval.py can measure what each one adds:

  1. HYBRID: Reciprocal Rank Fusion (RRF)
     Take the top CANDIDATES chunks from each method. A chunk's fused score is
         sum over the methods of  1 / (RRF_K + its rank in that method)
     A chunk ranked 1st by one method and 3rd by the other beats a chunk ranked
     1st by only one. Only RANKS are used, so we never have to compare a cosine
     similarity (0..1) with a BM25 score (0..30) - they are on different scales.

  2. COURSE CODES
     If the question contains a course code (ECE302, CS 201, ece-375), chunks
     that contain that exact code are moved up. A student who types a code means
     that course, and embeddings treat ECE302 and ECE303 as nearly the same.

  3. RE-RANKING (reranker.py)
     A cross-encoder reads the question together with each candidate and
     re-orders them. Slowest step, so it only sees the merged candidates.

The result has the same shape as Retriever.search(), so the agent, the search
script and the evaluation can use either without changes.
"""

import re
import time

from . import config
from .chunker import pages_label
from .keyword_search import BM25
from .vector_store import VectorStore

# "ECE302", "ECE 302", "ece-302", "CS201", "MAT103", "CSD101", "ECE498A"
COURSE_CODE = re.compile(r"\b([A-Za-z]{2,4})[\s-]?(\d{3}[A-Za-z]?)\b")


def course_codes(text):
    """Course codes in a piece of text, normalised to e.g. 'ECE302'."""
    codes = []
    for letters, digits in COURSE_CODE.findall(text):
        code = (letters + digits).upper()
        if code not in codes:
            codes.append(code)
    return codes


def _squash(text):
    return re.sub(r"[\s-]", "", text.upper())


class HybridRetriever:
    """search(question, k) -> hits, like Retriever, with a choice of method (see config.RETRIEVAL_MODES)."""

    def __init__(self, collection_name=config.COLLECTION_NAME, mode=config.RETRIEVAL_MODE,
                 embedder=None, reranker=None, verbose=True):
        if mode not in config.RETRIEVAL_MODES:
            raise SystemExit(f"Unknown retrieval mode '{mode}'. Choose one of {config.RETRIEVAL_MODES}")
        self.mode = mode
        self.store = VectorStore(collection_name)
        if self.store.count() == 0:
            raise SystemExit(f"The collection '{collection_name}' is empty. Build it first:\n"
                             f"    python 09_build_index.py <pdf> --collection {collection_name}")

        # every chunk once, for keyword search and for course-code look-ups
        self.chunks = self.store.all_chunks()
        self.by_id = {c["id"]: c for c in self.chunks}
        self.bm25 = BM25([c["text"] for c in self.chunks])
        self.squashed = [_squash(c["text"]) for c in self.chunks]

        self.semantic = None
        if mode != "keyword":
            from .retriever import Retriever          # loads the embedding model
            self.semantic = Retriever(collection_name, embedder=embedder, verbose=verbose)
        self.embedder = self.semantic.embedder if self.semantic else None

        self.reranker = None
        if mode.endswith("+rerank"):
            if reranker is None:
                from .reranker import Reranker
                reranker = Reranker(verbose=verbose)
            self.reranker = reranker
        self.last_query_ms = 0.0
        self.last_trace = {}

    # ------------------------------------------------------------------ pieces

    def _keyword(self, question, n):
        return [(self.chunks[i]["id"], score) for i, score in self.bm25.search(question, n)]

    def _semantic(self, question, n):
        hits = self.semantic.search(question, n)
        return [(h["id"], h["similarity"]) for h in hits]

    # ------------------------------------------------------------------ main entry

    def search(self, question, k=config.TOP_K):
        started = time.perf_counter()
        n = max(config.CANDIDATES, k)
        trace = {"mode": self.mode}

        semantic = self._semantic(question, n) if self.semantic else []
        keyword = self._keyword(question, n)
        similarity = dict(semantic)
        keyword_score = dict(keyword)

        if self.mode == "semantic":
            order = [cid for cid, _ in semantic]
            fused = {cid: s for cid, s in semantic}
        elif self.mode == "keyword":
            order = [cid for cid, _ in keyword]
            fused = {cid: s for cid, s in keyword}
        else:
            fused = {}
            for ranking in (semantic, keyword):
                for rank, (cid, _) in enumerate(ranking, start=1):
                    fused[cid] = fused.get(cid, 0.0) + 1.0 / (config.RRF_K + rank)
            codes = course_codes(question) if "+codes" in self.mode else []
            trace["codes"] = codes
            if codes:
                # chunks containing the code get a bonus bigger than any fused score,
                # so they come first; among themselves they keep the fused order
                code_ids = [self.chunks[i]["id"] for i, s in enumerate(self.squashed)
                            if any(code in s for code in codes)]
                code_ids.sort(key=lambda cid: -fused.get(cid, 0.0))
                for cid in code_ids[:n]:
                    fused[cid] = fused.get(cid, 0.0) + 1.0
            order = sorted(fused, key=lambda cid: -fused[cid])[:n]

        hits = []
        for cid in order:
            hit = dict(self.by_id[cid])
            hit["similarity"] = similarity.get(cid)          # None if semantic search did not propose it
            hit["keyword_score"] = keyword_score.get(cid)
            hit["fused_score"] = fused.get(cid)
            hits.append(hit)

        if self.reranker and hits:
            t0 = time.perf_counter()
            scores = self.reranker.scores(question, [h["text"] for h in hits])
            for h, s in zip(hits, scores):
                h["rerank_score"] = s
                if "+codes" in self.mode and trace.get("codes") and any(
                        c in _squash(h["text"]) for c in trace["codes"]):
                    h["rerank_score_sort"] = s + 1.0           # keep exact course-code matches on top
                else:
                    h["rerank_score_sort"] = s
            hits.sort(key=lambda h: -h["rerank_score_sort"])
            trace["rerank_ms"] = round((time.perf_counter() - t0) * 1000)

        self.last_query_ms = (time.perf_counter() - started) * 1000
        trace["ms"] = round(self.last_query_ms)
        self.last_trace = trace
        return hits[:k]


# ======================================================================
# Deciding "the documents do not cover this"
# ======================================================================

def best_score(hits):
    """The number used to decide whether ANYTHING relevant was found.

    With the re-ranker: its score of the best passage (0..1, it judges relevance directly).
    Without: the cosine similarity of the best passage (as at mid-semester)."""
    if not hits:
        return 0.0
    if hits[0].get("rerank_score") is not None:
        return max(h["rerank_score"] for h in hits)
    sims = [h["similarity"] for h in hits if h.get("similarity") is not None]
    return max(sims) if sims else 1.0      # keyword-only: no meaningful score, never filter


def relevant_hits(hits):
    """Drop passages below the configured threshold (MIN_RERANK_SCORE or MIN_SIMILARITY)."""
    kept = []
    for h in hits:
        if h.get("rerank_score") is not None:
            if h["rerank_score"] >= config.MIN_RERANK_SCORE:
                kept.append(h)
        elif h.get("similarity") is not None:
            if h["similarity"] >= config.MIN_SIMILARITY:
                kept.append(h)
        else:
            kept.append(h)
    return kept


def format_hits_for_llm(hits):
    """The text the LLM receives as the result of the search_documents tool."""
    hits = relevant_hits(hits)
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
