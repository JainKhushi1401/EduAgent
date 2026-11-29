"""
08_what_is_an_embedding.py  --  STEP 3: What does an embedding actually look like?

In 02_one_tool.py we saw that a tool call is just text. This script shows the
equivalent fact for retrieval: an embedding is just a list of numbers (1,024
of them for bge-large-en-v1.5), and texts with similar MEANING get similar
lists - even when they share no words at all.

The question below shares no content word with the attendance rule, but
shares the word "final" with the minor-project sentence. Keyword matching
therefore picks the wrong sentence. Watch which one the embedding picks.

Run with:  python 08_what_is_an_embedding.py
(The first run downloads the model, about 1.3 GB. Later runs load it from disk.)
"""

import time

import numpy as np

from retrieval.embedder import Embedder
from retrieval.keyword_search import shared_words

QUESTION = "How many classes can I skip before I'm barred from the final exam?"

SENTENCES = [
    "A student must have at least 75% attendance in a course to be eligible to appear "
    "in the end-semester examination of that course.",
    "The central library is open from 8:00 AM to 10:00 PM from Monday to Saturday.",
    "The minor project is evaluated through a mid-term review, a final evaluation "
    "and the project report.",
]


def main():
    embedder = Embedder()

    # ---------------- one vector, up close
    started = time.perf_counter()
    q = embedder.embed_query(QUESTION)
    ms = (time.perf_counter() - started) * 1000

    print()
    print("=" * 70)
    print("THE QUESTION AS THE COMPUTER STORES IT")
    print("=" * 70)
    print(f"Text:    {QUESTION}")
    print(f"Vector:  {len(q)} numbers")
    print(f"First 8: [{', '.join(f'{x:+.4f}' for x in q[:8])}, ...]")
    print(f"Length of the vector: {np.linalg.norm(q):.4f}   (normalised to 1, so dot product = cosine similarity)")
    print(f"Time to embed one question on {embedder.device}: {ms:.0f} ms")

    # ---------------- compare meaning with shared words
    vectors = embedder.embed_passages(SENTENCES, show_progress=False)
    rows = []
    for sentence, v in zip(SENTENCES, vectors):
        rows.append((float(np.dot(q, v)), shared_words(QUESTION, sentence), sentence))

    print()
    print("=" * 70)
    print("MEANING (cosine similarity) vs WORDS IN COMMON")
    print("=" * 70)
    for i, (sim, words, sentence) in enumerate(sorted(rows, key=lambda r: -r[0]), start=1):
        print(f"{i}. similarity {sim:.3f}   shared words: {', '.join(words) if words else 'none'}")
        print(f"   {sentence}")

    by_meaning = max(rows, key=lambda r: r[0])[2]
    by_words = max(rows, key=lambda r: len(r[1]))[2]
    print()
    print("Keyword matching would choose:  " + by_words[:70] + "...")
    print("The embedding chooses:          " + by_meaning[:70] + "...")
    if by_meaning == SENTENCES[0]:
        print("\nThe attendance rule wins on meaning with no words in common.")
        print("That is the whole reason for using embeddings instead of keyword search.")
    else:
        print("\nUnexpected: the attendance rule did not score highest. Note this down -")
        print("it is a finding, and worth checking with 11_evaluate_retrieval.py.")


if __name__ == "__main__":
    main()
