"""
reranker.py  --  STEP 6b (part 3): re-order candidate passages with a cross-encoder.

Two kinds of model can judge "does this passage answer this question?":

  bi-encoder (our embedding model, bge-large)
      question -> vector, passage -> vector, compare the two vectors.
      Fast: every passage is embedded ONCE when indexing. But the question and
      the passage never "see" each other, so fine details get lost.

  cross-encoder (this file, bge-reranker-base)
      reads "question [SEP] passage" as ONE input and outputs a single score.
      Much more precise - it can notice that a passage mentions ECE302 but the
      question asks about ECE203 - but it has to run once per (question,
      passage) pair, at question time.

So we use both: cheap methods pick ~20 candidates out of all chunks, and the
cross-encoder only re-orders those 20. This "retrieve, then re-rank" pattern
is standard in search engines.
"""

import math
import time

from . import config


class Reranker:

    def __init__(self, model_name=config.RERANK_MODEL, device=config.RERANK_DEVICE, verbose=True):
        try:
            from sentence_transformers import CrossEncoder
        except ImportError:
            raise SystemExit("sentence-transformers is not installed. Run:  pip install -r requirements.txt") from None
        if verbose:
            print(f"Loading re-ranker {model_name} on {device} ...  (first run downloads about 1.1 GB)")
        started = time.perf_counter()
        self.model = CrossEncoder(model_name, device=device, max_length=512)
        self.model_name = model_name
        self.device = device
        self.load_seconds = time.perf_counter() - started
        if verbose:
            print(f"   loaded in {self.load_seconds:.1f} s")

    def scores(self, question, texts):
        """One relevance score in 0..1 per text (higher = answers the question better)."""
        if not texts:
            return []
        raw = self.model.predict([(question, t) for t in texts], show_progress_bar=False)
        values = [float(v) for v in raw]
        # Depending on the sentence-transformers version the scores come back either
        # already squashed to 0..1 or as raw logits. Make them 0..1 either way.
        if any(v < 0.0 or v > 1.0 for v in values):
            values = [1.0 / (1.0 + math.exp(-v)) for v in values]
        return values
