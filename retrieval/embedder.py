"""
embedder.py  --  STEP 3: text -> a vector (a list of numbers) that captures its meaning.

An embedding model reads a piece of text and outputs a fixed-length list of
numbers (1,024 for bge-large-en-v1.5). It was trained so that texts with
similar MEANING get vectors pointing in similar directions, even when they
share no words. "How many classes can I skip?" and "at least 75% attendance"
end up close together; "library opening hours" ends up far away.

Similarity between two vectors = cosine similarity. We normalise every vector
to length 1, so cosine similarity is simply the dot product:
    1.0  -> same direction (same meaning)
    ~0   -> unrelated

Library: sentence-transformers (runs the model locally; downloads it once
from Hugging Face, about 1.3 GB, into your user cache folder).
"""

import time

import numpy as np

from . import config


def _choose_device(device):
    if device.startswith("cuda"):
        import torch
        if not torch.cuda.is_available():
            print("   note: PyTorch cannot see a CUDA GPU (the default Windows install is CPU-only).")
            print("         Using the CPU instead.")
            return "cpu"
    return device


class Embedder:
    """Wraps the embedding model. Load it once; it takes several seconds."""

    def __init__(self, model_name=config.EMBED_MODEL, device=config.EMBED_DEVICE, verbose=True):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            raise SystemExit(
                "sentence-transformers is not installed.\n"
                "Activate the venv (venv\\Scripts\\activate) and run:  pip install -r requirements.txt"
            ) from None

        device = _choose_device(device)
        if verbose:
            print(f"Loading embedding model {model_name} on {device} ...")
            print("   (the first run downloads it - about 1.3 GB for bge-large)")

        started = time.perf_counter()
        self.model = SentenceTransformer(model_name, device=device)
        self.load_seconds = time.perf_counter() - started

        self.model_name = model_name
        self.device = device
        self.max_tokens = self.model.max_seq_length            # 512 for BGE models
        self.dimension = len(self.embed_passages(["test"], show_progress=False)[0])

        # English BGE models expect an instruction in front of QUESTIONS only
        name = model_name.lower()
        self.query_instruction = config.BGE_QUERY_INSTRUCTION if ("bge-" in name and "-en" in name) else ""

        if verbose:
            print(f"   loaded in {self.load_seconds:.1f} s - vectors have {self.dimension} numbers, "
                  f"max input {self.max_tokens} tokens")

    def embed_passages(self, texts, batch_size=config.EMBED_BATCH_SIZE, show_progress=True):
        """Vectors for document chunks (no instruction in front)."""
        vectors = self.model.encode(
            list(texts),
            batch_size=batch_size,
            normalize_embeddings=True,          # length 1 -> dot product = cosine similarity
            show_progress_bar=show_progress,
            convert_to_numpy=True,
        )
        return vectors.tolist()

    def embed_query(self, question):
        """Vector for a question (with the BGE search instruction in front)."""
        vector = self.model.encode(
            [self.query_instruction + question],
            normalize_embeddings=True,
            convert_to_numpy=True,
        )[0]
        return vector.tolist()

    def count_tokens(self, text):
        """How many tokens the model sees for this text (it ignores anything past max_tokens)."""
        return len(self.model.tokenizer(text, add_special_tokens=True, truncation=False)["input_ids"])


def cosine_similarity(a, b):
    """For normalised vectors this is just the dot product."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
