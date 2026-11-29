"""
config.py  --  Every tunable setting of the retrieval pipeline, in one place.

Week 1 showed that small settings (context length, temperature, one sentence
in a tool description) change behaviour a lot. So nothing here is buried in
the code: change a value in this file, re-run, and measure the effect with
11_evaluate_retrieval.py.
"""

import os
from pathlib import Path

# Keep everything on this machine: switch off the anonymous usage statistics
# that the Hugging Face and Chroma libraries would otherwise send.
# (Downloading the embedding model once is the only network access needed.)
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")


# ---------------------------------------------------------------- folders
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"
PDF_DIR = DATA_DIR / "pdfs"            # put the PDFs you want to index here
PARSED_DIR = DATA_DIR / "parsed"       # written by 06_parse_pdf.py
CHUNKS_DIR = DATA_DIR / "chunks"       # written by 07_chunk_text.py
EVAL_DIR = DATA_DIR / "eval"           # test questions with known answers
RESULTS_DIR = PROJECT_DIR / "results"  # evaluation results are saved here
CHROMA_DIR = PROJECT_DIR / "chroma_db"  # the vector database lives in this folder

DEFAULT_PDF = PDF_DIR / "sample_handbook.pdf"
DEFAULT_EVAL = EVAL_DIR / "sample_handbook_eval.json"


# ---------------------------------------------------------------- step 1: parsing
EXTRACT_TABLES = True       # turn each table row into one self-contained line
MIN_CHARS_PER_PAGE = 30     # fewer characters than this -> probably a scanned page


# ---------------------------------------------------------------- step 2: chunking
# 1000 characters is roughly 200-300 tokens: well under the embedding model's
# 512-token limit, and small enough that TOP_K chunks fit easily in the
# 8,192-token context of qwen-agent.
CHUNK_SIZE = 1000           # characters per chunk (maximum)
CHUNK_OVERLAP = 200         # characters repeated between neighbouring chunks

# NEW (part 3): chunk each table / syllabus box on its own and label it with its
# caption ("ECE203: Signals and Systems"). False = the mid-semester chunks.
# Changing it means rebuilding the index:  python 09_build_index.py <pdf> --collection <name> --reset
TABLE_AWARE_CHUNKS = True


# ---------------------------------------------------------------- step 3: embeddings
# Alternatives, if indexing on the CPU is too slow for you:
#   "BAAI/bge-base-en-v1.5"   768 numbers per vector, about 3x faster
#   "BAAI/bge-small-en-v1.5"  384 numbers per vector, about 10x faster
# Changing the model means rebuilding the index (09_build_index.py --reset).
EMBED_MODEL = "BAAI/bge-large-en-v1.5"   # 1024 numbers per vector

# "cpu" on purpose: qwen-agent already uses ~5.5 GB of the 6 GB GPU. Loading
# bge-large (~1.3 GB) on the GPU as well would push something off the GPU,
# the same silent slow-down we saw with the context window in week 1.
EMBED_DEVICE = "cpu"
EMBED_BATCH_SIZE = 16

# BGE models were trained to see this sentence in front of a *question* (never
# in front of the passages). It measurably improves short-question retrieval.
BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


# ---------------------------------------------------------------- step 4: vector store
COLLECTION_NAME = "eduagent_docs"


# ---------------------------------------------------------------- step 5: retrieval
TOP_K = 4                   # chunks handed to the LLM (about 1,000 of its 8,192 tokens at most)

# Passages less similar than this are not shown to the LLM, so for a question the
# documents do not cover, the agent is told "nothing found" instead of being handed
# unrelated text to guess from. 0.0 = off. Set it from the threshold that
# 11_evaluate_retrieval.py suggests after you have run it on your laptop.
MIN_SIMILARITY = 0.0


# ---------------------------------------------------------------- step 6 (part 3): better retrieval
# How search_documents finds passages. Each mode adds one idea to the one before,
# so 13_compare_retrieval.py can measure what every idea is worth on its own:
#   "semantic"              meaning only (the mid-semester system)
#   "keyword"               BM25 only (the mid-semester baseline)
#   "hybrid"                both rankings merged with Reciprocal Rank Fusion
#   "hybrid+codes"          ... and chunks containing a course code from the question go first
#   "hybrid+codes+rerank"   ... and a cross-encoder re-orders the candidates (most accurate, slowest)
RETRIEVAL_MODE = "hybrid+codes"
RETRIEVAL_MODES = ["keyword", "semantic", "hybrid", "hybrid+codes", "hybrid+codes+rerank"]

CANDIDATES = 20             # how many chunks each method proposes before merging / re-ranking
RRF_K = 60                  # the standard constant in Reciprocal Rank Fusion: score = sum 1 / (RRF_K + rank)

# A cross-encoder reads the question and one passage TOGETHER and outputs how well the
# passage answers it (0..1). Much more precise than comparing two separate vectors, but
# too slow to run on every chunk - so it only re-orders the CANDIDATES best ones.
RERANK_MODEL = "BAAI/bge-reranker-base"     # about 1.1 GB, downloaded on first use
RERANK_DEVICE = "cpu"                       # same reason as EMBED_DEVICE: the GPU is full

# With the re-ranker on, "is this passage relevant at all?" uses its score instead of
# MIN_SIMILARITY. 0.0 = off. Set it from the value 13_compare_retrieval.py suggests.
MIN_RERANK_SCORE = 0.0


# ---------------------------------------------------------------- the agent (from week 1)
LLM_MODEL = "qwen-agent"
MAX_ITERATIONS = 5
