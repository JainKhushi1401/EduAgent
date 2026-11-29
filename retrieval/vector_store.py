"""
vector_store.py  --  STEP 4: keep the vectors in ChromaDB, on disk, and search them.

A vector database stores, for every chunk:
    id         a unique name              "sample_handbook-0022"
    embedding  the vector                 [0.013, -0.041, ...]  (1,024 numbers)
    document   the chunk's text           "# 5.2 Minimum attendance ..."
    metadata   facts about the chunk      {"source": ..., "page_start": 7, ...}
and can quickly find the stored vectors closest to a new (question) vector.

Why a database and not a Python list? It is saved to disk (chroma_db/), so
the slow embedding step runs once, not every time the agent starts; and it
uses an index (HNSW) that stays fast as the number of chunks grows.

We give Chroma our own vectors (embedding_function=None) so that exactly the
same model embeds the chunks and the questions, and nothing is computed
behind our back.
"""

import numpy as np

from . import config


class VectorStore:

    def __init__(self, collection_name=config.COLLECTION_NAME, path=config.CHROMA_DIR):
        try:
            import chromadb
            from chromadb.config import Settings
        except ImportError:
            raise SystemExit(
                "chromadb is not installed.\n"
                "Activate the venv (venv\\Scripts\\activate) and run:  pip install -r requirements.txt"
            ) from None
        self.path = path
        self.name = collection_name
        self.client = chromadb.PersistentClient(path=str(path), settings=Settings(anonymized_telemetry=False))
        self.collection = self._open()

    def _open(self):
        try:
            # chromadb 1.x: similarity is measured with cosine distance
            return self.client.get_or_create_collection(
                name=self.name,
                embedding_function=None,
                configuration={"hnsw": {"space": "cosine"}},
            )
        except TypeError:
            # older chromadb versions do not have the 'configuration' argument
            return self.client.get_or_create_collection(
                name=self.name,
                embedding_function=None,
                metadata={"hnsw:space": "cosine"},
            )

    # ------------------------------------------------------------ housekeeping

    def reset(self):
        """Delete the whole collection and start empty."""
        try:
            self.client.delete_collection(self.name)
        except Exception:
            pass                                    # it did not exist yet
        self.collection = self._open()

    def count(self):
        return self.collection.count()

    def indexed_model(self):
        """Name of the embedding model the stored vectors came from (None if empty)."""
        got = self.collection.get(limit=1, include=["metadatas"])
        metadatas = got.get("metadatas") or []
        return metadatas[0].get("embed_model") if metadatas else None

    def delete_source(self, source):
        """Remove every chunk of one PDF (so re-indexing it leaves no stale chunks)."""
        self.collection.delete(where={"source": source})

    # ------------------------------------------------------------ writing

    def add(self, chunks, vectors, embed_model, batch_size=200):
        """Store chunks with their vectors. upsert = insert, or replace if the id exists."""
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i:i + batch_size]
            self.collection.upsert(
                ids=[c["id"] for c in batch],
                embeddings=vectors[i:i + batch_size],
                documents=[c["text"] for c in batch],
                metadatas=[{
                    "source": c["source"],
                    "page_start": int(c["page_start"]),
                    "page_end": int(c["page_end"]),
                    "section": c["section"] or "-",
                    "chunk_index": int(c["chunk_index"]),
                    "embed_model": embed_model,
                } for c in batch],
            )

    # ------------------------------------------------------------ reading

    def search(self, query_vector, k=config.TOP_K):
        """The k stored chunks most similar to query_vector, best first."""
        n = min(k, self.count())
        if n == 0:
            return []
        result = self.collection.query(
            query_embeddings=[query_vector],
            n_results=n,
            include=["documents", "metadatas", "embeddings"],
        )
        # Chroma returns one list per query; we sent one query, so take [0].
        # We compute cosine similarity ourselves from the returned vectors, so the
        # score means the same thing whatever distance setting Chroma uses.
        q = np.asarray(query_vector, dtype=float)
        hits = []
        for chunk_id, text, meta, emb in zip(result["ids"][0], result["documents"][0],
                                             result["metadatas"][0], result["embeddings"][0]):
            hit = dict(meta)
            hit.update({"id": chunk_id, "text": text,
                        "similarity": float(np.dot(q, np.asarray(emb, dtype=float)))})
            hits.append(hit)
        hits.sort(key=lambda h: h["similarity"], reverse=True)
        return hits

    def all_chunks(self):
        """Every stored chunk (text + metadata), in index order. Used by the keyword baseline."""
        got = self.collection.get(include=["documents", "metadatas"])
        chunks = []
        for chunk_id, text, meta in zip(got["ids"], got["documents"], got["metadatas"]):
            chunk = dict(meta)
            chunk.update({"id": chunk_id, "text": text})
            chunks.append(chunk)
        chunks.sort(key=lambda c: (c["source"], c["chunk_index"]))
        return chunks
