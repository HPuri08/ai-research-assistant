"""Vector store for paper chunks: Chroma for storage, Sentence Transformers for embeddings.

Embeddings are computed here and passed to Chroma explicitly, so the store doesn't depend on
Chroma's embedding-function plugin API (which changes between versions).
"""

from __future__ import annotations

import hashlib
import math
import re
from functools import lru_cache
from typing import Protocol

from research_assistant.config import get_settings


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer  # heavy import, load lazily

        self.model = SentenceTransformer(model_name)

    def embed(self, texts: list[str]) -> list[list[float]]:
        return self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False).tolist()


class HashEmbedder:
    """Dependency-free bag-of-words hashing embedder. For tests and offline demos only."""

    def __init__(self, dim: int = 384):
        self.dim = dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        out = []
        for text in texts:
            vec = [0.0] * self.dim
            tokens = re.findall(r"[a-z0-9]+", text.lower())
            for tok in tokens + [f"{a}_{b}" for a, b in zip(tokens, tokens[1:], strict=False)]:
                h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
                vec[h % self.dim] += 1.0 if (h >> 8) & 1 else -1.0
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            out.append([v / norm for v in vec])
        return out


@lru_cache
def get_embedder() -> Embedder:
    settings = get_settings()
    if settings.embedding_backend == "hash":
        return HashEmbedder()
    return SentenceTransformerEmbedder(settings.embedding_model)


class PaperStore:
    COLLECTION = "paper_chunks"

    def __init__(self, path: str | None = None, embedder: Embedder | None = None):
        import chromadb

        settings = get_settings()
        self.client = chromadb.PersistentClient(path=str(path or settings.chroma_dir))
        self.collection = self.client.get_or_create_collection(
            self.COLLECTION, embedding_function=None, metadata={"hnsw:space": "cosine"}
        )
        self.embedder = embedder or get_embedder()

    def add_chunks(self, paper_id: str, chunks: list[dict]) -> int:
        self.delete_paper(paper_id)
        if not chunks:
            return 0
        texts = [c["text"] for c in chunks]
        batch = 64
        for i in range(0, len(texts), batch):
            part = chunks[i:i + batch]
            self.collection.add(
                ids=[f"{paper_id}::{c['chunk_index']}" for c in part],
                documents=[c["text"] for c in part],
                embeddings=self.embedder.embed([c["text"] for c in part]),
                metadatas=[
                    {"paper_id": paper_id, "section": c["section"], "chunk_index": c["chunk_index"]}
                    for c in part
                ],
            )
        return len(texts)

    def delete_paper(self, paper_id: str) -> None:
        self.collection.delete(where={"paper_id": paper_id})

    def search(self, query: str, paper_ids: list[str] | None = None, k: int = 5) -> list[dict]:
        where = None
        if paper_ids:
            where = {"paper_id": paper_ids[0]} if len(paper_ids) == 1 else {"paper_id": {"$in": paper_ids}}
        res = self.collection.query(
            query_embeddings=self.embedder.embed([query]), n_results=k, where=where,
            include=["documents", "metadatas", "distances"],
        )
        hits = []
        for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0], strict=True):
            hits.append({
                "paper_id": meta["paper_id"],
                "section": meta["section"],
                "chunk_index": meta["chunk_index"],
                "score": round(1 - dist, 4),
                "text": doc,
            })
        return hits

    def count(self, paper_id: str | None = None) -> int:
        if paper_id is None:
            return self.collection.count()
        return len(self.collection.get(where={"paper_id": paper_id}, include=[])["ids"])
