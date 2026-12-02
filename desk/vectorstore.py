"""Ch4 adapters: local embeddings (fastembed) and the Chroma store. Imports are lazy so the
rest of Desk, and the tests, work without these libraries."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence

from desk.chunking import Chunk
from desk.retrieve import Hit
from desk.ingest import COLLECTION, EMBED_MODEL, STORE_DIR, content_hash


def _normalise(v: Sequence[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [float(x) / n for x in v]


class FastEmbedder:
    """BAAI/bge-small-en-v1.5 on ONNX, local, free. Vectors are unit length, so for Chroma's
    default squared-L2 distance: cosine similarity = 1 - distance / 2."""

    def __init__(self, model: str = EMBED_MODEL) -> None:
        from fastembed import TextEmbedding
        self._model = TextEmbedding(model)

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [_normalise(v.tolist()) for v in self._model.embed(list(texts))]

    def embed_query(self, text: str) -> list[float]:
        # bge models are trained to see queries with a prefix; query_embed adds it for us.
        return _normalise(next(iter(self._model.query_embed(text))).tolist())


class ChromaStore:
    def __init__(self, path: Path = STORE_DIR, name: str = COLLECTION) -> None:
        import chromadb
        self._col = chromadb.PersistentClient(path=str(path)).get_or_create_collection(name=name)

    def hashes(self) -> dict[str, str]:
        got = self._col.get(include=["metadatas"])
        return {i: (m or {}).get("hash", "") for i, m in zip(got["ids"], got["metadatas"])}

    def metadata(self) -> dict[str, dict[str, str]]:
        got = self._col.get(include=["metadatas"])

        return {
            chunk_id: {
                "policy_id": (meta or {}).get("policy_id", "Not specified"),
                "effective_date": (meta or {}).get(
                    "effective_date", "Not specified"
                ),
            }
            for chunk_id, meta in zip(got["ids"], got["metadatas"])
        }

    def update_metadata(self, chunks: Sequence[Chunk]) -> None:
        if not chunks:
            return

        self._col.update(
            ids=[chunk.id for chunk in chunks],
            metadatas=[
                {
                    "doc": chunk.doc,
                    "index": chunk.index,
                    "hash": content_hash(chunk.text),
                    "policy_id": chunk.policy_id,
                    "effective_date": chunk.effective_date,
                }
                for chunk in chunks
            ],
        )
    def upsert(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]],
               hashes: Sequence[str]) -> None:
        self._col.upsert(
            ids=[c.id for c in chunks],
            embeddings=[list(v) for v in vectors],
            documents=[c.text for c in chunks],
            metadatas=[
                {
                    "doc": c.doc,
                    "index": c.index,
                    "hash": h,
                    "policy_id": c.policy_id,
                    "effective_date": c.effective_date,
              }
              for c, h in zip(chunks, hashes)
            ],
        )

    def delete(self, ids: Sequence[str]) -> None:
        if ids:
            self._col.delete(ids=list(ids))

    def query(self, vector: Sequence[float], k: int) -> list[Hit]:
        n = min(k, self._col.count())
        if n == 0:
            return []
        r = self._col.query(query_embeddings=[list(vector)], n_results=n,
                            include=["documents", "metadatas", "distances"])
        # default metric is squared L2; for unit vectors cosine = 1 - distance / 2
        return [Hit(id=i, doc=m["doc"], text=t, score=1 - d / 2)
                for i, m, t, d in zip(r["ids"][0], r["metadatas"][0],
                                      r["documents"][0], r["distances"][0])]

    def all_chunks(self) -> list[Chunk]:
        """Return every stored chunk in stable ID order."""
        result = self._col.get(include=["documents", "metadatas"])

        chunks = [
            Chunk(
                doc=metadata["doc"],
                index=metadata["index"],
                text=document,
                policy_id=metadata.get("policy_id", "Not specified"),
                effective_date=metadata.get("effective_date", "Not specified"),
            )
            for metadata, document in zip(
                result["metadatas"],
                result["documents"],
            )
        ]

        return sorted(chunks, key=lambda chunk: chunk.id)

    def count(self) -> int:
        return self._col.count()
