
"""Challenge 5: hybrid keyword and dense retrieval."""
from __future__ import annotations

import re
from typing import Sequence

from rank_bm25 import BM25Okapi

from desk.chunking import Chunk
from desk.retrieve import Hit, retrieve as dense_retrieve
from desk.policy_filter import filter_policy_hits, is_policy_scoped_query


def tokenize(text: str) -> list[str]:
    """Tokenize text while preserving hyphenated identifiers such as MS-VLV-0200."""
    return re.findall(r"[a-z0-9]+(?:[-_][a-z0-9]+)*", text.lower())


class BM25Retriever:
    """In-memory BM25 index over the application's stored policy chunks."""

    def __init__(self, chunks: Sequence[Chunk]) -> None:
        if not chunks:
            raise ValueError("BM25 corpus cannot be empty")

        ids = [chunk.id for chunk in chunks]
        if len(ids) != len(set(ids)):
            raise ValueError("BM25 corpus contains duplicate chunk IDs")

        self._chunks = list(chunks)
        self._index = BM25Okapi(
            [tokenize(chunk.text) for chunk in self._chunks]
        )

    def retrieve(self, question: str, k: int = 20) -> list[Hit]:
        """Return the top-k chunks ranked by BM25 score."""
        if k <= 0:
            raise ValueError("k must be greater than zero")

        scores = self._index.get_scores(tokenize(question))

        ranked_indices = sorted(
            range(len(self._chunks)),
            key=lambda i: (-scores[i], self._chunks[i].id),
        )

        return [
            Hit(
                id=self._chunks[i].id,
                doc=self._chunks[i].doc,
                text=self._chunks[i].text,
                score=float(scores[i]),
            )
            for i in ranked_indices[:k]
        ]


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[Hit]],
    *,
    rrf_k: int = 60,
    limit: int | None = None,
) -> list[Hit]:
    """Combine ranked lists using Reciprocal Rank Fusion."""
    if rrf_k <= 0:
        raise ValueError("rrf_k must be greater than zero")

    if limit is not None and limit <= 0:
        raise ValueError("limit must be greater than zero")

    fused_scores: dict[str, float] = {}
    hits_by_id: dict[str, Hit] = {}

    for ranking in rankings:
        seen: set[str] = set()

        for rank, hit in enumerate(ranking, start=1):
            if hit.id in seen:
                continue

            seen.add(hit.id)
            hits_by_id.setdefault(hit.id, hit)

            fused_scores[hit.id] = (
                fused_scores.get(hit.id, 0.0)
                + 1.0 / (rrf_k + rank)
            )

    ranked_ids = sorted(
        fused_scores,
        key=lambda chunk_id: (-fused_scores[chunk_id], chunk_id),
    )

    results = [
        Hit(
            id=chunk_id,
            doc=hits_by_id[chunk_id].doc,
            text=hits_by_id[chunk_id].text,
            score=fused_scores[chunk_id],
        )
        for chunk_id in ranked_ids
    ]

    return results[:limit] if limit is not None else results

class HybridRetriever:
    def __init__(
        self,
        store,
        embedder,
        *,
        candidate_k: int = 20,
        rrf_k: int = 60,
    ) -> None:
        if candidate_k <= 0:
            raise ValueError("candidate_k must be greater than zero")

        if rrf_k <= 0:
            raise ValueError("rrf_k must be greater than zero")

        self.store = store
        self.embedder = embedder
        self.candidate_k = candidate_k
        self.rrf_k = rrf_k

        chunks = store.all_chunks()
        self.bm25 = BM25Retriever(chunks)

    def retrieve(self, question: str, k: int = 5) -> list[Hit]:
        """Retrieve, policy-filter and fuse dense and BM25 rankings."""
        if k <= 0:
            raise ValueError("k must be greater than zero")

        # Use the full corpus for policy-specific questions.
        candidate_k = (
            self.store.count()
            if is_policy_scoped_query(question)
            else self.candidate_k
        )

        dense_hits = dense_retrieve(
            self.store,
            self.embedder,
            question,
            k=candidate_k,
        )

        bm25_hits = self.bm25.retrieve(
            question,
            k=candidate_k,
        )

        # Filter both rankings before RRF.
        dense_hits = filter_policy_hits(question, dense_hits)
        bm25_hits = filter_policy_hits(question, bm25_hits)

        return reciprocal_rank_fusion(
            [dense_hits, bm25_hits],
            rrf_k=self.rrf_k,
            limit=k,
        )