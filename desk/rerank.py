"""Challenge 5: cross-encoder reranking."""
from __future__ import annotations

from typing import Protocol

from desk.retrieve import Hit


class Retriever(Protocol):
    """Interface for components that return ranked chunks."""

    def retrieve(self, question: str, k: int) -> list[Hit]: ...


class CrossEncoder(Protocol):
    """Interface implemented by FastEmbed's cross-encoder."""

    def rerank(self, query: str, documents: list[str]) -> list[float]: ...


class RerankingRetriever:
    """Retrieve candidate chunks, then rerank them with a cross-encoder."""

    def __init__(
        self,
        retriever: Retriever,
        model: CrossEncoder,
        *,
        candidate_k: int = 20,
    ) -> None:
        if candidate_k <= 0:
            raise ValueError("candidate_k must be greater than zero")

        self.retriever = retriever
        self.model = model
        self.candidate_k = candidate_k

    def retrieve(self, question: str, k: int = 5) -> list[Hit]:
        """Rerank retrieved candidates and return the highest-scoring chunks."""
        if k <= 0:
            raise ValueError("k must be greater than zero")

        candidates = self.retriever.retrieve(
            question,
            k=self.candidate_k,
        )

        if not candidates:
            return []

        scores = list(
            self.model.rerank(
                query=question,
                documents=[hit.text for hit in candidates],
            )
        )

        if len(scores) != len(candidates):
            raise ValueError(
                "Cross-encoder returned a different number of scores "
                "than candidate chunks"
            )

        reranked = [
            Hit(
                id=hit.id,
                doc=hit.doc,
                text=hit.text,
                score=float(score),
            )
            for hit, score in zip(candidates, scores)
        ]

        reranked.sort(key=lambda hit: (-hit.score, hit.id))

        return reranked[:k]
