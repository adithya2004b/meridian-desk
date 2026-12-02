"""Challenge 5: scope-aware filtering of superseded policy chunks."""

from __future__ import annotations

from typing import Protocol

from desk.retrieve import Hit
import re


POLICY_PRECEDENCE = {
    "POL-RET-02": {
        "supersedes": "POL-RET-01",
        "scope": "opened_items",
        "effective_date": "2026-08-01",
    }
}

SUPERSEDED_OPENED_CHUNK = "returns.md#2"
OPENED_POLICY_PREFIX = "returns-opened-items.md#"


class Retriever(Protocol):
    """Interface for components that return ranked chunks."""

    def retrieve(self, question: str, k: int) -> list[Hit]: ...

def is_policy_scoped_query(question: str) -> bool:
    """Identify queries that need scope-aware policy filtering."""
    query = question.lower()

    return (
        bool(re.search(r"\b(opened|unsealed|unopened)\b", query))
        or "standard returns policy" in query
        or "pol-ret-01" in query
    )
def filter_policy_hits(question: str, hits: list[Hit]) -> list[Hit]:
    """Remove policy chunks that are outside the question's scope."""
    query = question.lower()

    asks_opened = (
    bool(re.search(r"\b(opened|unsealed)\b", query))
    or "restocking fee" in query
    )
    asks_unopened = bool(re.search(r"\bunopened\b", query))
    asks_standard = (
        "standard returns policy" in query
        or "pol-ret-01" in query
    )

    if asks_unopened:
        return [
            hit for hit in hits
            if not hit.id.startswith(OPENED_POLICY_PREFIX)
        ]

    if asks_opened:
        if asks_standard:
            return hits

        return [
            hit for hit in hits
            if hit.id != SUPERSEDED_OPENED_CHUNK
        ]

    if asks_standard:
        return [
            hit for hit in hits
            if not hit.id.startswith(OPENED_POLICY_PREFIX)
        ]

    return hits


class PolicyAwareRetriever:
    """Apply policy-scope filtering before returning ranked candidates."""

    def __init__(
        self,
        retriever: Retriever,
        *,
        candidate_k: int = 50,
    ) -> None:
        if candidate_k <= 0:
            raise ValueError("candidate_k must be greater than zero")

        self.retriever = retriever
        self.candidate_k = candidate_k

    def retrieve(self, question: str, k: int = 5) -> list[Hit]:
        if k <= 0:
            raise ValueError("k must be greater than zero")

        candidates = self.retriever.retrieve(
            question,
            k=self.candidate_k,
        )

        eligible = filter_policy_hits(question, candidates)

        return eligible[:k]
