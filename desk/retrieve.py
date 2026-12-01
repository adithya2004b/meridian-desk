"""Ch4: embed the question, fetch the top-k chunks."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence

TOP_K = 4


@dataclass(frozen=True)
class Hit:
    id: str          # "returns.md#3": also the citation label
    doc: str
    text: str
    score: float     # cosine similarity, higher = closer. Only the RANK is trustworthy (see NOTES)


class Searchable(Protocol):
    def query(self, vector: Sequence[float], k: int) -> list[Hit]: ...


def retrieve(store: Searchable, embedder, question: str, k: int = TOP_K) -> list[Hit]:
    return store.query(embedder.embed_query(question), k)
