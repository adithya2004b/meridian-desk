
import pytest

from desk.chunking import Chunk
from desk.hybrid import (
    BM25Retriever,
    HybridRetriever,
    reciprocal_rank_fusion,
    tokenize,
)
from desk.retrieve import Hit


def test_tokenize_preserves_sku():
    assert tokenize("Find SKU MS-VLV-0200") == [
        "find", "sku", "ms-vlv-0200"
    ]


def test_bm25_ranks_exact_sku_first():
    chunks = [
        Chunk("catalog.md", 1, "SKU: MS-VLV-0200 Brass Ball Valve"),
        Chunk("catalog.md", 2, "SKU: MS-VLV-0201 Steel Ball Valve"),
        Chunk("catalog.md", 3, "SKU: MS-TOL-0240 Torque Wrench"),
    ]

    retriever = BM25Retriever(chunks)
    hits = retriever.retrieve("MS-VLV-0200", k=3)

    assert hits[0].id == "catalog.md#1"


def test_bm25_rejects_empty_corpus():
    with pytest.raises(ValueError, match="empty"):
        BM25Retriever([])


def test_bm25_rejects_invalid_k():
    retriever = BM25Retriever([
        Chunk("policy.md", 1, "Refunds take five business days.")
    ])

    with pytest.raises(ValueError, match="greater than zero"):
        retriever.retrieve("refund", k=0)


def test_rrf_promotes_chunks_found_in_both_rankings():
    dense = [
        Hit("a", "a.md", "Chunk A", 0.9),
        Hit("b", "b.md", "Chunk B", 0.8),
    ]

    bm25 = [
        Hit("b", "b.md", "Chunk B", 4.0),
        Hit("c", "c.md", "Chunk C", 3.0),
    ]

    hits = reciprocal_rank_fusion([dense, bm25])

    assert [hit.id for hit in hits] == ["b", "a", "c"]


def test_rrf_respects_result_limit():
    ranking = [
        Hit("a", "a.md", "A", 0.9),
        Hit("b", "b.md", "B", 0.8),
        Hit("c", "c.md", "C", 0.7),
    ]

    hits = reciprocal_rank_fusion([ranking], limit=2)

    assert [hit.id for hit in hits] == ["a", "b"]


def test_rrf_rejects_invalid_parameters():
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([], rrf_k=0)

    with pytest.raises(ValueError):
        reciprocal_rank_fusion([], limit=0)

def test_hybrid_retriever_combines_dense_and_bm25():
    class FakeStore:
        def all_chunks(self):
            return [
                Chunk("policy.md", 1, "Refunds take five business days."),
                Chunk("policy.md", 2, "Orders ship within three days."),
            ]

        def query(self, vector, k):
            return [
                Hit(
                    "policy.md#2",
                    "policy.md",
                    "Orders ship within three days.",
                    0.9,
                ),
                Hit(
                    "policy.md#1",
                    "policy.md",
                    "Refunds take five business days.",
                    0.8,
                ),
            ][:k]

    class FakeEmbedder:
        def embed_query(self, question):
            return [1.0, 0.0]

    from desk.hybrid import HybridRetriever

    hybrid = HybridRetriever(
        FakeStore(),
        FakeEmbedder(),
        candidate_k=2,
    )

    hits = hybrid.retrieve("refund processing time", k=2)

    assert len(hits) == 2
    assert hits[0].id == "policy.md#1"
    assert hits[1].id == "policy.md#2"
    assert hits[0].score > 0

def test_hybrid_retriever_rejects_invalid_rrf_k():
    class FakeStore:
        def all_chunks(self):
            return [Chunk("policy.md", 1, "Refund policy.")]

    class FakeEmbedder:
        pass

    with pytest.raises(ValueError, match="rrf_k"):
        HybridRetriever(FakeStore(), FakeEmbedder(), rrf_k=0)    

def test_hybrid_filters_superseded_policy_before_fusion():
    class FakeStore:
        def count(self):
            return 3

        def all_chunks(self):
            return [
                Chunk("returns.md", 2, "Old opened-item rules."),
                Chunk(
                    "returns-opened-items.md",
                    2,
                    "New opened-item rules.",
                ),
                Chunk("returns.md", 3, "Non-returnable items."),
            ]

        def query(self, vector, k):
            return [
                Hit(
                    "returns.md#2",
                    "returns.md",
                    "Old opened-item rules.",
                    0.9,
                ),
                Hit(
                    "returns-opened-items.md#2",
                    "returns-opened-items.md",
                    "New opened-item rules.",
                    0.8,
                ),
                Hit(
                    "returns.md#3",
                    "returns.md",
                    "Non-returnable items.",
                    0.7,
                ),
            ][:k]

    class FakeEmbedder:
        def embed_query(self, question):
            return [1.0, 0.0]

    hybrid = HybridRetriever(
        FakeStore(),
        FakeEmbedder(),
        candidate_k=2,
    )

    hits = hybrid.retrieve(
        "What is the return window for opened items?",
        k=3,
    )

    ids = {hit.id for hit in hits}

    assert "returns.md#2" not in ids
    assert "returns-opened-items.md#2" in ids
    assert "returns.md#3" in ids