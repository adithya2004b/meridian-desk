import pytest

from desk.rerank import RerankingRetriever
from desk.retrieve import Hit


class FakeRetriever:
    def __init__(self, hits):
        self.hits = hits
        self.requested_k = None

    def retrieve(self, question, k):
        self.requested_k = k
        return self.hits[:k]


class FakeCrossEncoder:
    def __init__(self, scores):
        self.scores = scores
        self.received_query = None
        self.received_documents = None

    def rerank(self, query, documents):
        self.received_query = query
        self.received_documents = documents
        return self.scores


def sample_hits():
    return [
        Hit("a.md#1", "a.md", "Shipping takes three days.", 0.9),
        Hit("b.md#1", "b.md", "Refunds take five days.", 0.8),
        Hit("c.md#1", "c.md", "Warranty lasts one year.", 0.7),
    ]


def test_reranker_sorts_by_cross_encoder_score():
    retriever = FakeRetriever(sample_hits())
    model = FakeCrossEncoder([0.2, 0.9, 0.5])

    reranker = RerankingRetriever(retriever, model)
    hits = reranker.retrieve("How long do refunds take?", k=2)

    assert [hit.id for hit in hits] == ["b.md#1", "c.md#1"]
    assert [hit.score for hit in hits] == [0.9, 0.5]


def test_reranker_requests_candidate_k():
    retriever = FakeRetriever(sample_hits())
    model = FakeCrossEncoder([0.2, 0.9, 0.5])

    reranker = RerankingRetriever(
        retriever,
        model,
        candidate_k=20,
    )
    reranker.retrieve("refund processing", k=2)

    assert retriever.requested_k == 20


def test_reranker_preserves_chunk_metadata():
    retriever = FakeRetriever(sample_hits())
    model = FakeCrossEncoder([0.2, 0.9, 0.5])

    hits = RerankingRetriever(retriever, model).retrieve("refund")

    refund_hit = next(hit for hit in hits if hit.id == "b.md#1")

    assert refund_hit.doc == "b.md"
    assert refund_hit.text == "Refunds take five days."


def test_reranker_passes_question_and_documents_to_model():
    retriever = FakeRetriever(sample_hits())
    model = FakeCrossEncoder([0.2, 0.9, 0.5])

    question = "How long do refunds take?"
    RerankingRetriever(retriever, model).retrieve(question)

    assert model.received_query == question
    assert model.received_documents == [
        hit.text for hit in sample_hits()
    ]


def test_reranker_rejects_invalid_k():
    reranker = RerankingRetriever(
        FakeRetriever(sample_hits()),
        FakeCrossEncoder([0.2, 0.9, 0.5]),
    )

    with pytest.raises(ValueError, match="greater than zero"):
        reranker.retrieve("refund", k=0)


def test_reranker_rejects_invalid_candidate_k():
    with pytest.raises(ValueError, match="greater than zero"):
        RerankingRetriever(
            FakeRetriever(sample_hits()),
            FakeCrossEncoder([0.2, 0.9, 0.5]),
            candidate_k=0,
        )


def test_reranker_rejects_mismatched_score_count():
    reranker = RerankingRetriever(
        FakeRetriever(sample_hits()),
        FakeCrossEncoder([0.9]),
    )

    with pytest.raises(ValueError, match="different number of scores"):
        reranker.retrieve("refund")


def test_reranker_handles_empty_candidates():
    reranker = RerankingRetriever(
        FakeRetriever([]),
        FakeCrossEncoder([]),
    )

    assert reranker.retrieve("refund") == []
