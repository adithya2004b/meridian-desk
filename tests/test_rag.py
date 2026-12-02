"""Retrieval + answer plumbing with fakes (no model, no database, no network)."""
from types import SimpleNamespace

from desk.rag import NOT_FOUND, answer, bad_citations, build_messages, format_debug
from desk.retrieve import Hit, retrieve


class FakeEmbedder:
    def embed_query(self, text):
        return [1.0, 0.0]


class FakeStore:
    """Brute-force cosine over a few 2-D vectors; same contract as ChromaStore.query."""
    ROWS = [("returns.md#1", "returns.md", "Returns within 14 days.", [1.0, 0.0]),
            ("shipping.md#1", "shipping.md", "Ships in 2 days.", [0.0, 1.0]),
            ("warranty.md#1", "warranty.md", "One year warranty.", [0.7, 0.7])]

    def query(self, vector, k):
        scored = sorted(((vector[0] * v[0] + vector[1] * v[1], i, d, t)
                         for i, d, t, v in self.ROWS), reverse=True)
        return [Hit(i, d, t, s) for s, i, d, t in scored[:k]]


class FakeClient:
    def __init__(self, text):
        self.calls = []
        msg = SimpleNamespace(content=text)
        self._resp = SimpleNamespace(choices=[SimpleNamespace(message=msg)],
                                     usage=SimpleNamespace(prompt_tokens=300, completion_tokens=20))
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.calls.append(kw)
        return self._resp


def test_retrieve_returns_top_k_in_rank_order():
    hits = retrieve(FakeStore(), FakeEmbedder(), "q", k=2)
    assert [h.id for h in hits] == ["returns.md#1", "warranty.md#1"]


def test_prompt_contains_ids_and_question_and_not_found_rule():
    hits = retrieve(FakeStore(), FakeEmbedder(), "q", k=2)
    sys_msg, user_msg = build_messages("How long to return?", hits)
    assert NOT_FOUND in sys_msg["content"]
    assert '<excerpt id="returns.md#1">' in user_msg["content"]
    assert "How long to return?" in user_msg["content"]


def test_citation_check_flags_ids_that_were_never_retrieved():
    hits = retrieve(FakeStore(), FakeEmbedder(), "q", k=2)
    text = "14 days [returns.md#1]. Free shipping [shipping.md#9]. Also [returns.md#1]."
    assert bad_citations(text, hits) == ["shipping.md#9"]
    assert bad_citations(NOT_FOUND, hits) == []


def test_answer_wires_retrieval_into_the_prompt_and_reports_usage():
    client = FakeClient("14 days [returns.md#1]")
    r = answer(client, "m", FakeStore(), FakeEmbedder(), "return window?", k=2,
               sleep=lambda s: None, log=lambda m: None)
    prompt = client.calls[0]["messages"][1]["content"]
    assert "Returns within 14 days." in prompt and "One year warranty." in prompt
    assert "Ships in 2 days." not in prompt                      # k=2: the third chunk is left out
    assert (r.text, r.bad_citations, r.input_tokens) == ("14 days [returns.md#1]", [], 300)


def test_debug_output_lists_ids_and_scores():
    out = format_debug(retrieve(FakeStore(), FakeEmbedder(), "q", k=2))
    assert "returns.md#1" in out and "score=1.000" in out

def test_answer_uses_supplied_hybrid_retriever():
    class FakeHybridRetriever:
        def __init__(self):
            self.called = False

        def retrieve(self, question, k):
            self.called = True
            return [
                Hit(
                    "returns.md#1",
                    "returns.md",
                    "Returns within 14 days.",
                    0.032,
                )
            ]

    retriever = FakeHybridRetriever()
    client = FakeClient("14 days [returns.md#1]")

    result = answer(
        client,
        "m",
        FakeStore(),
        FakeEmbedder(),
        "return window?",
        k=2,
        retriever=retriever,
        sleep=lambda s: None,
        log=lambda m: None,
    )

    assert retriever.called
    assert result.hits[0].id == "returns.md#1"
    assert result.bad_citations == []


def test_answer_uses_rewritten_query_for_retrieval_but_original_for_answer():
    class RecordingRetriever:
        def __init__(self):
            self.received_query = None

        def retrieve(self, question, k):
            self.received_query = question
            return [
                Hit(
                    "returns.md#1",
                    "returns.md",
                    "Opened electronics cannot be returned.",
                    0.032,
                )
            ]

    retriever = RecordingRetriever()
    client = FakeClient("Opened electronics cannot be returned. [returns.md#1]")

    answer(
        client,
        "m",
        FakeStore(),
        FakeEmbedder(),
        "What about opened electronics?",
        retriever=retriever,
        retrieval_query="return policy for opened electronics",
        sleep=lambda s: None,
        log=lambda m: None,
    )

    assert retriever.received_query == "return policy for opened electronics"

    answer_prompt = client.calls[0]["messages"][1]["content"]
    assert "Question: What about opened electronics?" in answer_prompt
    assert "return policy for opened electronics" not in answer_prompt
