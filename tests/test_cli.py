import openai
import pytest
import argparse
from desk import cli, config
from desk.retry import LLMCallFailed

@pytest.mark.parametrize("value, ok", [("0", True), ("1.5", True), ("2", True),
                                       ("-0.1", False), ("2.1", False)])
def test_temperature_range(value, ok):
    if ok:
        assert cli.temperature_arg(value) == float(value)
    else:
        with pytest.raises(argparse.ArgumentTypeError):
            cli.temperature_arg(value)
            
def test_config_error_exits_with_code_2(monkeypatch, capsys):
    monkeypatch.setattr(config, "load_dotenv", lambda *a, **k: False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert cli.main(["ask", "hi"]) == 2
    assert "config error" in capsys.readouterr().err


def test_timeout_gets_timeout_hint_not_connection_hint(fault_client):
    client = fault_client("timeout")
    with pytest.raises(openai.APITimeoutError) as exc_info:
        client.chat.completions.create(model="m", messages=[{"role": "user", "content": "hi"}])
    err = exc_info.value
    assert isinstance(err, openai.APIConnectionError)   # the subclass trap is real
    assert "timed out" in cli.failure_hint(err)


"""Tests for interactive CLI behavior."""

from types import SimpleNamespace

from desk import cli, query_rewrite


def test_rag_chat_rewrites_followup_using_previous_exchange(monkeypatch, capsys):
    inputs = iter([
        "What is the return window?",
        "What about opened electronics?",
        "/quit",
    ])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(inputs))

    client = object()
    monkeypatch.setattr(
        "desk.llm.make_client",
        lambda settings: client,
    )

    class FakeStore:
        def count(self):
            return 50

    class FakeEmbedder:
        pass

    monkeypatch.setattr("desk.vectorstore.ChromaStore", FakeStore)
    monkeypatch.setattr("desk.vectorstore.FastEmbedder", FakeEmbedder)

    rewrite_calls = []

    def fake_complete(client, model, messages, temperature=None):
        rewrite_calls.append(messages)
        return SimpleNamespace(
            text="return policy for opened electronics",
            input_tokens=5,
            output_tokens=2,
            latency_s=0.1,
        )

    monkeypatch.setattr(query_rewrite, "complete", fake_complete)

    answer_calls = []

    def fake_answer(
        client,
        model,
        store,
        embedder,
        question,
        *,
        retriever=None,
        retrieval_query=None,
    ):
        answer_calls.append({
            "question": question,
            "retrieval_query": retrieval_query,
        })

        return SimpleNamespace(
            text="Returns are allowed within 14 days. [returns.md#1]",
            hits=[],
            bad_citations=[],
            input_tokens=10,
            output_tokens=3,
            latency_s=0.2,
        )

    monkeypatch.setattr("desk.rag.answer", fake_answer)

    settings = SimpleNamespace(
        context_token_limit=10000,
        price_in_per_1m=None,
        price_out_per_1m=None,
    )

    result = cli.run_chat(settings, "test-model", rag=True)

    assert result == 0

    # First turn skips rewriting; only the follow-up calls the rewriter.
    assert len(rewrite_calls) == 1

    # The previous completed exchange is supplied as history.
    assert rewrite_calls[0][1:3] == [
        {"role": "user", "content": "What is the return window?"},
        {
            "role": "assistant",
            "content": "Returns are allowed within 14 days. [returns.md#1]",
        },
    ]

    # Retrieval receives the rewritten query.
    assert answer_calls[1]["retrieval_query"] == (
        "return policy for opened electronics"
    )

    # Answer generation receives the original follow-up.
    assert answer_calls[1]["question"] == "What about opened electronics?"

    output = capsys.readouterr().out
    assert "session: 2 turns" in output
    assert "in=25 out=8" in output

def test_rag_chat_falls_back_when_query_rewrite_fails(monkeypatch, capsys):
    """RAG chat should continue using the original question if rewriting fails."""

    # Simulate two user questions followed by quit.
    inputs = iter([
        "What is the return window?",
        "What about opened electronics?",
        "/quit",
    ])

    monkeypatch.setattr(
        "builtins.input",
        lambda prompt="": next(inputs),
    )

    # Mock the LLM client.
    client = object()
    monkeypatch.setattr(
        "desk.llm.make_client",
        lambda settings: client,
    )

    # Mock the vector store.
    class FakeStore:
        def count(self):
            return 50

    class FakeEmbedder:
        pass

    monkeypatch.setattr("desk.vectorstore.ChromaStore", FakeStore)
    monkeypatch.setattr("desk.vectorstore.FastEmbedder", FakeEmbedder)

    # Simulate query rewriting failure after three attempts.
    def failed_rewrite(*args, **kwargs):
        raise LLMCallFailed(
            3,
            TimeoutError("simulated outage"),
        )

    monkeypatch.setattr(
        "desk.query_rewrite.rewrite_query",
        failed_rewrite,
    )

    # Capture the arguments passed to RAG answer generation.
    answer_calls = []

    def fake_answer(
        client,
        model,
        store,
        embedder,
        question,
        *,
        retriever=None,
        retrieval_query=None,
    ):
        answer_calls.append({
            "question": question,
            "retrieval_query": retrieval_query,
        })

        return SimpleNamespace(
            text="Returns are allowed within 14 days.",
            hits=[],
            bad_citations=[],
            input_tokens=10,
            output_tokens=3,
            latency_s=0.2,
        )

    monkeypatch.setattr("desk.rag.answer", fake_answer)

    settings = SimpleNamespace(
        context_token_limit=10000,
        price_in_per_1m=None,
        price_out_per_1m=None,
    )

    # Run RAG chat.
    result = cli.run_chat(
        settings,
        "test-model",
        rag=True,
    )

    # Chat should complete successfully.
    assert result == 0

    # Two questions should have reached the RAG answer function.
    assert len(answer_calls) == 2

    # The first question has no history.
    assert answer_calls[0]["question"] == "What is the return window?"
    assert answer_calls[0]["retrieval_query"] == "What is the return window?"

    # The second question should fall back to its original text.
    assert answer_calls[1]["question"] == "What about opened electronics?"
    assert answer_calls[1]["retrieval_query"] == "What about opened electronics?"

    # Verify that the fallback warning was displayed.
    error_output = capsys.readouterr().err

    assert "query rewriting failed" in error_output
    assert "Using the original question for retrieval" in error_output

def test_tool_chat_passes_policy_retriever_to_tool_engine(monkeypatch, capsys):
    """Tool chat should initialize retrieval and pass it to the tool engine."""
    from desk import tool_calling

    inputs = iter([
        "Where is order MS-10001?",
        "/quit",
    ])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(inputs))

    client = object()
    monkeypatch.setattr("desk.llm.make_client", lambda settings: client)

    class FakeStore:
        def count(self):
            return 50

    class FakeEmbedder:
        pass

    monkeypatch.setattr("desk.vectorstore.ChromaStore", FakeStore)
    monkeypatch.setattr("desk.vectorstore.FastEmbedder", FakeEmbedder)

    tool_calls = []

    def fake_run_tool_calling(client_arg, model, messages, *, retriever=None):
        tool_calls.append({
            "client": client_arg,
            "model": model,
            "messages": messages,
            "retriever": retriever,
        })
        return SimpleNamespace(
            text="Order MS-10001 has been delivered.",
            input_tokens=12,
            output_tokens=7,
            latency_s=0.3,
            trace=[],
            stop_reason=None,
        )

    monkeypatch.setattr(
        tool_calling,
        "run_tool_calling",
        fake_run_tool_calling,
    )

    settings = SimpleNamespace(
        context_token_limit=10000,
        price_in_per_1m=None,
        price_out_per_1m=None,
    )

    result = cli.run_chat(settings, "test-model", tools=True)

    assert result == 0
    assert len(tool_calls) == 1

    call = tool_calls[0]
    assert call["client"] is client
    assert call["model"] == "test-model"
    assert isinstance(call["retriever"], cli.DensePolicyRetriever)
    assert call["messages"][-1] == {
        "role": "user",
        "content": "Where is order MS-10001?",
    }
    assert call["messages"][0]["content"] == cli.TOOL_SYSTEM_PROMPT

    output = capsys.readouterr().out
    assert "tool-calling chat" in output
    assert "Order MS-10001 has been delivered." in output
    assert "in=12 out=7" in output
