
"""Tests for conversational query rewriting."""

from types import SimpleNamespace

import pytest

from desk import query_rewrite


def test_rewrite_query_uses_conversation_history(monkeypatch):
    captured = {}

    def fake_complete(client, model, messages, temperature=None):
        captured["messages"] = messages
        captured["model"] = model
        return SimpleNamespace(
            text="return policy for opened electronics",
            input_tokens=100,
            output_tokens=12,
            latency_s=0.5,
        )

    monkeypatch.setattr(query_rewrite, "complete", fake_complete)

    history = [
        {"role": "user", "content": "What is the return policy?"},
        {"role": "assistant", "content": "It depends on the product category."},
    ]

    result = query_rewrite.rewrite_query(
        client=object(),
        model="test-model",
        question="What about opened electronics?",
        history=history,
    )

    assert result.query == "return policy for opened electronics"
    assert result.input_tokens == 100
    assert result.output_tokens == 12
    assert result.latency_s == 0.5
    assert captured["model"] == "test-model"
    assert captured["messages"][1:3] == history
    assert captured["messages"][-1]["content"] == "What about opened electronics?"


def test_rewrite_query_falls_back_if_response_is_empty(monkeypatch):
    def fake_complete(client, model, messages, temperature=None):
        return SimpleNamespace(
            text="   ",
            input_tokens=100,
            output_tokens=0,
            latency_s=0.2,
        )

    monkeypatch.setattr(query_rewrite, "complete", fake_complete)

    result = query_rewrite.rewrite_query(
        client=object(),
        model="test-model",
        question="What about opened electronics?",
        history=[{"role": "user", "content": "What is the return policy?"}],
    )

    assert result.query == "What about opened electronics?"


def test_rewrite_query_rejects_empty_question():
    with pytest.raises(ValueError, match="question cannot be empty"):
        query_rewrite.rewrite_query(
            client=object(),
            model="test-model",
            question="   ",
        )


def test_rewrite_query_skips_llm_when_history_is_empty(monkeypatch):
    def unexpected_call(*args, **kwargs):
        pytest.fail("LLM should not be called without conversation history")

    monkeypatch.setattr(query_rewrite, "complete", unexpected_call)

    result = query_rewrite.rewrite_query(
        client=object(),
        model="test-model",
        question="shipping delay?",
    )

    assert result.query == "shipping delay?"
    assert result.input_tokens == 0
    assert result.output_tokens == 0
