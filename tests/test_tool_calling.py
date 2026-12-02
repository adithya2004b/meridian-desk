"""Tests for the LLM tool-calling engine."""

import json
from types import SimpleNamespace

from desk import tool_calling



def make_tool_call(call_id, name, arguments):
    return SimpleNamespace(
        type="function_call",
        call_id=call_id,
        name=name,
        arguments=json.dumps(arguments),
    )


def make_response(content=None, tool_calls=None, input_tokens=10, output_tokens=5):
    return SimpleNamespace(
        output=tool_calls or [],
        output_text=content or "",
        usage=SimpleNamespace(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        ),
    )


class FakeClient:
    def __init__(self, responses):
        self._responses = iter(responses)
        self.requests = []

        self.responses = SimpleNamespace(create=self.create)

    def create(self, **kwargs):
        self.requests.append(kwargs)
        return next(self._responses)



def test_execute_tool_validates_and_executes(monkeypatch):
    monkeypatch.setattr(
        tool_calling,
        "get_order",
        lambda order_id: {"order": {"order_id": order_id}},
    )

    result = tool_calling.execute_tool(
        "get_order",
        '{"order_id": "MS-10001"}',
    )

    assert result == {"order": {"order_id": "MS-10001"}}


def test_execute_tool_returns_structured_error_for_invalid_arguments():
    result = tool_calling.execute_tool(
        "get_order",
        '{"wrong_field": "MS-10001"}',
    )

    assert result["error"]["code"] == "invalid_arguments"


def test_execute_tool_rejects_unknown_tool():
    result = tool_calling.execute_tool(
        "delete_order",
        "{}",
    )

    assert result["error"]["code"] == "unknown_tool"


def test_execute_tool_handles_tool_exception(monkeypatch):
    def failing_order_lookup(order_id):
        raise RuntimeError("Database unavailable")

    monkeypatch.setattr(
        tool_calling,
        "get_order",
        failing_order_lookup,
    )

    result = tool_calling.execute_tool(
        "get_order",
        '{"order_id": "MS-10001"}',
    )

    assert result["error"]["code"] == "tool_execution_error"


def test_execute_tool_requires_policy_retriever():
    result = tool_calling.execute_tool(
        "search_policies",
        '{"query": "return policy"}',
    )

    assert result["error"]["code"] == "policy_retriever_unavailable"


def test_run_tool_calling_handles_multiple_tools_and_final_answer(monkeypatch):
    monkeypatch.setattr(
        tool_calling,
        "get_order",
        lambda order_id: {"order_id": order_id, "status": "delayed"},
    )

    monkeypatch.setattr(
        tool_calling,
        "check_stock",
        lambda sku: {"sku": sku, "stock": 25},
    )

    first_response = make_response(
        tool_calls=[
            make_tool_call("call_1", "get_order", {"order_id": "MS-10001"}),
            make_tool_call("call_2", "check_stock", {"sku": "MS-BRG-0280"}),
        ],
        input_tokens=100,
        output_tokens=20,
    )

    second_response = make_response(
        content="The order is delayed, but 25 units are in stock.",
        input_tokens=150,
        output_tokens=30,
    )

    client = FakeClient([first_response, second_response])

    result = tool_calling.run_tool_calling(
        client,
        "test-model",
        [{"role": "user", "content": "Check my order and stock."}],
    )

    assert result.text == "The order is delayed, but 25 units are in stock."
    assert result.tool_calls == 2
    assert result.tool_rounds == 1
    assert result.input_tokens == 250
    assert result.output_tokens == 50

    # The second LLM request must contain both tool results.
    second_input = client.requests[1]["input"]

    assert second_input[-2]["type"] == "function_call_output"
    assert second_input[-2]["call_id"] == "call_1"

    assert second_input[-1]["type"] == "function_call_output"
    assert second_input[-1]["call_id"] == "call_2"

    first_tool_result = json.loads(second_input[-2]["output"])
    assert first_tool_result["status"] == "delayed"


def test_run_tool_calling_stops_at_maximum_tool_rounds(monkeypatch):
    monkeypatch.setattr(
        tool_calling,
        "check_stock",
        lambda sku: {"sku": sku, "stock": 10},
    )

    repeated_tool_response = make_response(
        tool_calls=[
            make_tool_call("call_1", "check_stock", {"sku": "MS-BRG-0280"})
        ]
    )

    client = FakeClient([
        repeated_tool_response,
        repeated_tool_response,
    ])

    result = tool_calling.run_tool_calling(
        client,
        "test-model",
        [{"role": "user", "content": "Check stock."}],
        max_tool_rounds=1,
    )

    assert "maximum number" in result.text
    assert result.tool_calls == 1
    assert result.tool_rounds == 1
    assert len(client.requests) == 2
