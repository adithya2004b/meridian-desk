
"""Tests for the MCP-based LLM tool-calling engine."""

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


class FakeRegistry:
    """Simulates an MCP tool registry without starting a server."""

    def __init__(self, results=None, definitions=None):
        self.results = results or {}
        self.definitions = definitions or [
            {
                "type": "function",
                "name": "get_order",
                "description": "Retrieve an order.",
                "parameters": {
                    "type": "object",
                    "properties": {"order_id": {"type": "string"}},
                    "required": ["order_id"],
                },
                "strict": False,
            },
            {
                "type": "function",
                "name": "check_stock",
                "description": "Check product stock.",
                "parameters": {
                    "type": "object",
                    "properties": {"sku": {"type": "string"}},
                    "required": ["sku"],
                },
                "strict": False,
            },
        ]
        self.calls = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def call_tool(self, name, arguments):
        self.calls.append((name, arguments))

        if name not in self.results:
            raise ValueError(f"Unknown tool: {name}")

        result = self.results[name]
        if callable(result):
            result = result(**arguments)

        return result


def make_mcp_result(data):
    return SimpleNamespace(
        is_error=False,
        structured_content=data,
        content=[],
    )


def test_run_tool_calling_discovers_and_executes_multiple_tools():
    registry = FakeRegistry(
        results={
            "get_order": lambda order_id: make_mcp_result(
                {"order_id": order_id, "status": "delayed"}
            ),
            "check_stock": lambda sku: make_mcp_result(
                {"sku": sku, "stock": 25}
            ),
        }
    )

    client = FakeClient([
        make_response(
            tool_calls=[
                make_tool_call("call_1", "get_order", {"order_id": "MS-10001"}),
                make_tool_call("call_2", "check_stock", {"sku": "MS-BRG-0280"}),
            ],
            input_tokens=100,
            output_tokens=20,
        ),
        make_response(
            content="The order is delayed, but 25 units are in stock.",
            input_tokens=150,
            output_tokens=30,
        ),
    ])

    result = tool_calling.run_tool_calling(
        client,
        "test-model",
        [{"role": "user", "content": "Check my order and stock."}],
        registry_factory=lambda: registry,
    )

    assert result.text == "The order is delayed, but 25 units are in stock."
    assert result.tool_calls == 2
    assert result.tool_rounds == 1
    assert result.input_tokens == 250
    assert result.output_tokens == 50

    assert registry.calls == [
        ("get_order", {"order_id": "MS-10001"}),
        ("check_stock", {"sku": "MS-BRG-0280"}),
    ]

    # The MCP-discovered definitions must be sent to the LLM.
    assert client.requests[0]["tools"] == registry.definitions

    second_input = client.requests[1]["input"]
    assert second_input[-2]["type"] == "function_call_output"
    assert second_input[-2]["call_id"] == "call_1"
    assert second_input[-1]["type"] == "function_call_output"
    assert second_input[-1]["call_id"] == "call_2"

    first_tool_result = json.loads(second_input[-2]["output"])
    assert first_tool_result["status"] == "delayed"


def test_run_tool_calling_handles_mcp_tool_error():
    registry = FakeRegistry(
        results={
            "get_order": SimpleNamespace(
                is_error=True,
                structured_content=None,
                content=[
                    SimpleNamespace(text="Order not found.")
                ],
            )
        }
    )

    client = FakeClient([
        make_response(
            tool_calls=[
                make_tool_call("call_1", "get_order", {"order_id": "INVALID"})
            ]
        ),
        make_response(content="The order could not be found."),
    ])

    result = tool_calling.run_tool_calling(
        client,
        "test-model",
        [{"role": "user", "content": "Find my order."}],
        registry_factory=lambda: registry,
    )

    tool_output = json.loads(client.requests[1]["input"][-1]["output"])

    assert tool_output["error"]["code"] == "mcp_tool_error"
    assert "Order not found" in tool_output["error"]["message"]
    assert result.tool_calls == 1


def test_run_tool_calling_handles_invalid_tool_arguments():
    registry = FakeRegistry(results={})

    client = FakeClient([
        make_response(
            tool_calls=[
                make_tool_call("call_1", "get_order", ["not", "an", "object"])
            ]
        ),
        make_response(content="The tool arguments were invalid."),
    ])

    tool_calling.run_tool_calling(
        client,
        "test-model",
        [{"role": "user", "content": "Find my order."}],
        registry_factory=lambda: registry,
    )

    output = json.loads(client.requests[1]["input"][-1]["output"])

    assert output["error"]["code"] == "invalid_arguments"
    assert registry.calls == []


def test_run_tool_calling_handles_tool_execution_exception():
    registry = FakeRegistry(
        results={
            "get_order": lambda **kwargs: (_ for _ in ()).throw(
                RuntimeError("Database unavailable")
            )
        }
    )

    client = FakeClient([
        make_response(
            tool_calls=[
                make_tool_call("call_1", "get_order", {"order_id": "MS-10001"})
            ]
        ),
        make_response(content="The lookup failed."),
    ])

    tool_calling.run_tool_calling(
        client,
        "test-model",
        [{"role": "user", "content": "Find my order."}],
        registry_factory=lambda: registry,
    )

    output = json.loads(client.requests[1]["input"][-1]["output"])

    assert output["error"]["code"] == "tool_execution_error"


def test_run_tool_calling_stops_at_maximum_tool_rounds():
    registry = FakeRegistry(
        results={
            "check_stock": lambda sku: make_mcp_result(
                {"sku": sku, "stock": 10}
            )
        }
    )

    client = FakeClient([
        make_response(
            tool_calls=[
                make_tool_call("call_1", "check_stock", {"sku": "MS-BRG-0280"})
            ]
        ),
        make_response(
            tool_calls=[
                make_tool_call("call_2", "check_stock", {"sku": "MS-OTHER"})
            ]
        ),
    ])

    result = tool_calling.run_tool_calling(
        client,
        "test-model",
        [{"role": "user", "content": "Check stock."}],
        max_tool_rounds=1,
        registry_factory=lambda: registry,
    )

    assert "maximum number" in result.text
    assert result.tool_calls == 1
    assert result.tool_rounds == 1
    assert len(client.requests) == 2


def test_run_tool_calling_stops_on_repeated_identical_tool_call():
    registry = FakeRegistry(
        results={
            "check_stock": lambda sku: make_mcp_result(
                {"sku": sku, "stock": 10}
            )
        }
    )

    response = make_response(
        tool_calls=[
            make_tool_call("call_1", "check_stock", {"sku": "MS-BRG-0280"})
        ]
    )
    client = FakeClient([response, response])

    result = tool_calling.run_tool_calling(
        client,
        "test-model",
        [{"role": "user", "content": "Check stock."}],
        registry_factory=lambda: registry,
    )

    assert result.stop_reason == "repeated_tool_call"
    assert result.tool_calls == 1
    assert len(registry.calls) == 1
    assert len(result.trace) == 1


def test_run_tool_calling_stops_when_token_budget_is_reached():
    registry = FakeRegistry()

    client = FakeClient([
        make_response(
            tool_calls=[
                make_tool_call("call_1", "check_stock", {"sku": "MS-BRG-0280"})
            ],
            input_tokens=10,
            output_tokens=5,
        )
    ])

    result = tool_calling.run_tool_calling(
        client,
        "test-model",
        [{"role": "user", "content": "Check stock."}],
        max_total_tokens=10,
        registry_factory=lambda: registry,
    )

    assert result.stop_reason == "token_budget"
    assert result.tool_calls == 0


def test_run_tool_calling_stops_when_time_budget_is_reached(monkeypatch):
    registry = FakeRegistry()
    client = FakeClient([])

    clock_values = iter([0.0, 1.0, 1.0])
    monkeypatch.setattr(
        tool_calling.time,
        "perf_counter",
        lambda: next(clock_values),
    )

    result = tool_calling.run_tool_calling(
        client,
        "test-model",
        [{"role": "user", "content": "Do something."}],
        max_elapsed_s=0.5,
        registry_factory=lambda: registry,
    )

    assert result.stop_reason == "time_budget"
    assert len(client.requests) == 0
