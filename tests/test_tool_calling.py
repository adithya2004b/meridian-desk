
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


def make_response(
    content=None,
    tool_calls=None,
    input_tokens=10,
    output_tokens=5,
    cached_tokens=None,
):
    return SimpleNamespace(
        output=tool_calls or [],
        output_text=content or "",
        usage=SimpleNamespace(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            input_tokens_details=(
                SimpleNamespace(cached_tokens=cached_tokens)
                if cached_tokens is not None else None
            ),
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

    def search_tools(self, query):
        """Return matching tool names and descriptions."""
        terms = query.lower().split()

        return [
            {
                "name": tool["name"],
                "description": tool["description"],
            }
            for tool in self.definitions
            if all(
                term in f"{tool['name']} {tool['description']}".lower()
                for term in terms
            )
        ]

    def get_tool_definition(self, name):
        """Return the full schema for a matching tool."""
        return next(
            (
                tool for tool in self.definitions
                if tool["name"] == name
            ),
            None,
        )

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
        # Round 1: Discover the required tools.
        make_response(
            tool_calls=[
                make_tool_call("search_1", "search_tools", {"query": "order"}),
                make_tool_call("search_2", "search_tools", {"query": "stock"}),
            ],
            input_tokens=100,
            output_tokens=20,
            cached_tokens=25,
        ),
        # Round 2: Load their full definitions.
        make_response(
            tool_calls=[
                make_tool_call("load_1", "load_tool", {"name": "get_order"}),
                make_tool_call("load_2", "load_tool", {"name": "check_stock"}),
            ],
        ),
        # Round 3: Execute the loaded tools.
        make_response(
            tool_calls=[
                make_tool_call("call_1", "get_order", {"order_id": "MS-10001"}),
                make_tool_call("call_2", "check_stock", {"sku": "MS-BRG-0280"}),
            ],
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
    assert result.tool_calls == 6
    assert result.tool_rounds == 3
    assert result.input_tokens == 270
    assert result.output_tokens == 60
    assert result.budget_trace[0]["cached_input_tokens"] == 25
    assert result.budget_trace[1]["cached_input_tokens"] == 0

    assert registry.calls == [
        ("get_order", {"order_id": "MS-10001"}),
        ("check_stock", {"sku": "MS-BRG-0280"}),
    ]

    # MCP tools and the internal saved-result reader must be available.
    sent_tools = client.requests[0]["tools"]
    sent_names = {tool["name"] for tool in sent_tools}
    assert "search_tools" in sent_names
    assert "load_tool" in sent_names
    assert "read_saved_result" in sent_names
    assert "read_scratchpad" in sent_names
    assert "update_scratchpad" in sent_names
    assert "get_order" not in sent_names
    assert "check_stock" not in sent_names

    loaded_names = {
        tool["name"] for tool in client.requests[2]["tools"]
    }
    assert "get_order" in loaded_names
    assert "check_stock" in loaded_names

    second_input = client.requests[3]["input"]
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
        make_response(tool_calls=[
            make_tool_call("search_1", "search_tools", {"query": "order"})
        ]),
        make_response(tool_calls=[
            make_tool_call("load_1", "load_tool", {"name": "get_order"})
        ]),
        make_response(tool_calls=[
            make_tool_call("call_1", "get_order", {"order_id": "INVALID"})
        ]),
        make_response(content="The order could not be found."),
    ])

    result = tool_calling.run_tool_calling(
        client,
        "test-model",
        [{"role": "user", "content": "Find my order."}],
        registry_factory=lambda: registry,
    )

    tool_output = json.loads(client.requests[3]["input"][-1]["output"])

    assert tool_output["error"]["code"] == "mcp_tool_error"
    assert "Order not found" in tool_output["error"]["message"]
    assert result.tool_calls == 3


def test_run_tool_calling_handles_invalid_tool_arguments():
    registry = FakeRegistry(results={})

    client = FakeClient([
        make_response(tool_calls=[
            make_tool_call("search_1", "search_tools", {"query": "order"})
        ]),
        make_response(tool_calls=[
            make_tool_call("load_1", "load_tool", {"name": "get_order"})
        ]),
        make_response(tool_calls=[
            make_tool_call("call_1", "get_order", ["not", "an", "object"])
        ]),
        make_response(content="The tool arguments were invalid."),
    ])

    tool_calling.run_tool_calling(
        client,
        "test-model",
        [{"role": "user", "content": "Find my order."}],
        registry_factory=lambda: registry,
    )

    output = json.loads(client.requests[3]["input"][-1]["output"])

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
        make_response(tool_calls=[
            make_tool_call("search_1", "search_tools", {"query": "order"})
        ]),
        make_response(tool_calls=[
            make_tool_call("load_1", "load_tool", {"name": "get_order"})
        ]),
        make_response(tool_calls=[
            make_tool_call("call_1", "get_order", {"order_id": "MS-10001"})
        ]),
        make_response(content="The lookup failed."),
    ])

    tool_calling.run_tool_calling(
        client,
        "test-model",
        [{"role": "user", "content": "Find my order."}],
        registry_factory=lambda: registry,
    )

    output = json.loads(client.requests[3]["input"][-1]["output"])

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

    client = FakeClient([
        # Round 1: Search for the tool.
        make_response(tool_calls=[
            make_tool_call("search_1", "search_tools", {"query": "stock"})
        ]),
        # Round 2: Load its definition.
        make_response(tool_calls=[
            make_tool_call("load_1", "load_tool", {"name": "check_stock"})
        ]),
        # Round 3: Execute the tool.
        make_response(tool_calls=[
            make_tool_call("call_1", "check_stock", {"sku": "MS-BRG-0280"})
        ]),
        # Round 4: Repeat the identical call.
        make_response(tool_calls=[
            make_tool_call("call_2", "check_stock", {"sku": "MS-BRG-0280"})
        ]),
    ])

    result = tool_calling.run_tool_calling(
        client,
        "test-model",
        [{"role": "user", "content": "Check stock."}],
        registry_factory=lambda: registry,
    )

    assert result.stop_reason == "repeated_tool_call"
    assert result.tool_calls == 3
    assert len(registry.calls) == 1
    assert len(result.trace) == 3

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


def test_run_tool_calling_compacts_old_context_and_continues(monkeypatch, tmp_path):
    monkeypatch.setattr(tool_calling, "SCRATCHPAD_PATH", tmp_path / "notes.md")
    tool_calling.SCRATCHPAD_PATH.write_text(
        "Goal: Check order MS-10001.\\nDecision: Preserve the delayed status.",
        encoding="utf-8",
    )

    registry = FakeRegistry(
        results={
            "get_order": lambda order_id: make_mcp_result(
                {"order_id": order_id, "status": "delayed"}
            )
        }
    )

    client = FakeClient([
        # First request: agent calls a tool.
        make_response(
            tool_calls=[
                make_tool_call(
                    "call_1",
                    "get_order",
                    {"order_id": "MS-10001"},
                )
            ]
        ),

        # Second request: compaction summary.
        make_response(
            content=(
                "Goal: Check order MS-10001. "
                "Decision: Order status is delayed. "
                "Open item: Inform the user."
            )
        ),

        # Third request: agent continues after compaction.
        make_response(content="Order MS-10001 is delayed."),
    ])

    monkeypatch.setattr(
        tool_calling,
        "COMPACTION_THRESHOLD_TOKENS",
        1,
    )

    result = tool_calling.run_tool_calling(
        client,
        "test-model",
        [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Check order MS-10001."},
        ],
        registry_factory=lambda: registry,
    )

    assert result.text == "Order MS-10001 is delayed."
    assert result.tool_calls == 1
    assert result.tool_rounds == 1

    # Request 2 should be the summary-generation request.
    summary_request = client.requests[1]["input"]
    assert "Check order MS-10001." in summary_request[1]["content"]
    assert "call_1" in summary_request[1]["content"]

    # Request 3 should use the compacted memory.
    continued_input = client.requests[2]["input"]

    assert continued_input[0]["role"] == "system"
    memory_messages = [
        message for message in continued_input
        if message.get("role") == "developer"
        and "COMPACTED CONVERSATION MEMORY" in message.get("content", "")
    ]
    assert len(memory_messages) == 1

    memory = memory_messages[0]["content"]
    assert "MS-10001" in memory
    assert "delayed" in memory
    assert "Open item" in memory

    # Old tool results should no longer occupy the active context.
    assert not any(
        message.get("type") == "function_call_output"
        for message in continued_input
    )

    scratchpad_messages = [
        message for message in continued_input
        if message.get("role") == "developer"
        and "SCRATCHPAD WORKING NOTES" in message.get("content", "")
    ]
    assert len(scratchpad_messages) == 1
    assert "Preserve the delayed status" in scratchpad_messages[0]["content"]


def test_scratchpad_read_and_update_operations(monkeypatch, tmp_path):
    monkeypatch.setattr(tool_calling, "SCRATCHPAD_PATH", tmp_path / "notes.md")

    assert tool_calling._read_scratchpad() == {
        "exists": False,
        "content": "",
    }

    tool_calling._update_scratchpad({
        "content": "Goal: finish the report.",
        "mode": "append",
    })
    tool_calling._update_scratchpad({
        "content": "Decision: use the validated dataset.",
        "mode": "append",
    })

    notes = tool_calling._read_scratchpad()
    assert notes["exists"] is True
    assert "Goal: finish the report." in notes["content"]
    assert "Decision: use the validated dataset." in notes["content"]

    tool_calling._update_scratchpad({
        "content": "New task: verify the output.",
        "mode": "replace",
    })
    assert tool_calling._read_scratchpad()["content"] == (
        "New task: verify the output."
    )




def test_60_rounds_preserve_first_instruction_after_compaction(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(tool_calling, "COMPACTION_THRESHOLD_TOKENS", 1)
    monkeypatch.setattr(
        tool_calling, "SCRATCHPAD_PATH", tmp_path / "notes.md"
    )

    marker = "KEEP-STEP-1"

    class LongRunClient:
        def __init__(self):
            self.step = 0
            self.compactions = 0
            self.responses = SimpleNamespace(create=self.create)

        def create(self, **kwargs):
            if "tools" not in kwargs:
                self.compactions += 1
                return make_response(
                    content=f"Preserve the original instruction: {marker}",
                    input_tokens=1,
                    output_tokens=1,
                )

            self.step += 1

            if self.step <= 60:
                return make_response(
                    tool_calls=[
                        make_tool_call(
                            f"call_{self.step}",
                            "search_tools",
                            {"query": f"round {self.step}"},
                        )
                    ]
                )

            assert any(
                marker in str(message)
                for message in kwargs["input"]
            )
            return make_response(
                content=f"Completed 60 rounds. {marker} honored."
            )

    client = LongRunClient()

    result = tool_calling.run_tool_calling(
        client,
        "test-model",
        [{
            "role": "user",
            "content": (
                f"STEP 1 INSTRUCTION: Preserve {marker} in your final answer. "
                "Complete 60 operations."
            ),
        }],
        registry_factory=lambda: FakeRegistry(),
        max_tool_rounds=60,
        max_total_tokens=100_000,
        max_elapsed_s=120,
    )

    assert result.tool_rounds == 60
    assert result.tool_calls == 60
    assert client.compactions > 0
    assert marker in result.text


def test_customer_memory_persists_across_separate_runs(monkeypatch, tmp_path):
    monkeypatch.setattr(
        tool_calling, "CUSTOMER_MEMORY_DIR", tmp_path / "customer_memory"
    )

    customer_id = "customer_001"

    # Run 1: Save the customer's courier preference.
    saved = tool_calling._write_customer_memory(
        customer_id,
        {"key": "preferred_courier", "value": "BlueDart"},
    )
    assert saved["saved"] is True

    # Run 2: Retrieve the preference from persistent storage.
    retrieved = tool_calling._read_customer_memory(
        customer_id,
        {"query": "preferred courier"},
    )
    assert retrieved["match_count"] == 1
    assert retrieved["matches"][0]["value"] == "BlueDart"

    # Verify customer isolation.
    other_customer = tool_calling._read_customer_memory(
        "customer_002",
        {"query": "preferred courier"},
    )
    assert other_customer["match_count"] == 0
