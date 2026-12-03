
"""LLM tool-calling engine for Desk."""

import asyncio
import json
import logging
import time
from dataclasses import dataclass
from typing import Any

from .mcp_client import MCPToolRegistry
from .retry import call_with_retries

logger = logging.getLogger(__name__)

MAX_TOOL_ROUNDS = 8
MAX_AGENT_TOKENS = 12_000
MAX_AGENT_SECONDS = 120


@dataclass(frozen=True)
class ToolCallingReply:
    text: str
    input_tokens: int
    output_tokens: int
    latency_s: float
    tool_calls: int
    tool_rounds: int
    stop_reason: str | None = None
    trace: tuple[dict[str, Any], ...] = ()


def _serialize_tool_result(result) -> dict[str, Any]:
    """Convert an MCP result into JSON-serializable agent output."""

    if result.is_error:
        messages = [
            item.text
            for item in result.content
            if hasattr(item, "text")
        ]
        return {
            "error": {
                "code": "mcp_tool_error",
                "message": " ".join(messages) or "MCP tool execution failed.",
            }
        }

    if result.structured_content is not None:
        return result.structured_content

    return {
        "content": [
            item.text if hasattr(item, "text") else str(item)
            for item in result.content
        ]
    }


async def _run_tool_calling(
    client,
    model: str,
    messages: list[dict],
    *,
    registry_factory=MCPToolRegistry,
    max_tool_rounds: int = MAX_TOOL_ROUNDS,
    max_total_tokens: int = MAX_AGENT_TOKENS,
    max_elapsed_s: float = MAX_AGENT_SECONDS,
) -> ToolCallingReply:
    """Run a bounded agent loop using dynamically discovered MCP tools."""

    if max_tool_rounds < 1:
        raise ValueError("max_tool_rounds must be at least 1.")
    if max_total_tokens < 1:
        raise ValueError("max_total_tokens must be at least 1.")
    if max_elapsed_s <= 0:
        raise ValueError("max_elapsed_s must be greater than zero.")

    working_input = [dict(message) for message in messages]
    total_input_tokens = 0
    total_output_tokens = 0
    total_tool_calls = 0
    tool_rounds = 0
    started = time.perf_counter()
    trace = []
    seen_calls = set()

    def finish(text: str, stop_reason: str | None = None):
        return ToolCallingReply(
            text=text,
            input_tokens=total_input_tokens,
            output_tokens=total_output_tokens,
            latency_s=time.perf_counter() - started,
            tool_calls=total_tool_calls,
            tool_rounds=tool_rounds,
            stop_reason=stop_reason,
            trace=tuple(trace),
        )

    async with registry_factory() as registry:
        while True:
            if time.perf_counter() - started >= max_elapsed_s:
                return finish(
                    "I stopped because the agent's time budget was reached. "
                    f"Completed {total_tool_calls} tool call(s) across "
                    f"{tool_rounds} round(s).",
                    "time_budget",
                )

            response, _attempts = call_with_retries(
                lambda: client.responses.create(
                    model=model,
                    input=working_input,
                    tools=registry.definitions,
                    tool_choice="auto",
                )
            )

            usage = response.usage
            response_input_tokens = usage.input_tokens or 0 if usage else 0
            response_output_tokens = usage.output_tokens or 0 if usage else 0

            total_input_tokens += response_input_tokens
            total_output_tokens += response_output_tokens
            total_tokens = total_input_tokens + total_output_tokens

            requested_calls = [
                item for item in response.output
                if item.type == "function_call"
            ]

            if not requested_calls:
                return finish(response.output_text or "")

            if time.perf_counter() - started >= max_elapsed_s:
                return finish(
                    "I stopped because the agent's time budget was reached. "
                    f"Completed {total_tool_calls} tool call(s).",
                    "time_budget",
                )

            if total_tokens >= max_total_tokens:
                return finish(
                    "I stopped because the agent's token budget was reached. "
                    f"Completed {total_tool_calls} tool call(s) across "
                    f"{tool_rounds} round(s).",
                    "token_budget",
                )

            if tool_rounds >= max_tool_rounds:
                return finish(
                    "I couldn't complete the request because the maximum "
                    "number of tool-call rounds was reached. "
                    f"Completed {total_tool_calls} tool call(s).",
                    "max_tool_rounds",
                )

            working_input.extend(response.output)

            for call in requested_calls:
                try:
                    parsed_arguments = (
                        json.loads(call.arguments)
                        if isinstance(call.arguments, str)
                        else call.arguments
                    )

                    if not isinstance(parsed_arguments, dict):
                        raise ValueError("Tool arguments must be a JSON object.")

                    canonical_arguments = json.dumps(
                        parsed_arguments,
                        sort_keys=True,
                        separators=(",", ":"),
                        ensure_ascii=False,
                    )
                except (json.JSONDecodeError, TypeError, ValueError):
                    parsed_arguments = None
                    canonical_arguments = str(call.arguments)

                signature = (call.name, canonical_arguments)

                if signature in seen_calls:
                    return finish(
                        "I stopped because the agent repeated an identical "
                        "tool call. The repeated call was not executed. "
                        f"Completed {total_tool_calls} tool call(s).",
                        "repeated_tool_call",
                    )

                seen_calls.add(signature)

                if parsed_arguments is None:
                    result = {
                        "error": {
                            "code": "invalid_arguments",
                            "message": "Tool arguments must be a valid JSON object.",
                        }
                    }
                else:
                    try:
                        mcp_result = await registry.call_tool(
                            call.name,
                            parsed_arguments,
                        )
                        result = _serialize_tool_result(mcp_result)
                    except Exception:
                        logger.exception("MCP tool execution failed: %s", call.name)
                        result = {
                            "error": {
                                "code": "tool_execution_error",
                                "message": f"Tool {call.name} failed while executing.",
                            }
                        }

                result_text = json.dumps(
                    result,
                    ensure_ascii=False,
                    default=str,
                )

                trace_entry = {
                    "round": tool_rounds + 1,
                    "tool": call.name,
                    "arguments": canonical_arguments,
                    "result_chars": len(result_text),
                    "input_tokens": response_input_tokens,
                    "output_tokens": response_output_tokens,
                }

                trace.append(trace_entry)

                logger.info(
                    "agent_trace %s",
                    json.dumps(trace_entry, ensure_ascii=False),
                )

                working_input.append({
                    "type": "function_call_output",
                    "call_id": call.call_id,
                    "output": result_text,
                })

                total_tool_calls += 1

            tool_rounds += 1


def run_tool_calling(
    client,
    model: str,
    messages: list[dict],
    *,
    max_tool_rounds: int = MAX_TOOL_ROUNDS,
    max_total_tokens: int = MAX_AGENT_TOKENS,
    max_elapsed_s: float = MAX_AGENT_SECONDS,
    registry_factory=MCPToolRegistry,
) -> ToolCallingReply:
    """Synchronous entry point for the asynchronous MCP agent."""

    return asyncio.run(
        _run_tool_calling(
            client,
            model,
            messages,
            registry_factory=registry_factory,
            max_tool_rounds=max_tool_rounds,
            max_total_tokens=max_total_tokens,
            max_elapsed_s=max_elapsed_s,
        )
    )
