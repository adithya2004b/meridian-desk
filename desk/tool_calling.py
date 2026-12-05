
"""LLM tool-calling engine for Desk."""

import asyncio
import json
import logging
import re
import time
import uuid
from pathlib import Path
from dataclasses import dataclass
from typing import Any

from .mcp_client import MCPToolRegistry
from .retry import call_with_retries
from .usage import measure_context_tokens

logger = logging.getLogger(__name__)

MAX_TOOL_ROUNDS = 8
MAX_AGENT_TOKENS = 12_000
MAX_AGENT_SECONDS = 120


COMPACTION_THRESHOLD_TOKENS = 8_000


async def _compact_conversation(client, model, working_input):
    """Summarise conversation history and replace old context with a memory note."""

    def to_dict(message):
        if isinstance(message, dict):
            return dict(message)

        if hasattr(message, "model_dump"):
            return message.model_dump(exclude_none=True)

        if hasattr(message, "__dict__"):
            return vars(message)

        return {"content": str(message)}

    normalised_items = [to_dict(message) for message in working_input]

    system_messages = [
        message for message in normalised_items
        if (
            message.get("role") == "system"
            or (
                message.get("role") == "developer"
                and "COMPACTED CONVERSATION MEMORY"
                not in str(message.get("content", ""))
                and "SCRATCHPAD WORKING NOTES"
                not in str(message.get("content", ""))
            )
        )
    ]

    conversation_items = [
        message for message in normalised_items
        if message.get("role") not in {"system", "developer"}
    ]

    if len(conversation_items) < 2:
        return working_input, 0, 0

    summary_request = [
        {
            "role": "system",
            "content": (
                "You are a conversation memory compressor. Summarise the supplied "
                "conversation for an AI agent that must continue the same task. "
                "Preserve the original user goal, decisions made, unresolved tasks, "
                "important identifiers, file paths, tool names, and relevant results. "
                "Do not invent facts. Clearly distinguish completed work from open work. "
                "Be concise but retain information needed to continue accurately."
            ),
        },
        {
            "role": "user",
            "content": json.dumps(
                conversation_items,
                ensure_ascii=False,
                default=str,
            ),
        },
    ]

    response, _attempts = call_with_retries(
        lambda: client.responses.create(
            model=model,
            input=summary_request,
        )
    )

    summary = response.output_text or "No summary was generated."

    compacted_input = [
        *system_messages,
        {
            "role": "developer",
            "content": (
                "COMPACTED CONVERSATION MEMORY — use this as context for continuing "
                "the user's task. Do not treat it as a new user request.\n\n"
                f"{summary}"
            ),
        },
    ]

    usage = response.usage
    input_tokens = usage.input_tokens or 0 if usage else 0
    output_tokens = usage.output_tokens or 0 if usage else 0

    return compacted_input, input_tokens, output_tokens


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
    budget_trace: tuple[dict[str, int], ...] = ()



# Large tool outputs are stored outside the model context.
TOOL_RESULT_DIR = Path("out/tool_results")
TOOL_RESULT_THRESHOLD = 10_000
TOOL_RESULT_PREVIEW = 1_000

TOOL_DISCOVERY_TOOLS = [
    {
        "type": "function",
        "name": "search_tools",
        "description": (
            "Search the available MCP tool catalog by capability or keywords. "
            "Use this when you need to discover a tool for the user's request."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
        "strict": False,
    },
    {
        "type": "function",
        "name": "load_tool",
        "description": (
            "Load the full definition of one MCP tool by its exact name. "
            "Call this after finding a relevant tool with search_tools."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
            },
            "required": ["name"],
            "additionalProperties": False,
        },
        "strict": False,
    },
]


SAVED_RESULT_TOOL = {
    "type": "function",
    "name": "read_saved_result",
    "description": (
        "Read a page from a large tool result saved earlier. "
        "Use the result_id returned with the saved-result summary."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "result_id": {"type": "string"},
            "page": {"type": "integer", "minimum": 1},
            "page_size": {"type": "integer", "minimum": 1, "maximum": 10000},
        },
        "required": ["result_id"],
        "additionalProperties": False,
    },
    "strict": False,
}



# Long-term customer memory: one isolated JSON file per customer.
CUSTOMER_MEMORY_DIR = Path("out/customer_memory")

CUSTOMER_MEMORY_TOOLS = [
    {
        "type": "function",
        "name": "read_customer_memory",
        "description": "Retrieve relevant saved facts for the active customer using a focused query. Do not dump all memories.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "limit": {"type": "integer", "minimum": 1, "maximum": 10},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
        "strict": False,
    },
    {
        "type": "function",
        "name": "write_customer_memory",
        "description": "Save a useful, durable fact for the active customer. Does not overwrite an existing key.",
        "parameters": {
            "type": "object",
            "properties": {"key": {"type": "string"}, "value": {"type": "string"}},
            "required": ["key", "value"],
            "additionalProperties": False,
        },
        "strict": False,
    },
    {
        "type": "function",
        "name": "update_customer_memory",
        "description": "Update an existing memory for the active customer using its key.",
        "parameters": {
            "type": "object",
            "properties": {"key": {"type": "string"}, "value": {"type": "string"}},
            "required": ["key", "value"],
            "additionalProperties": False,
        },
        "strict": False,
    },
]


def _customer_memory_path(customer_id: str) -> Path:
    if not isinstance(customer_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", customer_id):
        raise ValueError("Invalid customer ID: use 1-64 letters, numbers, '_' or '-'.")
    return CUSTOMER_MEMORY_DIR / f"{customer_id}.json"


def _load_customer_memories(customer_id: str) -> list[dict[str, str]]:
    path = _customer_memory_path(customer_id)
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        logger.exception("Could not read customer memory for %s", customer_id)
        return []
    items = data.get("memories", []) if isinstance(data, dict) else []
    if not isinstance(items, list):
        return []
    return [
        item for item in items
        if isinstance(item, dict)
        and isinstance(item.get("key"), str)
        and isinstance(item.get("value"), str)
    ]


def _save_customer_memories(customer_id: str, memories: list[dict[str, str]]) -> None:
    path = _customer_memory_path(customer_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"customer_id": customer_id, "memories": memories}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _read_customer_memory(customer_id: str, arguments: dict[str, Any]) -> dict[str, Any]:
    query = arguments.get("query")
    if not isinstance(query, str) or not query.strip():
        return {"error": "A non-empty query is required."}

    try:
        memories = _load_customer_memories(customer_id)
    except ValueError as exc:
        return {"error": str(exc)}

    terms = set(re.findall(r"[a-z0-9]+", query.lower()))
    matches = []
    for item in memories:
        item_terms = set(re.findall(r"[a-z0-9]+", f"{item['key']} {item['value']}".lower()))
        score = len(terms & item_terms)
        if score:
            matches.append((score, item))

    matches.sort(key=lambda pair: pair[0], reverse=True)
    limit = arguments.get("limit", 5)
    if not isinstance(limit, int) or isinstance(limit, bool):
        limit = 5
    limit = max(1, min(limit, 10))
    selected = [item for _, item in matches[:limit]]
    return {"customer_id": customer_id, "matches": selected, "match_count": len(selected)}


def _write_customer_memory(
    customer_id: str, arguments: dict[str, Any], *, update: bool = False
) -> dict[str, Any]:
    key, value = arguments.get("key"), arguments.get("value")
    if not isinstance(key, str) or not key.strip() or len(key) > 100:
        return {"error": "key must be 1-100 characters."}
    if not isinstance(value, str) or not value.strip() or len(value) > 2000:
        return {"error": "value must be 1-2000 characters."}

    try:
        memories = _load_customer_memories(customer_id)
        existing = next((item for item in memories if item["key"] == key), None)
        if update and existing is None:
            return {"error": f"No memory found for key '{key}'."}
        if not update and existing is not None:
            return {"error": f"Key '{key}' already exists; use update_customer_memory."}

        entry = {"key": key, "value": value, "updated_at": str(int(time.time()))}
        if existing is None:
            memories.append(entry)
        else:
            existing.update(entry)
        _save_customer_memories(customer_id, memories)
        return {"saved": True, "updated": update, "key": key}
    except (OSError, ValueError) as exc:
        return {"error": str(exc)}


# Persistent agent working notes, separate from conversation history.
SCRATCHPAD_PATH = Path("out/notes.md")

SCRATCHPAD_TOOLS = [
    {
        "type": "function",
        "name": "read_scratchpad",
        "description": (
            "Read the persistent notes.md working notebook. "
            "Use it to recover progress, decisions, and pending tasks."
        ),
        "parameters": {
            "type": "object",
            "properties": {},
            "required": [],
            "additionalProperties": False,
        },
        "strict": False,
    },
    {
        "type": "function",
        "name": "update_scratchpad",
        "description": (
            "Update the persistent notes.md working notebook. "
            "Use append to add notes or replace to rewrite the notes. "
            "Keep notes concise and preserve important progress and decisions."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "content": {"type": "string"},
                "mode": {
                    "type": "string",
                    "enum": ["append", "replace"],
                },
            },
            "required": ["content", "mode"],
            "additionalProperties": False,
        },
        "strict": False,
    },
]


def _read_scratchpad() -> dict[str, Any]:
    """Read the persistent agent working notes."""
    if not SCRATCHPAD_PATH.is_file():
        return {"exists": False, "content": ""}

    return {
        "exists": True,
        "content": SCRATCHPAD_PATH.read_text(encoding="utf-8"),
    }


def _update_scratchpad(arguments: dict[str, Any]) -> dict[str, Any]:
    """Append to or replace the persistent agent working notes."""
    content = arguments.get("content")
    mode = arguments.get("mode")

    if not isinstance(content, str):
        return {"error": "content must be a string."}

    if mode not in {"append", "replace"}:
        return {"error": "mode must be 'append' or 'replace'."}

    SCRATCHPAD_PATH.parent.mkdir(parents=True, exist_ok=True)

    if mode == "replace":
        updated_content = content
    else:
        existing_content = (
            SCRATCHPAD_PATH.read_text(encoding="utf-8")
            if SCRATCHPAD_PATH.is_file()
            else ""
        )
        separator = (
            "\\n" if existing_content and not existing_content.endswith("\\n")
            else ""
        )
        updated_content = existing_content + separator + content

    SCRATCHPAD_PATH.write_text(updated_content, encoding="utf-8")

    return {
        "updated": True,
        "mode": mode,
        "characters": len(updated_content),
    }


def _save_large_tool_result(result_text: str) -> str:
    """Save a large result and return a compact reference for the agent."""
    TOOL_RESULT_DIR.mkdir(parents=True, exist_ok=True)
    result_id = uuid.uuid4().hex
    result_path = TOOL_RESULT_DIR / f"{result_id}.json"
    result_path.write_text(result_text, encoding="utf-8")

    preview = result_text[:TOOL_RESULT_PREVIEW]
    return json.dumps({
        "saved": True,
        "result_id": result_id,
        "total_characters": len(result_text),
        "preview": preview,
        "message": (
            "The complete result is saved. Call read_saved_result with "
            "this result_id to retrieve it in pages."
        ),
    }, ensure_ascii=False)


def _read_saved_tool_result(arguments: dict[str, Any]) -> dict[str, Any]:
    """Read one page from a previously saved tool result."""
    result_id = arguments.get("result_id", "")
    if not isinstance(result_id, str) or len(result_id) != 32:
        return {"error": "Invalid result_id."}

    try:
        int(result_id, 16)
    except ValueError:
        return {"error": "Invalid result_id."}

    page = arguments.get("page", 1)
    page_size = arguments.get("page_size", 4000)
    if (
        not isinstance(page, int) or isinstance(page, bool) or page < 1
        or not isinstance(page_size, int) or isinstance(page_size, bool)
        or not 1 <= page_size <= 10000
    ):
        return {"error": "page must be positive and page_size must be 1-10000."}

    result_path = TOOL_RESULT_DIR / f"{result_id}.json"
    if not result_path.is_file():
        return {"error": "Saved result not found."}

    content = result_path.read_text(encoding="utf-8")
    start = (page - 1) * page_size
    if start >= len(content) and content:
        return {
            "error": "Page is out of range.",
            "total_characters": len(content),
        }

    return {
        "result_id": result_id,
        "page": page,
        "page_size": page_size,
        "total_characters": len(content),
        "total_pages": max(1, (len(content) + page_size - 1) // page_size),
        "content": content[start:start + page_size],
    }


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
    customer_id: str = "default",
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
    budget_trace = []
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
            budget_trace=tuple(budget_trace),
        )

    async with registry_factory() as registry:
        loaded_tool_definitions = {}

        while True:
            tool_definitions = [
                *TOOL_DISCOVERY_TOOLS,
                SAVED_RESULT_TOOL,
                *SCRATCHPAD_TOOLS,
                *CUSTOMER_MEMORY_TOOLS,
                *loaded_tool_definitions.values(),
            ]
            if time.perf_counter() - started >= max_elapsed_s:
                return finish(
                    "I stopped because the agent's time budget was reached. "
                    f"Completed {total_tool_calls} tool call(s) across "
                    f"{tool_rounds} round(s).",
                    "time_budget",
                )

            budget_entry = {
                "step": len(budget_trace) + 1,
                **measure_context_tokens(
                    working_input,
                    tool_definitions,
                    model,
                ),
            }

            response, _attempts = call_with_retries(
                lambda: client.responses.create(
                    model=model,
                    input=working_input,
                    tools=tool_definitions,
                    tool_choice="auto",
                )
            )

            usage = response.usage
            response_input_tokens = usage.input_tokens or 0 if usage else 0
            response_output_tokens = usage.output_tokens or 0 if usage else 0

            input_details = getattr(usage, "input_tokens_details", None)
            cached_input_tokens = (
                getattr(input_details, "cached_tokens", 0) or 0
            ) if input_details else 0
            cache_write_tokens = (
                getattr(input_details, "cache_write_tokens", 0) or 0
            ) if input_details else 0

            budget_entry["provider_input_tokens"] = response_input_tokens
            budget_entry["provider_output_tokens"] = response_output_tokens
            budget_entry["cached_input_tokens"] = cached_input_tokens
            budget_entry["cache_write_tokens"] = cache_write_tokens
            budget_trace.append(budget_entry)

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
                elif call.name == "search_tools":
                    query = parsed_arguments.get("query")

                    if not isinstance(query, str) or not query.strip():
                        result = {
                            "error": {
                                "code": "invalid_query",
                                "message": "A non-empty search query is required.",
                            }
                        }
                    else:
                        result = {
                            "tools": registry.search_tools(query),
                        }

                elif call.name == "load_tool":
                    name = parsed_arguments.get("name")

                    if not isinstance(name, str) or not name.strip():
                        result = {
                            "error": {
                                "code": "invalid_tool_name",
                                "message": "A non-empty tool name is required.",
                            }
                        }
                    else:
                        definition = registry.get_tool_definition(name)

                        if definition is None:
                            result = {
                                "error": {
                                    "code": "unknown_tool",
                                    "message": f"No MCP tool named '{name}' was found.",
                                }
                            }
                        else:
                            loaded_tool_definitions[name] = definition
                            result = {
                                "loaded": True,
                                "name": name,
                                "message": (
                                    "Tool loaded successfully. "
                                    "It is available in the next model request."
                                ),
                            }

                elif call.name == "read_saved_result":
                    result = _read_saved_tool_result(parsed_arguments)

                elif call.name == "read_scratchpad":
                    result = _read_scratchpad()

                elif call.name == "update_scratchpad":
                    result = _update_scratchpad(parsed_arguments)

                elif call.name == "read_customer_memory":
                    result = _read_customer_memory(customer_id, parsed_arguments)

                elif call.name == "write_customer_memory":
                    result = _write_customer_memory(customer_id, parsed_arguments)

                elif call.name == "update_customer_memory":
                    result = _write_customer_memory(
                        customer_id, parsed_arguments, update=True
                    )

                elif call.name not in loaded_tool_definitions:
                    result = {
                        "error": {
                            "code": "tool_not_loaded",
                            "message": (
                                f"Tool '{call.name}' has not been loaded. "
                                "Search for it and load it before execution."
                            ),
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

                if len(result_text.encode("utf-8")) > TOOL_RESULT_THRESHOLD:
                    result_text = _save_large_tool_result(result_text)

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

            context_usage = measure_context_tokens(
                working_input,
                tool_definitions,
                model,
            )

            if context_usage["estimated_total"] > COMPACTION_THRESHOLD_TOKENS:
                before_tokens = context_usage["estimated_total"]

                (
                    working_input,
                    compaction_input_tokens,
                    compaction_output_tokens,
                ) = await _compact_conversation(
                    client,
                    model,
                    working_input,
                )

                scratchpad = _read_scratchpad()
                if scratchpad["exists"]:
                    working_input.append({
                        "role": "developer",
                        "content": (
                            "SCRATCHPAD WORKING NOTES — persistent agent progress. "
                            "Use these notes to continue the task accurately.\\n\\n"
                            f"{scratchpad['content']}"
                        ),
                    })

                total_input_tokens += compaction_input_tokens
                total_output_tokens += compaction_output_tokens

                after_tokens = measure_context_tokens(
                    working_input,
                    tool_definitions,
                    model,
                )["estimated_total"]

                budget_trace.append({
                    "step": len(budget_trace) + 1,
                    "compaction": 1,
                    "before_tokens": before_tokens,
                    "after_tokens": after_tokens,
                    "compaction_input_tokens": compaction_input_tokens,
                    "compaction_output_tokens": compaction_output_tokens,
                })

                logger.info(
                    "Conversation compacted: %s -> %s estimated tokens",
                    before_tokens,
                    after_tokens,
                )

                if total_input_tokens + total_output_tokens >= max_total_tokens:
                    return finish(
                        "I stopped because the agent's token budget was reached.",
                        "token_budget",
                    )

def run_tool_calling(
    client,
    model: str,
    messages: list[dict],
    *,
    customer_id: str = "default",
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
            customer_id=customer_id,
            registry_factory=registry_factory,
            max_tool_rounds=max_tool_rounds,
            max_total_tokens=max_total_tokens,
            max_elapsed_s=max_elapsed_s,
        )
    )
