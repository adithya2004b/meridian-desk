"""LLM tool-calling engine for Desk."""

import json
import logging
import time
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ConfigDict, StrictBool, StrictStr, ValidationError

from .retry import call_with_retries
from .tools import (
    calculate,
    check_stock,
    get_order,
    search_catalog,
    search_policies,
)

logger = logging.getLogger(__name__)

MAX_TOOL_ROUNDS = 8


# ---------------------------------------------------------------------
# 1. Tool argument models
# ---------------------------------------------------------------------

class StrictToolArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")


class GetOrderArgs(StrictToolArgs):
    order_id: StrictStr


class CatalogFilters(StrictToolArgs):
    category: StrictStr | None = None
    hazardous: StrictBool | None = None


class SearchCatalogArgs(StrictToolArgs):
    query: StrictStr
    filters: CatalogFilters | None = None


class CheckStockArgs(StrictToolArgs):
    sku: StrictStr


class CalculateArgs(StrictToolArgs):
    expression: StrictStr


class SearchPoliciesArgs(StrictToolArgs):
    query: StrictStr


# ---------------------------------------------------------------------
# 2. JSON schemas exposed to the LLM
# ---------------------------------------------------------------------

TOOL_DEFINITIONS = [
    {
        "type": "function",
        "function": {
            "name": "get_order",
            "description": (
                "Look up a Meridian order using its exact order ID. "
                "Returns order status, customer information, dates, "
                "tracking details, and line items. Use this whenever "
                "the user asks about a specific order."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "string",
                        "description": "The exact Meridian order ID.",
                    }
                },
                "required": ["order_id"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_catalog",
            "description": (
                "Search the Meridian product catalog by SKU, product "
                "name, or category. Optional filters can restrict "
                "results by category or hazardous-product status. "
                "Use this when the user asks to find or compare products."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "SKU, product name, or category to search.",
                    },
                    "filters": {
                        "type": "object",
                        "properties": {
                            "category": {"type": "string"},
                            "hazardous": {"type": "boolean"},
                        },
                        "additionalProperties": False,
                    },
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_stock",
            "description": (
                "Check current available stock for an exact product SKU. "
                "Use this when the user asks whether a product is in stock "
                "or how many units are available."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "sku": {
                        "type": "string",
                        "description": "The exact product SKU.",
                    }
                },
                "required": ["sku"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": (
                "Perform arithmetic accurately using a safe calculator. "
                "Use this for all calculations involving prices, totals, "
                "discounts, percentages, quantities, or other arithmetic. "
                "Pass the arithmetic expression as a string."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Arithmetic expression to evaluate.",
                    }
                },
                "required": ["expression"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_policies",
            "description": (
                "Search Meridian's policy documents for relevant clauses. "
                "Use this when the user asks about returns, refunds, "
                "warranties, delivery policies, or other company policies. "
                "Base policy answers on the retrieved document text."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Question or topic to search in policy documents.",
                    }
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
]

RESPONSES_TOOL_DEFINITIONS = [
    {
        "type": "function",
        **definition["function"],
    }
    for definition in TOOL_DEFINITIONS
]


# ---------------------------------------------------------------------
# 3. Tool execution and argument validation
# ---------------------------------------------------------------------

ARGUMENT_MODELS = {
    "get_order": GetOrderArgs,
    "search_catalog": SearchCatalogArgs,
    "check_stock": CheckStockArgs,
    "calculate": CalculateArgs,
    "search_policies": SearchPoliciesArgs,
}


def _error(code: str, message: str) -> dict[str, Any]:
    return {"error": {"code": code, "message": message}}


def execute_tool(
    name: str,
    arguments: str | dict[str, Any],
    *,
    retriever=None,
    round_number: int | None = None,
) -> dict[str, Any]:
    """Validate and execute one tool call. Errors are returned as data."""

    started = time.perf_counter()
    status = "success"
    log_arguments = arguments

    try:
        model = ARGUMENT_MODELS.get(name)

        if model is None:
            status = "error"
            return _error("unknown_tool", f"Unknown tool: {name}")

        try:
            payload = json.loads(arguments) if isinstance(arguments, str) else arguments

            if not isinstance(payload, dict):
                raise ValueError("Tool arguments must be a JSON object.")

            validated = model.model_validate(payload)
            log_arguments = validated.model_dump(exclude_none=True)

        except (json.JSONDecodeError, ValueError, TypeError, ValidationError) as exc:
            status = "error"
            return _error(
                "invalid_arguments",
                f"Invalid arguments for {name}: {exc}",
            )

        args = validated.model_dump(exclude_none=True)

        if name == "get_order":
            result = get_order(**args)

        elif name == "search_catalog":
            result = search_catalog(**args)

        elif name == "check_stock":
            result = check_stock(**args)

        elif name == "calculate":
            result = calculate(**args)

        elif name == "search_policies":
            if retriever is None:
                status = "error"
                return _error(
                    "policy_retriever_unavailable",
                    "Policy search is unavailable because no retriever was configured.",
                )

            result = search_policies(retriever=retriever, **args)

        else:
            status = "error"
            return _error("unknown_tool", f"Unknown tool: {name}")

        if isinstance(result, dict) and "error" in result:
            status = "error"

        return result

    except Exception:
        # A tool failure must not crash the entire conversation.
        status = "error"
        logger.exception("Tool execution failed: %s", name)

        return _error(
            "tool_execution_error",
            f"Tool {name} failed while executing. Please try again.",
        )

    finally:
        elapsed_ms = (time.perf_counter() - started) * 1000
        logger.info(
            "round=%s tool=%s arguments=%s status=%s duration_ms=%.1f",
            round_number if round_number is not None else "-",
            name,
            json.dumps(log_arguments, ensure_ascii=False, default=str),
            status,
            elapsed_ms,
    )


# ---------------------------------------------------------------------
# 4. Result returned to the CLI
# ---------------------------------------------------------------------

@dataclass(frozen=True)
class ToolCallingReply:
    text: str
    input_tokens: int
    output_tokens: int
    latency_s: float
    tool_calls: int
    tool_rounds: int


# ---------------------------------------------------------------------
# 5. LLM <-> tool execution loop
# ---------------------------------------------------------------------


def run_tool_calling(
    client,
    model: str,
    messages: list[dict],
    *,
    retriever=None,
    max_tool_rounds: int = MAX_TOOL_ROUNDS,
) -> ToolCallingReply:
    """Run the Responses API tool-calling cycle."""

    if max_tool_rounds < 1:
        raise ValueError("max_tool_rounds must be at least 1.")

    working_input = [dict(message) for message in messages]

    total_input_tokens = 0
    total_output_tokens = 0
    total_tool_calls = 0
    tool_rounds = 0

    started = time.perf_counter()

    while True:
        response, _attempts = call_with_retries(
            lambda: client.responses.create(
                model=model,
                input=working_input,
                tools=RESPONSES_TOOL_DEFINITIONS,
                tool_choice="auto",
            )
        )

        usage = response.usage

        if usage is not None:
            total_input_tokens += usage.input_tokens or 0
            total_output_tokens += usage.output_tokens or 0

        requested_calls = [
            item
            for item in response.output
            if item.type == "function_call"
        ]

        # No function calls means the model has produced its final answer.
        if not requested_calls:
            return ToolCallingReply(
                text=response.output_text or "",
                input_tokens=total_input_tokens,
                output_tokens=total_output_tokens,
                latency_s=time.perf_counter() - started,
                tool_calls=total_tool_calls,
                tool_rounds=tool_rounds,
            )

        # Stop before executing another round if the safety limit is reached.
        if tool_rounds >= max_tool_rounds:
            return ToolCallingReply(
                text=(
                    "I couldn't complete the request because the maximum "
                    "number of tool-call rounds was reached. Please try "
                    "a more specific request."
                ),
                input_tokens=total_input_tokens,
                output_tokens=total_output_tokens,
                latency_s=time.perf_counter() - started,
                tool_calls=total_tool_calls,
                tool_rounds=tool_rounds,
            )

        # Preserve all assistant output items, including function calls.
        working_input.extend(response.output)

        # Execute every function call requested by the model.
        for call in requested_calls:
            result = execute_tool(
                call.name,
                call.arguments,
                retriever=retriever,
                round_number=tool_rounds + 1,
            )

            working_input.append({
                "type": "function_call_output",
                "call_id": call.call_id,
                "output": json.dumps(result, ensure_ascii=False),
            })

            total_tool_calls += 1

        tool_rounds += 1
