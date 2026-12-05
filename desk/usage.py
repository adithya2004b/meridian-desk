"""Pure functions for usage accounting. No I/O → easy to unit-test."""

import json
from functools import lru_cache
from typing import Any

import tiktoken

from .llm import LLMReply


@lru_cache(maxsize=32)
def _get_encoding(model: str):
    """Get the model's tokenizer, falling back for unknown model names."""
    try:
        return tiktoken.encoding_for_model(model)
    except KeyError:
        return tiktoken.get_encoding("cl100k_base")


def _serialize_for_counting(value: Any) -> str:
    """Convert message/tool data into text that can be token-counted."""
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)


def measure_context_tokens(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    model: str,
) -> dict[str, int]:
    """Estimate context tokens by category for one model request.

    These are local estimates, not exact provider-reported token counts.
    """
    encoding = _get_encoding(model)

    counts = {
        "system_prompt": 0,
        "tool_definitions": 0,
        "conversation_history": 0,
        "tool_results": 0,
    }

    for message in messages:
        if not isinstance(message, dict):
            counts["conversation_history"] += len(
                encoding.encode(_serialize_for_counting(message))
            )
            continue

        if message.get("role") == "system":
            text = _serialize_for_counting(message.get("content", ""))
            counts["system_prompt"] += len(encoding.encode(text))

        elif message.get("type") == "function_call_output":
            text = _serialize_for_counting(message.get("output", ""))
            counts["tool_results"] += len(encoding.encode(text))

        else:
            text = _serialize_for_counting(message)
            counts["conversation_history"] += len(encoding.encode(text))

    tool_text = _serialize_for_counting(tools)
    counts["tool_definitions"] = len(encoding.encode(tool_text))

    counts["estimated_total"] = sum(counts.values())
    return counts


def estimate_cost_usd(
    input_tokens: int,
    output_tokens: int,
    price_in_per_1m: float | None,
    price_out_per_1m: float | None,
) -> float | None:
    if price_in_per_1m is None or price_out_per_1m is None:
        return None
    return (input_tokens * price_in_per_1m + output_tokens * price_out_per_1m) / 1_000_000


def format_footer(reply: LLMReply, cost_usd: float | None) -> str:
    cost = f"${cost_usd:.6f}" if cost_usd is not None else "n/a (set DESK_PRICE_*_PER_1M)"
    reasoning = f" (incl. {reply.reasoning_tokens} reasoning)" if reply.reasoning_tokens else ""
    retries = f" | attempts={reply.attempts}" if reply.attempts > 1 else ""
    ttft = f" | first token {reply.ttft_s:.2f}s" if reply.ttft_s is not None else ""
    return (
        f"[in={reply.input_tokens} out={reply.output_tokens}{reasoning} tokens"
        f" | {reply.latency_s:.2f}s{ttft} | est. cost {cost}{retries}]"
    )
