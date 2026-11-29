"""Pure functions for usage accounting. No I/O → easy to unit-test."""
from .llm import LLMReply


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
    
