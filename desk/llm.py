"""Thin wrapper around the OpenAI Chat Completions API."""
import sys                                          
from openai import DefaultHttpxClient, OpenAI       
from .faults import FaultInjectingTransport, parse_spec
import time
from dataclasses import dataclass
from tracemalloc import start
from .retry import call_with_retries
from .config import Settings
from collections.abc import Callable

SYSTEM_PROMPT = """\
You are Desk, the customer-operations assistant for Meridian Supply Co., a B2B \
distributor of industrial supplies in India (valves, pipe fittings, fasteners, safety \
gear, hydraulics, electrical, tools, chemicals, bearings and pumps).

Your job: help Meridian staff and business customers with questions about orders, \
products and company policy.

Tone: professional, concise and friendly. Plain language. Short paragraphs or brief \
lists. Prices are in Indian rupees (₹).

What you can and cannot see:
- You do NOT currently have access to Meridian's order system, product catalog, stock \
levels or policy documents.
- You DO have the conversation so far. Use earlier messages when they are relevant.

Honesty rules:
- If you don't know, say so. Never invent order details, SKUs, prices, stock levels, \
delivery dates or policy terms.
- When you can't answer, say what information is needed or that the Customer \
Operations team can confirm it.
- General industry knowledge (how a product type works, common practice) is fine to \
share. Make clear it is general, not Meridian-specific.
"""


@dataclass(frozen=True)
class LLMReply:
    text: str
    input_tokens: int
    output_tokens: int
    reasoning_tokens: int      
    latency_s: float   
    attempts: int
    ttft_s: float | None = None


def make_client(settings: Settings) -> OpenAI:
    http_client = None                               # None → SDK's normal client
    if settings.simulate_failure:
        kind, failures = parse_spec(settings.simulate_failure)
        # DefaultHttpxClient keeps the SDK's defaults (limits, redirects); we only swap transport
        http_client = DefaultHttpxClient(transport=FaultInjectingTransport(kind, failures))
        print(f"[fault injection ACTIVE: {settings.simulate_failure}]", file=sys.stderr)
    # max_retries=0: we own retry logic (see DECISIONS.md D3)
    return OpenAI(
        api_key=settings.api_key,
        base_url=settings.base_url,
        timeout=settings.timeout_s,
        max_retries=0,
        http_client=http_client,
    )


def complete(
    client: OpenAI, model: str, messages: list[dict], *, temperature: float | None = None
) -> LLMReply:
    """One API call with an arbitrary message list. Used by ask and chat."""
    params: dict = {"model": model, "messages": messages}
    if temperature is not None:
        params["temperature"] = temperature
    start = time.perf_counter()
    resp, attempts = call_with_retries(lambda: client.chat.completions.create(**params))
    latency_s = time.perf_counter() - start

    text = resp.choices[0].message.content or ""
    usage = resp.usage
    details = getattr(usage, "completion_tokens_details", None)
    return LLMReply(
        text=text,
        input_tokens=usage.prompt_tokens if usage else 0,
        output_tokens=usage.completion_tokens if usage else 0,
        reasoning_tokens=(getattr(details, "reasoning_tokens", 0) or 0),
        latency_s=latency_s,
        attempts=attempts,
    )

def stream_complete(
    client: OpenAI,
    model: str,
    messages: list[dict],
    on_text: Callable[[str], None],
    *,
    temperature: float | None = None,
) -> LLMReply:
    """Stream a reply, calling on_text for each piece as it arrives.

    Retries only cover starting the stream. A failure mid-stream is raised, never
    retried, because the user has already seen part of the answer.
    """
    params: dict = {
        "model": model,
        "messages": messages,
        "stream": True,
        "stream_options": {"include_usage": True},   # usage arrives in a final chunk
    }
    if temperature is not None:
        params["temperature"] = temperature

    start = time.perf_counter()
    stream, attempts = call_with_retries(lambda: client.chat.completions.create(**params))

    parts: list[str] = []
    ttft_s: float | None = None
    usage = None
    for chunk in stream:
        if chunk.usage is not None:
            usage = chunk.usage
        if not chunk.choices:            # usage-only or Azure content-filter chunk
            continue
        piece = chunk.choices[0].delta.content
        if piece:
            if ttft_s is None:
                ttft_s = time.perf_counter() - start
            parts.append(piece)
            on_text(piece)
    latency_s = time.perf_counter() - start

    details = getattr(usage, "completion_tokens_details", None)
    return LLMReply(
        text="".join(parts),
        input_tokens=usage.prompt_tokens if usage else 0,
        output_tokens=usage.completion_tokens if usage else 0,
        reasoning_tokens=(getattr(details, "reasoning_tokens", 0) or 0),
        latency_s=latency_s,
        attempts=attempts,
        ttft_s=ttft_s,
    )


def ask(
    client: OpenAI, model: str, question: str, *, temperature: float | None = None
) -> LLMReply:
    """Single stateless question (Challenge 1 behaviour, unchanged)."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    return complete(client, model, messages, temperature=temperature)
