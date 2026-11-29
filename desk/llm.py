"""Thin wrapper around the OpenAI Chat Completions API."""
import sys                                          
from openai import DefaultHttpxClient, OpenAI       
from .faults import FaultInjectingTransport, parse_spec
import time
from dataclasses import dataclass
from tracemalloc import start
from .retry import call_with_retries
from .config import Settings

SYSTEM_PROMPT = (
    "You are Desk, the customer-operations assistant for Meridian Supply Co., "
    "a B2B distributor of industrial supplies. You help with orders, products "
    "and company policy. Be concise and professional."
)


@dataclass(frozen=True)
class LLMReply:
    text: str
    input_tokens: int
    output_tokens: int
    reasoning_tokens: int      
    latency_s: float   
    attempts: int        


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


def ask(
    client: OpenAI, model: str, question: str, *, temperature: float | None = None
) -> LLMReply:
    """Single stateless question (Challenge 1 behaviour, unchanged)."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    return complete(client, model, messages, temperature=temperature)
