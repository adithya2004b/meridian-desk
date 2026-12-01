"""Ch3: turn one customer email into a validated OrderRequest."""
from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from pydantic import ValidationError

from desk.retry import LLMCallFailed, call_with_retries
from desk.schema import OrderRequest

EXTRACT_PROMPT = """\
You extract structured data from customer emails sent to Meridian Supply Co.
Rules:
- Extract only what the email states. Never guess a SKU, quantity, date, order ID or customer.
- customer: the company name from the body or signature only, never from the sender's email address.
- One request per distinct ask. Intents:
  order = buy something, or add items to an existing order;
  status = where is it / when will it ship;
  complaint = lateness, damage, wrong items, billing disputes;
  return = send goods back, RMA, refund for returned goods;
  other = quotes or prices, cancellations, credit requests, anything else.
- A delay complaint that also asks when the goods will arrive is ONE complaint.
- line_items only when the request is about specific products. Fill sku only if the
  email writes it exactly; otherwise put the customer's own words in description.
- unit: 'nos' or 'pcs' -> each. If the stated unit is not an allowed value, use null.
- requested_date: when the customer needs it, resolved against the email's Date header.
  'before X' means the day before X. A delivery date the customer quotes back to us
  is not a requested date.
- confidence: how sure you are about each request, 0 to 1. Lower it when the email is ambiguous.
"""

RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {"name": "order_request", "strict": True,
                    "schema": OrderRequest.model_json_schema()},
}
MAX_OUTPUT_TOKENS = 4000   # reasoning tokens count against this too


class ExtractionError(Exception):
    """The model answered, but we couldn't turn the answer into a valid OrderRequest."""

    def __init__(self, reason: str, raw: str | None = None) -> None:
        super().__init__(reason)
        self.reason = reason
        self.raw = raw            # kept for the M4 repair loop


@dataclass(frozen=True)
class RawExtraction:
    content: str | None
    refusal: str | None
    finish_reason: str
    input_tokens: int
    output_tokens: int
    latency_s: float
    attempts: int


def _stderr(msg: str) -> None:
    print(msg, file=sys.stderr)


def request_extraction(client, model: str, email_text: str, *,
                       sleep: Callable[[float], None] = time.sleep,
                       log: Callable[[str], None] = _stderr) -> RawExtraction:
    """One API call (with transient-error retries). Validation happens separately."""
    messages = [{"role": "system", "content": EXTRACT_PROMPT},
                {"role": "user", "content": email_text}]

    def call():
        return client.chat.completions.create(
            model=model, messages=messages, response_format=RESPONSE_FORMAT,
            max_completion_tokens=MAX_OUTPUT_TOKENS)

    start = time.perf_counter()
    resp, attempts = call_with_retries(call, sleep=sleep, log=log)
    latency = time.perf_counter() - start

    choice = resp.choices[0]
    usage = resp.usage
    return RawExtraction(
        content=choice.message.content,
        refusal=getattr(choice.message, "refusal", None),
        finish_reason=choice.finish_reason,
        input_tokens=usage.prompt_tokens if usage else 0,
        output_tokens=usage.completion_tokens if usage else 0,
        latency_s=latency,
        attempts=attempts,
    )


def parse_extraction(raw: RawExtraction) -> OrderRequest:
    """Deterministic: check the reply and run our Pydantic validators."""
    if raw.refusal:
        raise ExtractionError(f"model refused: {raw.refusal}")
    if raw.finish_reason == "length":
        raise ExtractionError("output truncated at max tokens", raw.content)
    if not raw.content:
        raise ExtractionError("empty response")
    try:
        return OrderRequest.model_validate_json(raw.content)
    except ValidationError as exc:
        raise ExtractionError(f"validation failed ({exc.error_count()} errors): {exc}",
                              raw.content) from exc


def main(argv: list[str] | None = None) -> int:
    from desk.config import ConfigError, load_settings
    from desk.llm import make_client

    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print("usage: python -m desk.extract <email.txt>", file=sys.stderr)
        return 2
    try:
        settings = load_settings()
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2

    email_text = Path(args[0]).read_text(encoding="utf-8")
    try:
        raw = request_extraction(make_client(settings), settings.model, email_text)
        result = parse_extraction(raw)
    except LLMCallFailed as exc:
        print(f"LLM call failed: {exc}", file=sys.stderr)
        return 3
    except ExtractionError as exc:
        print(f"extraction failed: {exc.reason}", file=sys.stderr)
        return 5

    print(result.model_dump_json(indent=2))
    print(f"[in={raw.input_tokens} out={raw.output_tokens} "
          f"{raw.latency_s:.2f}s attempts={raw.attempts}]", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())