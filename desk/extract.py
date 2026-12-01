"""Ch3: turn one customer email into a validated OrderRequest (with repair)."""
from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Literal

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
- Several questions with the same intent about the same order or products are ONE request.
  Split only when the intent or subject differs.
"""

REPAIR_PROMPT = """\
Your JSON failed validation:
{errors}
Return the corrected JSON for the same email. Fix only what the errors point at.
"""

RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {"name": "order_request", "strict": True,
                    "schema": OrderRequest.model_json_schema()},
}
MAX_OUTPUT_TOKENS = 4000   # reasoning tokens count against this too
MAX_REPAIRS = 2


class ExtractionError(Exception):
    """The model answered, but we couldn't turn the answer into a valid OrderRequest."""

    def __init__(self, reason: str, raw: str | None = None, *,
                 errors: list[str] | None = None, repairable: bool = False) -> None:
        super().__init__(reason)
        self.reason = reason
        self.raw = raw
        self.errors = errors or []      # compact, one line per problem: fed back to the model
        self.repairable = repairable    # only validation errors are worth a repair round


@dataclass(frozen=True)
class RawExtraction:
    content: str | None
    refusal: str | None
    finish_reason: str
    input_tokens: int
    output_tokens: int
    latency_s: float
    attempts: int


@dataclass(frozen=True)
class ExtractionResult:
    status: Literal["ok", "needs_review"]
    order: OrderRequest | None
    reason: str | None          # why it needs review (None when ok)
    repairs: int                # repair rounds used, 0..MAX_REPAIRS
    input_tokens: int           # summed over every call for this email
    output_tokens: int
    latency_s: float
    last_raw: str | None        # last model output, for the human reviewer


def _stderr(msg: str) -> None:
    print(msg, file=sys.stderr)


def build_messages(email_text: str) -> list[dict]:
    return [{"role": "system", "content": EXTRACT_PROMPT},
            {"role": "user", "content": email_text}]


def request_extraction(client, model: str, messages: list[dict], *,
                       sleep: Callable[[float], None] = time.sleep,
                       log: Callable[[str], None] = _stderr) -> RawExtraction:
    """One API call (with transient-error retries). Validation happens separately."""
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
        errors = [f"{'.'.join(str(p) for p in e['loc']) or '(root)'}: {e['msg']}"
                  for e in exc.errors()]
        raise ExtractionError(f"validation failed ({len(errors)} errors)", raw.content,
                              errors=errors, repairable=True) from exc


def extract_with_repair(client, model: str, email_text: str, *,
                        max_repairs: int = MAX_REPAIRS,
                        sleep: Callable[[float], None] = time.sleep,
                        log: Callable[[str], None] = _stderr) -> ExtractionResult:
    """Extract; on a validation error, show the model its errors and retry (max_repairs).

    Never raises for bad *content*: the email lands in needs_review instead.
    LLMCallFailed (the API itself is down) still propagates: that's not the email's fault.
    """
    messages = build_messages(email_text)
    tokens_in = tokens_out = 0
    latency = 0.0

    for repair in range(max_repairs + 1):
        raw = request_extraction(client, model, messages, sleep=sleep, log=log)
        tokens_in += raw.input_tokens
        tokens_out += raw.output_tokens
        latency += raw.latency_s
        try:
            order = parse_extraction(raw)
            return ExtractionResult("ok", order, None, repair, tokens_in, tokens_out,
                                    latency, raw.content)
        except ExtractionError as exc:
            if not exc.repairable or repair == max_repairs:
                return ExtractionResult("needs_review", None, exc.reason, repair,
                                        tokens_in, tokens_out, latency, exc.raw)
            log(f"repair {repair + 1}/{max_repairs}: {exc.reason}")
            messages = messages + [
                {"role": "assistant", "content": raw.content},
                {"role": "user", "content": REPAIR_PROMPT.format(
                    errors="\n".join(f"- {e}" for e in exc.errors))},
            ]
    raise AssertionError("unreachable")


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
        result = extract_with_repair(make_client(settings), settings.model, email_text)
    except LLMCallFailed as exc:
        print(f"LLM call failed: {exc}", file=sys.stderr)
        return 3

    footer = (f"[{result.status} repairs={result.repairs} in={result.input_tokens} "
              f"out={result.output_tokens} {result.latency_s:.2f}s]")
    if result.status == "needs_review":
        print(f"needs_review: {result.reason}", file=sys.stderr)
        print(footer, file=sys.stderr)
        return 5
    print(result.order.model_dump_json(indent=2))
    print(footer, file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
