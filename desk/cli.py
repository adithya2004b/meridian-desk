"""Command-line entry point: `desk ask "question"`."""
import openai                                     
from .retry import LLMCallFailed, describe
import argparse
import sys
from .config import ConfigError, load_settings
from .usage import estimate_cost_usd, format_footer 
from .llm import ask, make_client
# Order matters: APITimeoutError is a SUBCLASS of APIConnectionError,
# so it must be checked first or timeouts would get the connection hint.
FAILURE_HINTS: list[tuple[type[Exception], str]] = [
    (openai.APITimeoutError, "the request timed out; try again or raise DESK_TIMEOUT_S"),
    (openai.APIConnectionError, "could not reach the server; check your network and OPENAI_BASE_URL"),
    (openai.RateLimitError, "rate-limited; wait a minute and try again"),
    (openai.InternalServerError, "the provider had a server error; try again later"),
]


def failure_hint(err: Exception) -> str:
    for exc_type, hint in FAILURE_HINTS:
        if isinstance(err, exc_type):
            return hint
    return "try again later"

def temperature_arg(value: str) -> float:
    t = float(value)          # non-numbers → argparse prints a clean error
    if not 0.0 <= t <= 2.0:
        raise argparse.ArgumentTypeError("temperature must be between 0 and 2")
    return t


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="desk", description="Meridian Supply Co. assistant")
    sub = parser.add_subparsers(dest="command", required=True)
    p_ask = sub.add_parser("ask", help="Ask Desk a single question")
    p_ask.add_argument("question")
    p_ask.add_argument("--model", help="override DESK_MODEL for this call")
    p_ask.add_argument("--temperature", type=temperature_arg, help="0 = most predictable, up to 2 = most random")
    args = parser.parse_args(argv)

    try:
        settings = load_settings()
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2

    if args.command == "ask":
        try:
            reply = ask(make_client(settings), args.model or settings.model, args.question, temperature=args.temperature)
        except LLMCallFailed as exc:
            print(f"error: {exc}. Hint: {failure_hint(exc.last_error)}.", file=sys.stderr)
            return 3
        except openai.APIError as exc:   # permanent errors: 400/401/404...
            print(f"error: request rejected: {describe(exc)} (not retried). {exc}",
                  file=sys.stderr)
            return 4
        cost = estimate_cost_usd(
            reply.input_tokens, reply.output_tokens,
            settings.price_in_per_1m, settings.price_out_per_1m,
        )
        print(reply.text)
        print(format_footer(reply, cost))
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())