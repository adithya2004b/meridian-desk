"""Command-line entry point: `desk ask "question"`."""
import argparse
import sys

from .config import ConfigError, load_settings
from .usage import estimate_cost_usd, format_footer 
from .llm import ask, make_client


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="desk", description="Meridian Supply Co. assistant")
    sub = parser.add_subparsers(dest="command", required=True)
    p_ask = sub.add_parser("ask", help="Ask Desk a single question")
    p_ask.add_argument("question")
    args = parser.parse_args(argv)

    try:
        settings = load_settings()
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2

    if args.command == "ask":
        reply = ask(make_client(settings), settings.model, args.question)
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