"""Command-line entry point: `desk ask "question"`."""
import openai                                     
from .retry import LLMCallFailed, describe
import argparse
import sys
from .config import ConfigError, load_settings
from .usage import estimate_cost_usd, format_footer 
from .llm import SYSTEM_PROMPT, ask, complete, make_client, stream_complete
from .conversation import Conversation
from .sessions import SessionError, load_session, save_session

# Order matters: APITimeoutError is a SUBCLASS of APIConnectionError,
# so it must be checked first or timeouts would get the connection hint.

HELP = 'commands: /reset  /save <name>  /load <name>  /quit  |  """ starts/ends a multi-line message'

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

def run_chat(settings, model: str, *, pin_first: bool = False) -> int:
    client = make_client(settings)
    convo = Conversation(system_prompt=SYSTEM_PROMPT)
    print(f"Desk chat. {HELP}\n")
    total_in = total_out = turns_done = 0
    total_cost = 0.0
    while True:
        try:
            text = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0

        if not text:
            continue

        if text == '"""':                          # multi-line block until the next """
            lines = []
            while True:
                try:
                    line = input()
                except EOFError:
                    break
                if line.strip() == '"""':
                    break
                lines.append(line)
            text = "\n".join(lines).strip()
            if not text:
                continue

        if text.startswith("/"):
            cmd, _, arg = text.partition(" ")
            arg = arg.strip()

            if cmd == "/quit":
                return 0

            try:
                if cmd == "/reset":
                    convo.reset()
                    print("(history cleared)\n")

                elif cmd == "/save" and arg:
                    path = save_session(convo, arg, model=model)
                    print(f"(saved {len(convo.turns) // 2} exchanges to {path})\n")

                elif cmd == "/load" and arg:
                    convo = load_session(arg, system_prompt=SYSTEM_PROMPT)
                    print(f"(loaded {len(convo.turns) // 2} exchanges from '{arg}')\n")

                else:
                    print(HELP + "\n")

            except SessionError as exc:
                print(f"error: {exc}\n", file=sys.stderr)

            continue

        convo.add_user(text)
        started = False

        def show(piece: str) -> None:
            nonlocal started            
            if not started:
                print("desk> ", end="")
                started = True
            print(piece, end="", flush=True)

        try:
            to_send, dropped, est = convo.windowed_messages(settings.context_token_limit, pin_first=pin_first)
            reply = stream_complete(client, model, to_send, on_text=show)
        except LLMCallFailed as exc:
            if started:
                print()
            convo.discard_last_user()
            print(f"error: {exc}. Hint: {failure_hint(exc.last_error)}.", file=sys.stderr)
            continue
        except openai.APIError as exc:
            if started:
                print()
            convo.discard_last_user()
            print(f"error: request rejected: {describe(exc)}", file=sys.stderr)
            continue

        convo.add_assistant(reply.text)
        cost = estimate_cost_usd(reply.input_tokens, reply.output_tokens,
                                 settings.price_in_per_1m, settings.price_out_per_1m)
        turns_done += 1
        total_in += reply.input_tokens
        total_out += reply.output_tokens
        total_cost += cost or 0.0
        window = f" | dropped {dropped} old exchange(s)" if dropped else ""
        print(f"\n{format_footer(reply, cost)}")
        print(f"[context: ~{est} est. tokens{window} | session: {turns_done} turns, "
              f"in={total_in} out={total_out}, ${total_cost:.6f}]\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="desk", description="Meridian Supply Co. assistant")
    sub = parser.add_subparsers(dest="command", required=True)
    p_ask = sub.add_parser("ask", help="Ask Desk a question (answers from the policy documents)")
    p_ask.add_argument("question")
    p_ask.add_argument("--model", help="override DESK_MODEL for this call")
    p_ask.add_argument("--temperature", type=temperature_arg,
                       help="0 = most predictable, up to 2 = most random (only with --no-docs)")
    p_ask.add_argument("--no-docs", action="store_true",
                       help="skip retrieval: plain model answer (Challenge 1 behaviour)")
    p_ask.add_argument("--debug", action="store_true", help="print retrieved chunks and scores")
    p_ask.add_argument(
        "--retriever",
        choices=["dense", "hybrid"],
        default="dense",
        help="Retrieval strategy (default: dense)",
    )
    p_ask.add_argument(
    "--rerank",
    action="store_true",
    help="Rerank hybrid retrieval candidates using a cross-encoder.",
    )

    sub.add_parser("ingest", help="Index data/policies into the local vector store")

    p_chat = sub.add_parser("chat", help="Interactive conversation (type /quit to exit)")
    p_chat.add_argument("--model", help="override DESK_MODEL for this session")
    p_chat.add_argument(
        "--pin-first",
        action="store_true",
        help="never drop the first exchange when the window slides",
    )
    args = parser.parse_args(argv)

    if args.command == "ingest":          # needs no API key
        from desk.ingest import main as ingest_main
        return ingest_main([])

    try:
        settings = load_settings()
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2

    if args.command == "ask":
        try:
            if not args.no_docs:
                from desk.rag import run_rag      # lazy: keeps `chat` and --no-docs startup fast
                if args.rerank and args.retriever != "hybrid":
                    print("--rerank requires --retriever hybrid", file=sys.stderr)
                    return 2
                return run_rag(
                    settings,
                    args.model or settings.model,
                    args.question,
                    debug=args.debug,
                    retrieval_method=args.retriever,
                    rerank=args.rerank,
           )
            reply = ask(make_client(settings), args.model or settings.model, args.question,
                        temperature=args.temperature)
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
    if args.command == "chat":
        return run_chat(settings, args.model or settings.model, pin_first=args.pin_first)

    return 1


if __name__ == "__main__":
    sys.exit(main())
