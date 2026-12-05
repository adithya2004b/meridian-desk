"""Command-line entry point: `desk ask "question"`."""
import openai
import logging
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

TOOL_SYSTEM_PROMPT = """\
You are Desk, Meridian Supply Co.'s customer-operations assistant.
You can use tools to search customer orders, look up specific orders, access the product catalog,
stock levels, perform calculations, search company policies, and save local email drafts.

Rules:
- Use search_orders when the user identifies a customer by name.
- For delay-related customer searches, pass min_delay_days to filter orders in the database.
  For example, min_delay_days=5 returns orders delayed by more than 5 days.
- Inspect the returned orders and line items. Do not call get_order for an order when search_orders
  already provides the information needed for the task.
- Use get_order when the user provides a specific order ID or when additional order details are required.
- Use search_catalog to find or compare products.
- Use check_stock for current stock availability. Check each unique SKU needed for the task;
  reuse its result for other orders containing that SKU.
- For delivered orders, use delay_days as the actual delay. For undelivered orders,
  delay_days is projected from ETA, not a confirmed delivery delay.
- For multi-order tasks, identify all qualifying orders before drafting.
  Retrieve the relevant policy clauses and verify stock before drafting one separate email per qualifying order.
- Reuse previously retrieved order, stock, and policy results. Do not repeat tool calls
  when the existing results already provide the required information.
- Batch independent tool calls together when possible.
- Use calculate for arithmetic, prices, totals, and discounts.
- Use search_policies for company policy questions. Reuse retrieved policy clauses
  unless additional policy information is genuinely needed.
- Use read_customer_memory with a focused query when customer preferences or history matter.
- Save durable facts only; never store secrets, credentials, payment details, or sensitive personal data.
- Never invent information that should come from a tool.
- If a tool returns an error, explain the problem honestly.
- If an order is not found, tell the user gracefully.
- Base policy answers on the retrieved policy text.
- Decide when policy retrieval is needed; search again with a focused query if needed.
- Use draft_email only when explicitly asked to draft an email.
- draft_email saves a local draft and never sends it.
- Never claim an email was sent.
"""


class DensePolicyRetriever:
    """Dense retrieval with Challenge 5 policy-scope filtering."""

    def __init__(self, store, embedder):
        self.store = store
        self.embedder = embedder

    def retrieve(self, question: str, k: int = 5):
        from desk.retrieve import retrieve
        from desk.policy_filter import filter_policy_hits, is_policy_scoped_query

        candidate_k = (
            self.store.count()
            if is_policy_scoped_query(question)
            else k
        )
        candidates = retrieve(
            self.store,
            self.embedder,
            question,
            candidate_k,
        )
        return filter_policy_hits(question, candidates)[:k]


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


def run_chat(
    settings,
    model: str,
    *,
    customer_id: str = "default",
    pin_first: bool = False,
    rag: bool = False,
    tools: bool = False,
    retrieval_method: str = "dense",
    rerank: bool = False,
    debug: bool = False,
) -> int:
    from desk.llm import make_client

    client = make_client(settings)

    if rag:
        from desk.rag import SYSTEM_PROMPT as RAG_SYSTEM_PROMPT
        from desk.vectorstore import ChromaStore, FastEmbedder
        from desk.query_rewrite import rewrite_query
        from desk.rag import answer as rag_answer

        if rerank and retrieval_method != "hybrid":
            print("--rerank requires --retriever hybrid", file=sys.stderr)
            return 2

        store = ChromaStore()

        if store.count() == 0:
            print("vector store is empty. Run: desk ingest", file=sys.stderr)
            return 2

        embedder = FastEmbedder()
        retriever = None

        if retrieval_method == "hybrid":
            from desk.hybrid import HybridRetriever

            retriever = HybridRetriever(store, embedder, candidate_k=20)

            if rerank:
                from fastembed.rerank.cross_encoder import TextCrossEncoder
                from desk.rerank import RerankingRetriever

                cross_encoder = TextCrossEncoder(
                    model_name="Xenova/ms-marco-MiniLM-L-6-v2"
                )

                retriever = RerankingRetriever(
                    retriever,
                    cross_encoder,
                    candidate_k=20,
                )

        elif retrieval_method != "dense":
            raise ValueError(f"Unknown retrieval method: {retrieval_method}")

        chat_system_prompt = RAG_SYSTEM_PROMPT

    elif tools:
        chat_system_prompt = TOOL_SYSTEM_PROMPT

    else:
        chat_system_prompt = SYSTEM_PROMPT

    convo = Conversation(system_prompt=chat_system_prompt)

    mode = "tool-calling chat" if tools else ("RAG chat" if rag else "chat")
    print(f"Desk {mode}. {HELP}\n")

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

        if text == '"""':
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
                    convo = load_session(arg, system_prompt=chat_system_prompt)
                    print(f"(loaded {len(convo.turns) // 2} exchanges from '{arg}')\n")

                else:
                    print(HELP + "\n")

            except SessionError as exc:
                print(f"error: {exc}\n", file=sys.stderr)

            continue

        convo.add_user(text)

        try:
            to_send, dropped, est = convo.windowed_messages(
                settings.context_token_limit,
                pin_first=pin_first,
            )

            if rag:
                # Exclude the system prompt and the latest pending user question.
                history = to_send[1:-1]

                rewrite_input_tokens = 0
                rewrite_output_tokens = 0
                rewrite_latency = 0.0

                try:
                    rewrite = rewrite_query(
                        client,
                        model,
                        text,
                        history=history,
                    )

                    retrieval_query = rewrite.query
                    rewrite_input_tokens = rewrite.input_tokens
                    rewrite_output_tokens = rewrite.output_tokens
                    rewrite_latency = rewrite.latency_s

                except LLMCallFailed as exc:
                    retrieval_query = text
                    print(
                        f"WARNING: query rewriting failed after {exc.attempts} attempts. "
                        "Using the original question for retrieval.",
                        file=sys.stderr,
                    )
                result = rag_answer(
                    client,
                    model,
                    store,
                    embedder,
                    text,
                    retriever=retriever,
                    retrieval_query=retrieval_query,
                )
                reply_text = result.text
                input_tokens = rewrite_input_tokens + result.input_tokens
                output_tokens = rewrite_output_tokens + result.output_tokens
                latency = rewrite_latency + result.latency_s

                if debug:
                    from desk.rag import format_debug

                    print(format_debug(result.hits), file=sys.stderr)

                if result.bad_citations:
                    print(
                        f"WARNING: cited ids that were not retrieved: "
                        f"{result.bad_citations}",
                        file=sys.stderr,
                    )

                print(f"desk> {reply_text}")

            elif tools:
                from desk.tool_calling import run_tool_calling

                result = run_tool_calling(
                    client,
                    model,
                    to_send,
                    customer_id=customer_id,
                )

                reply_text = result.text
                input_tokens = result.input_tokens
                output_tokens = result.output_tokens
                latency = result.latency_s

                if result.trace:
                    print("Agent trace:", file=sys.stderr)

                    for step in result.trace:
                        arguments = str(step["arguments"]).replace("\\n", " ")
                        if len(arguments) > 100:
                            arguments = arguments[:97] + "..."

                        print(
                            f"  [{step['round']}] {step['tool']} "
                            f"({arguments}) -> {step['result_chars']} chars "
                            f"| tokens: {step['input_tokens']} in/"
                            f"{step['output_tokens']} out",
                            file=sys.stderr,
                        )

                if getattr(result, "budget_trace", ()):
                    print("Context budget:", file=sys.stderr)

                    for step in result.budget_trace:
                        print(
                            f"  [step {step['step']}] "
                            f"system={step['system_prompt']} | "
                            f"tools={step['tool_definitions']} | "
                            f"history={step['conversation_history']} | "
                            f"results={step['tool_results']} | "
                            f"estimated={step['estimated_total']} | "
                            f"provider input={step['provider_input_tokens']} | "
                            f"cached input={step['cached_input_tokens']} | "
                            f"cache write={step['cache_write_tokens']}",
                            file=sys.stderr,
                        )

                if result.stop_reason:
                    print(
                        f"Agent stopped: {result.stop_reason}",
                        file=sys.stderr,
                    )

                print(f"desk> {reply_text}")

            else:
                started = False

                def show(piece: str) -> None:
                    nonlocal started

                    if not started:
                        print("desk> ", end="")
                        started = True

                    print(piece, end="", flush=True)

                reply = stream_complete(
                    client,
                    model,
                    to_send,
                    on_text=show,
                )

                if started:
                    print()

                reply_text = reply.text
                input_tokens = reply.input_tokens
                output_tokens = reply.output_tokens
                latency = reply.latency_s

        except LLMCallFailed as exc:
            convo.discard_last_user()
            print(
                f"error: {exc}. Hint: {failure_hint(exc.last_error)}.",
                file=sys.stderr,
            )
            continue

        except openai.APIError as exc:
            convo.discard_last_user()
            print(
                f"error: request rejected: {describe(exc)} ({exc})",
                file=sys.stderr,
            )
            continue

        convo.add_assistant(reply_text)

        cost = estimate_cost_usd(
            input_tokens,
            output_tokens,
            settings.price_in_per_1m,
            settings.price_out_per_1m,
        )

        turns_done += 1
        total_in += input_tokens
        total_out += output_tokens
        total_cost += cost or 0.0

        window = f" | dropped {dropped} old exchange(s)" if dropped else ""

        if rag or tools:
            footer = (
                f"[in={input_tokens} out={output_tokens} "
                f"{latency:.2f}s"
                + (f" ${cost:.5f}" if cost is not None else "")
                + "]"
            )
        else:
            footer = format_footer(reply, cost)

        print(f"\n{footer}")
        print(
            f"[context: ~{est} est. tokens{window} | session: "
            f"{turns_done} turns, in={total_in} out={total_out}, "
            f"${total_cost:.6f}]\n"
        )



def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.WARNING,
        format="%(levelname)s: %(message)s",
    )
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
    p_chat.add_argument("--customer-id", default="default", help="Customer memory namespace for tool chat.")
    chat_mode = p_chat.add_mutually_exclusive_group()

    chat_mode.add_argument(
        "--rag",
        action="store_true",
        help="Enable conversational RAG using policy documents.",
    )

    chat_mode.add_argument(
        "--tools",
        action="store_true",
        help="Enable tool calling for orders, catalog, stock, calculations, and policies.",
    )

    p_chat.add_argument(
        "--retriever",
        choices=["dense", "hybrid"],
        default="dense",
        help="Retrieval strategy for RAG chat.",
    )

    p_chat.add_argument(
        "--rerank",
        action="store_true",
        help="Rerank hybrid retrieval candidates using a cross-encoder.",
    )

    p_chat.add_argument(
        "--debug",
        action="store_true",
        help="Print retrieved chunks and scores in RAG chat.",
    )
    p_chat.add_argument(
        "--pin-first",
        action="store_true",
        help="never drop the first exchange when the window slides",
    )
    args = parser.parse_args(argv)
    if args.command == "chat":
        retrieval_options_used = (
            args.rerank or args.retriever != "dense" or args.debug
        )

        if retrieval_options_used and not args.rag:
            print(
                "--retriever, --rerank, and --debug require --rag",
                file=sys.stderr,
            )
            return 2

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
        return run_chat(
        settings,
        args.model or settings.model,
        pin_first=args.pin_first,
        rag=args.rag,
        tools=args.tools,
        retrieval_method=args.retriever,
        rerank=args.rerank,
        debug=args.debug,
        customer_id=args.customer_id,
    )

    return 1


if __name__ == "__main__":
    sys.exit(main())
