
"""Challenge 5: rewrite conversational questions for retrieval."""

from dataclasses import dataclass

from desk.llm import complete


REWRITE_SYSTEM_PROMPT = """\
You rewrite customer questions into standalone search queries.

Use the conversation history to resolve references and missing context.
Preserve the user's original intent and important details such as product names,
SKUs, dates, and policy terms.

Return only the rewritten search query.
Do not answer the question.
Do not add information that is not supported by the conversation.
"""


@dataclass(frozen=True)
class QueryRewriteResult:
    query: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0


def rewrite_query(
    client,
    model: str,
    question: str,
    history: list[dict[str, str]] | None = None,
) -> QueryRewriteResult:
    """Rewrite a follow-up question into a standalone retrieval query."""

    if not question.strip():
        raise ValueError("question cannot be empty")

    history = history or []

    # No history means there is nothing to rewrite.
    if not history:
        return QueryRewriteResult(query=question.strip())

    messages = [
        {"role": "system", "content": REWRITE_SYSTEM_PROMPT},
        *history,
        {"role": "user", "content": question},
    ]

    response = complete(client, model, messages, temperature=0)

    rewritten = response.text.strip() or question.strip()

    return QueryRewriteResult(
        query=rewritten,
        input_tokens=response.input_tokens,
        output_tokens=response.output_tokens,
        latency_s=response.latency_s,
    )
