# Desk — Meridian Supply Co. customer-ops assistant

Learning project: *Agentic AI Engineering — 15 Progressive Coding Challenges*.
Desk grows from a single LLM call (Ch01) to a production agent service (Ch15).

**Ch02: conversation.** Multi-turn chat with streaming, saved sessions and a sliding window.

## Setup
```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env        # then fill in your values
```

## Configuration (`.env`)
| Variable | Required | Meaning |
|---|---|---|
| `OPENAI_API_KEY` | yes | API key |
| `DESK_MODEL` | yes | Model / Azure deployment name |
| `OPENAI_BASE_URL` | no | API root, e.g. `https://<resource>.services.ai.azure.com/openai/v1/` (no `/responses`) |
| `DESK_TIMEOUT_S` | no | Per-request timeout, default 30 |
| `DESK_PRICE_IN_PER_1M` / `DESK_PRICE_OUT_PER_1M` | no | USD per 1M tokens; cost shows `n/a` if unset |
| `DESK_SIMULATE_FAILURE` | no | **Test only**: `429`, `500`, `timeout`, or `kind:N` |
| `DESK_CONTEXT_TOKEN_LIMIT` | no | Max estimated tokens per chat request, default 2000 |

Shell variables override `.env`.

## Seed data

Synthetic data for Meridian Supply Co., used by every challenge from Ch02 onward.

| Path | What | In git? |
|---|---|---|
| `data/catalog.csv` | 200 products (SKU, name, category, price ₹, stock, hazardous, specs JSON) | yes |
| `data/orders.db` | SQLite: 500 orders, line items, customers, planted pricing mismatches | **no**, regenerate |
| `data/policies/` | 12 policy documents (tables, effective dates, one planted contradiction) | yes |
| `data/emails/` | 30 customer emails (some messy / multi-intent) | yes |
| `seed/answer_key.json` | where the 10 pricing mismatches are (for Ch12) | **no**, regenerate |

After a fresh clone, rebuild and verify:

```bash
python seed/build_catalog.py     # data/catalog.csv (deterministic, seed 42)
python seed/build_orders.py      # data/orders.db + seed/answer_key.json (seed 7)
python seed/validate_seed.py     # must print 26/26 checks passed
```

The answer key and `seed/*_TRAPS.md` live outside `data/` on purpose: Desk's tools
read `data/`, and must never see the answers they are evaluated against.

## Usage
```bash
desk ask "What does Meridian sell?"
desk ask --model <deployment> "..."
desk ask --temperature 1 "..."     # some models only accept 1
python -m desk.extract data/emails/email_06.txt   # one email -> validated JSON
python -m desk.batch                              # all emails -> out/results.jsonl
python -m evals.report                            # accuracy vs evals/labels
desk ingest                                # index data/policies into vectorstore/ (idempotent)
desk ask "return window for opened items?" # answer from the policies, with [doc#n] citations
desk ask "..." --debug                     # also print retrieved chunks and scores
desk ask "..." --no-docs                   # plain model answer, no retrieval (Ch1 behaviour)
desk ask "return window for opened items?" --retriever dense
desk ask "return window for opened items?" --retriever hybrid
desk ask "return window for opened items?" --retriever hybrid --rerank
```

## Chat (Ch02 + Ch05 + Ch06)
```bash
# General interactive chat (default)
desk chat

# General chat: preserve the first exchange
desk chat --pin-first

# Conversational RAG using policy documents
desk chat --rag

# Conversational RAG with hybrid retrieval
desk chat --rag --retriever hybrid

# Conversational RAG with hybrid retrieval and reranking
desk chat --rag --retriever hybrid --rerank

# RAG chat with retrieved chunks and scores
desk chat --rag --debug

# Scripted general chat
desk chat < script.txt

# Tool-calling chat: orders, catalog, stock, calculator and policies
desk chat --tools
```
When --rag is enabled, Desk uses conversation history to rewrite follow-up questions into standalone retrieval queries. It retrieves relevant policy chunks, generates an answer using the original question, and falls back to the original query if rewriting fails.

| Command | Effect |
|---|---|
| `/reset` | clear history (session cost totals are kept) |
| `/save <name>` | save to `sessions/<name>.json` (letters, digits, `-`, `_`) |
| `/load <name>` | load a saved session; the *current* system prompt is used |
| `"""` | start/end a multi-line message |
| `/quit` | exit (also Ctrl-D / Ctrl-C) |

Each reply shows tokens, latency, time to first token and cost, plus a context line:
estimated tokens sent, exchanges dropped by the sliding window, and session totals.

## Exit codes
| Code | Meaning |
|---|---|
| 0 | success |
| 2 | configuration error |
| 3 | transient failure persisted after 3 attempts |
| 4 | request rejected (400/401/404), not retried |

## Retrieval evaluation (Ch05)

Run the 40-question golden retrieval evaluation:

```bash
# Dense retrieval with policy filtering
python -m evals.retrieval --retriever dense \
    --output evals/results/policy_filtered_dense.json

# Hybrid retrieval with policy filtering
python -m evals.retrieval --retriever hybrid \
    --output evals/results/policy_filtered_hybrid.json

# Hybrid retrieval with cross-encoder reranking
python -m evals.retrieval --retriever hybrid --rerank \
    --output evals/results/policy_filtered_hybrid_reranked.json
```

Hybrid retrieval combines BM25 keyword search and dense vector search
using Reciprocal Rank Fusion (RRF). Cross-encoder reranking scores the
candidate question-chunk pairs and improves their final ordering.

Policy filtering applies the known opened-items policy precedence rules
before the final ranking. It preserves the older Returns Policy for
unopened items and other provisions outside the newer policy's scope.

### Latest policy-filtered results

| Configuration | Recall@5 | MRR |
|---|---:|---:|
| Dense | 0.925 | 0.833 |
| Hybrid | 0.925 | 0.848 |
| Hybrid + reranking | **1.000** | **0.958** |

The hybrid + reranking configuration retrieved a relevant chunk in the
top five for all 40 questions.

These are retrieval metrics, not answer-faithfulness scores. The separate
LLM-judged answer-faithfulness evaluation and retrieval ablation remain
to be completed.

Evaluation reports are saved in `evals/results/`.

## Challenge 5: Retrieval ablation

The following experiments use the same 40-question golden retrieval set.

| Configuration | Policy filter | Recall@5 | MRR |
|---|---|---:|---:|
| Dense | Off | 0.950 | 0.845 |
| Hybrid | Off | 0.975 | 0.885 |
| Hybrid + reranking | Off | 1.000 | 0.946 |
| Dense | On | 0.925 | 0.833 |
| Hybrid | On | 0.925 | 0.848 |
| Hybrid + reranking | On | 1.000 | 0.958 |

### Findings

- Hybrid retrieval improves over dense retrieval without policy filtering.
- Cross-encoder reranking gives the strongest retrieval improvement.
- Policy filtering reduces Recall@5 for dense and hybrid configurations.
- Hybrid + reranking retains 1.000 Recall@5 with policy filtering.
- The best configuration achieves MRR 0.958.

## Tool calling (Ch06)

Run an interactive chat with access to five deterministic tools:

```bash
desk chat --tools
```
Tool	Purpose
get_order	Look up an order and its customer, items and delivery details
search_catalog	Search products by SKU, name or category, with optional filters
check_stock	Check the current stock quantity for a SKU
calculate	Evaluate arithmetic expressions using a restricted AST evaluator
search_policies	Retrieve relevant policy chunks using the Ch05 retrieval pipeline

The model chooses when to call a tool. Desk validates the arguments,
executes the requested tool, returns its result to the model and continues
until the model produces a final answer.

Multiple tool calls can be executed in the same round. The tool-calling
loop has a maximum of 8 rounds to prevent unbounded execution.

--tools and --rag are mutually exclusive modes.

## Challenge 7: Agent loop

Run the bounded agent with access to customer orders, catalog, stock,
calculations, policies, and local email drafting:

```bash
desk chat --tools
```
- A multi-round agent loop that executes tool calls and returns results
  to the model until it produces a final answer.
- Execution safeguards for maximum tool rounds, token usage,
  elapsed time, and repeated identical tool calls.
- search_orders, which searches customer orders by name and optionally
  filters orders by minimum delay days in SQLite.
- draft_email, which saves an .eml draft under outbox/ and never sends it.
- Agentic RAG through search_policies, allowing the agent to decide
  when policy retrieval is needed.
- A per-tool execution trace showing arguments, result size, and token usage.
The order-search delay filter is exclusive: min_delay_days=5 returns
orders delayed by more than five days.

Email drafts are local files. The agent does not send emails.


## Challenge 9: Context engineering and memory

Run the agent with context-management and memory capabilities:

```bash
desk chat --tools
```

Challenge 9 adds:
- A token budget breakdown for the system prompt, tool definitions,
  conversation history and tool results.
- Tool-result hygiene: truncate or paginate large results, and retain
  full results outside the model context with a summary and handle.
- Conversation compaction that preserves the goal, decisions, open items
  and important identifiers.
- On-demand tool discovery and loading instead of sending every tool
  definition on every request.
- A scratchpad for working notes that must survive compaction.
- Per-customer long-term memory, with read, write and update operations.
- Provider prompt-cache usage tracking, including cached input and
  cache-write token counts.
Customer memory is stored separately under out/customer_memory/.
The optional --customer-id argument selects the customer context.
Do not store secrets, credentials or sensitive personal information.

Prompt caching is managed by the model provider. Desk records the
provider-reported usage; it does not implement its own prompt cache.

## Tests
```bash
pytest -q        # no network, no API cost
```

## Project docs
`ARCHITECTURE.md` · `DECISIONS.md` · `NOTES.md` (experiments and Break It) · `ACTIVITY_LOG.md`
