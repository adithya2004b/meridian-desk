# Decisions

## D1 — Provider: OpenAI (Ch1)
Already have a key. Model name comes from env (DESK_MODEL), never hard-coded.

## D2 — Chat Completions API, not Responses API (Ch1–7)
Responses API can store conversation state server-side, which would hide history management (the point of Ch2). Chat Completions format is also supported by many other providers → portable.

## D3 — SDK retries disabled (max_retries=0) (Ch1)
We implement our own retry/backoff. Leaving the SDK's on would multiply attempts and make our logs inaccurate.

## D4 — Cost estimate prices (Ch1)
GPT-6.2 Sol, Azure APAC Data Zone: $2.40 / 1M input, $12.00 / 1M output,
$0.12 / 1M cached input (as of 2026-11-28, from team).
Estimate ignores caching → it is an upper bound. Caching handled in Ch9.

## D5 — Sessions store turns only (Ch02)
Saved sessions contain user/assistant turns + metadata, not the system prompt.
On load, the current SYSTEM_PROMPT is used so old sessions follow today's rules.
Trade-off: a session saved under an old prompt may behave differently when resumed.

## D6 — Sliding window by estimated tokens (Ch02)
Estimate = len(text)//4 + 4 per message, checked against reported usage.
tiktoken considered: exact for known OpenAI models, but adds a dependency and the
gateway model's tokenizer isn't published. Window trims the request only;
full history is kept for /save and future summarisation (Ch09).

## D7 — Multi-intent = list of requests (Ch03)
One email → OrderRequest → requests[], each with exactly one intent, its own order_id,
line items, date and confidence. Lets each request route to its own handler (Ch11).
Scoring: per-email multiset of intents → precision/recall (no positional matching).

## D8 — Repair only validation errors; outages are not needs_review
**Decision:** A validation error gets up to 2 repair rounds (bad output + compact error list fed back).
A refusal or truncation goes straight to needs_review. `LLMCallFailed` propagates and is not needs_review.
**Why:** Repair helps only when the model can act on specific feedback. Re-asking a refusal or a
too-long answer usually repeats it. An API outage isn't a property of the email, and a human reviewer can't fix it; it needs a re-run.
**Trade-off:** A refusal caused by a one-off fluke gets no second chance. Accepted, because it's rare and visible in the pile.

## D9 — Urgency and request-granularity rules; gold labels are reviewed
**Decision:** urgency=high means explicit urgency words, a deadline within ~3 days, or stated
operational impact. One request = one intent about one order/product set; several questions
with the same intent and subject stay one request. Rules live in the schema description,
the prompt and the labelling guide, kept identical.
**Why:** The first eval showed the guide, schema and prompt disagreeing. Spec drift between the three is a bug.
**Trade-off:** Tuned after seeing the gold results, so the 15-email score is partly optimistic. Open item: emails 02 and 07 regressed unexplained.

## D10: Chunk size 800 chars (~200 tokens), overlap 80, not the PDF's ~500/50
**Why:** Every policy is under 2000 chars, so ~500-token chunks make each document one chunk, which makes "chunking" a no-op, makes top-4 cover a third of the corpus, and hides table-splitting.
**Trade-off:** Smaller chunks carry less context each and may split tables. That's the point of Ch4's Break It and of Ch5's fix.

## D11: Local embeddings (fastembed bge-small) + Chroma; citation ids are doc#n
**Decision:** Embed locally (free, no gateway embeddings). Vectors are normalised so Chroma's default distance gives cosine = 1 - d/2. Chunk id = "file.md#n" (1-based), which is also the citation label. Ingest hashes chunk text, so re-runs skip unchanged chunks and delete stale ones.
**Trade-off:** Changing the embedding model requires deleting vectorstore/ (hashes cover text, not model). Scores are only meaningful as ranks, not as absolute relevance.

## D12 — Structure-aware policy chunking (Ch05)

**Decision:** Split policy documents around their heading and block
structure, preserve tables, and prepend document title, section and
effective date as context. Store policy ID and effective date separately
as chunk metadata.

**Why:** Fixed character splitting can separate policy rules from their
headings or break tables. Context headers make individual chunks easier
to interpret after retrieval.

**Trade-off:** Chunk boundaries depend on document structure, and very
large sections still need safe block-level splitting.

## D13 — Hybrid retrieval with RRF and optional cross-encoder reranking

**Decision:** Keep dense retrieval as a baseline. Combine dense and BM25
rankings with Reciprocal Rank Fusion. Optionally rerank hybrid candidates
with a cross-encoder.

**Why:** Dense retrieval captures semantic similarity; BM25 helps with
exact terms and identifiers. RRF combines rankings without requiring
their scores to share a scale. The cross-encoder provides a more direct
question-chunk relevance score.

**Trade-off:** Hybrid retrieval and reranking add computation and
dependencies. Reranking is optional so the simpler dense and hybrid
paths remain available.

## D14 — Rewrite follow-up queries, preserve the original question

**Decision:** Use conversation history to rewrite follow-up questions
for retrieval. Use the original user question for answer generation.
When there is no history, or rewriting fails, use the original query.

**Why:** Retrieval needs a standalone question, but the answer should
still respond to what the user actually asked.

**Trade-off:** Rewriting adds an LLM call when history is present and
can fail independently of answer generation.

## D15 — Policy precedence is scope-specific, not globally date-based

**Decision:** The newer `POL-RET-02` opened-items policy supersedes the
opened-item provisions in `POL-RET-01`. The older policy remains relevant
for unopened items and other provisions outside the newer policy's scope.

**Why:** A later effective date alone does not mean an entire policy
document is replaced. Supersession must be interpreted within the
stated subject scope.

**Trade-off:** The current implementation encodes this known policy
relationship and uses query-scope rules. It is not a generic policy
precedence engine for arbitrary future policy versions.

## D16 — Update changed metadata without re-embedding unchanged text

**Decision:** Compare chunk metadata separately from the chunk text hash.
When only metadata changes, update Chroma metadata without recomputing
the embedding.

**Why:** Policy IDs and effective dates can change independently of
the actual chunk text. Re-embedding unchanged text would waste time.

**Trade-off:** The ingestion path must keep text changes and metadata
changes separate and test both cases.

## D17 — Use the Responses API for tool calling (Ch06)

**Decision:** Use `client.responses.create()` for the tool-calling
workflow. Keep conversation input under application control and return
tool results through `function_call_output` items. Convert the shared
function definitions to the flat schema expected by the Responses API.

**Why:** The configured Azure AI Foundry deployment rejected function
tools through the Chat Completions endpoint. A direct Responses API
request succeeded, and the tool-calling workflow worked through that
endpoint.

**Trade-off:** The project now uses Responses API for tool calling while
the existing non-tool chat and RAG paths retain their Chat Completions
implementation. Tool schema formats and request handling are API-specific.
Compatibility must be verified against the configured provider and model.

## D18 — Bound the agent loop at the application layer (Ch07)

**Decision:** Enforce maximum tool rounds, cumulative token usage,
elapsed time, and repeated identical tool-call detection in the
application-controlled agent loop.

**Why:** A model can repeatedly request tools or fail to make progress.
Application-level limits prevent unbounded execution and provide
explicit stop reasons.

**Trade-off:** A valid but complex task may stop before completion.
The stop reason and available progress should be reported honestly.

## D19 — Email drafting must not send email (Ch07)

**Decision:** `draft_email` writes a local `.eml` file under `outbox/`.
It does not send email.

**Why:** Draft creation is useful for testing agent workflows without
introducing external side effects or accidentally contacting customers.

**Trade-off:** Sending and delivery tracking are not part of this challenge.

## D20 — Filter customer orders in SQLite before returning them (Ch07)

**Decision:** Add optional `min_delay_days` filtering to `search_orders`.
Calculate actual or projected delay in SQL and filter matching orders
before retrieving their line items.

**Why:** Returning every customer order creates unnecessarily large
tool results and consumes the agent's token budget. Database-side
filtering reduces the data passed to the model.

**Trade-off:** The tool's delay calculation and threshold semantics
must remain consistent with the policy's calendar-day definition.
The threshold is exclusive: a value of 5 returns delays greater than
5 days, not delays equal to 5 days.

## D21 — Use MCP as the business-tool integration boundary (Ch08)

**Decision:** Expose Meridian business capabilities through an MCP server. The agent loads server definitions from configuration, discovers tool schemas at runtime, and dispatches calls to the server that owns each tool.

**Why:** Business capabilities should not be duplicated as hard-coded tool definitions in each client. The same server can be reused by the custom agent, MCP Inspector and IDE clients.

**Transport:** Use stdio for local process integrations and stateless Streamable HTTP for network clients.

**Authentication and authorization:** Require bearer-token authentication for HTTP. Enforce `desk:read` for read operations and `desk:write` for email-draft creation on the server.

**Trade-off:** Server configuration, credentials, process lifecycle and connection failures become operational responsibilities. Dynamic discovery also requires handling duplicate tool names and unavailable servers.

## D22 — Context budget measurement

**Decision:** Track estimated token usage separately for the system prompt, tool definitions, conversation history and tool results.

**Why:** A single total token count does not reveal which component consumes the context window.

**Trade-off:** Token estimates are useful for monitoring but may differ from provider-reported usage.

## D23 — Tool-result hygiene

**Decision:** Keep small tool results in conversation context and save oversized results to files, retaining a summary and result handle.

**Why:** Large tool outputs can consume the context window unnecessarily.

**Trade-off:** The agent must retrieve saved results when it needs the full content.

## D24 — Bounded conversation compaction

**Decision:** Compact older conversation history while preserving the task goal, important decisions, open items and identifiers.

**Why:** Long-running conversations need to stay within the available context budget.

**Trade-off:** Summaries may lose details, so important working information is preserved separately.

## D25 — On-demand tool loading

**Decision:** Discover available tools and load relevant tool definitions only when required.

**Why:** Loading every tool definition into every request wastes context.

**Trade-off:** Tool discovery adds an additional step before an unloaded tool can be used.

## D26 — Persistent scratchpad

**Decision:** Maintain working notes in notes.md and re-read them after compaction.

**Why:** Important task state should survive conversation-history reduction.

**Trade-off:** The agent must keep the notes accurate and avoid duplicating stale information.

## D27 — Customer-specific long-term memory

**Decision:** Store customer memories separately in JSON files under out/customer_memory/.

**Why:** Relevant customer preferences should persist across separate runs without mixing information between customers.

**Trade-off:** File-based storage is simple for this challenge but is not a substitute for a production memory database.

## D28 — Provider-managed prompt caching

**Decision:** Use provider-managed prompt caching and record cached input tokens and cache-write tokens from usage metadata.

**Why:** Repeated stable prompt prefixes can reduce input-processing costs.

**Trade-off:** Cache availability, eligibility and pricing depend on the provider and its caching rules.
