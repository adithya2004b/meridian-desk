# Activity log

## 2026-11-27
- Started the challenge. Repo, venv, .gitignore. Chose OpenAI SDK via company Azure gateway.

## 2026-11-28
- Ch01 M1–M7: desk ask, cost/latency footer, retries + fault injection, 42 tests,
  stretch, Break It.
- Stuck on: shell vars overriding .env; httpx vs httpx2 crash.

## 2026-11-28 (evening)
- Tagged ch01. Moved repo from /mnt/c to ~/meridian-desk (startup was ~4.8s on the Windows drive).
- Set up GitHub repo (private), renamed master → main. Accidentally cleared main;
  restored it with git revert through PR #1. Learned a branch is just a label.
- Seed data: catalog generator (S1), orders.db generator with answer key (S2).
  Same sha256 as the reference on a different Python version, so it's reproducible.

## 2026-11-29
- Seed data: 12 policy docs (S3), 30 emails (S4), validate_seed.py with 26 checks (S5).
  Mutation test on the validator: exactly one check failed. PR #2 merged.
- Started Ch02 on branch ch02-conversation.
- M1 desk chat with history: follow-ups work, input tokens grow every turn.
- .env went missing again; recreated it.
- M2 streaming: first token ~2s instead of a ~19s blank screen. Total time unchanged.
- M3 system prompt: old prompt invented a "sales rep" and "ordering portal"; new one doesn't.

## 2026-11-30
- M4 /reset /save /load. First traversal test didn't reach the code (typed "you>" in front).
  Rerun blocked it. Saw a real APIConnectionError get retried.
- Fixed retry log printing on the same line as "desk>".
- M5 token totals + sliding window. Estimate runs 9–19% high.
  Found: dropping my message but keeping Desk's restatement made Desk call true facts
  "my mistake". Added a window note; the "never told me" denial stopped.
- M6 tests: 82 passing, no network.
- M7 Break It: JSON parsed 3/3 but keys and units drifted. 40-turn chat lost the
  turn-2 fact at turn 34.
- Stuck on: multi-line paste (input() reads one line), so I added """ blocks and stdin scripting.

## 2026-12-01: Challenge 3, structured outputs

- Labelled the 15 gold emails (drafted with AI help, then reviewed). Wrote LABELING_GUIDE.md with the edge-case rules: expected-arrival date is not a requested date, delay complaint = one request, units outside the list become null, billing dispute = complaint.
- Probed the gateway: strict `json_schema` mode works. Control run without the schema made the model invent its own shape (22 Pydantic errors), which proved the gateway enforces the shape rather than the model just behaving.
- Built `desk/extract.py`: one call, Pydantic validation, repair loop (max 2) and `needs_review`. Learned that repair is for validation errors only; refusals and truncation go to review, and API outages are not review items.
- Built `desk/batch.py`: all 30 emails to `out/results.jsonl`. Result: 30 ok, 0 repairs, 0 needs_review, $0.133, about 2.4s per email. My guess was 2 needs_review and 4 repairs, so I was too pessimistic.
- Built `evals/report.py` (field accuracy, intent precision/recall, line items, confidence calibration). First run found 3 disagreements and 2 of them were my label/spec mistakes, not the model's. Fixed the labels, added urgency and request-granularity rules.
- After the fixes email_02 and email_07 differ from gold. Haven't investigated: could be a prompt regression or just temperature-1 noise. Open item.
- Break It: unguarded SKU test gave "UNKNOWN" for all 14 word-described items, so no invented SKUs, but 25 of 29 items still have no SKU (needs Ch4+). Chat policy question: Desk refused to invent an answer and cited nothing, because of the Ch2 prompt.
- Learned: valid JSON is not correct data, the confidence field didn't separate right from wrong, and a 15-email gold set is too small to trust one run.
- Tests: 100 passing.
- Git: branch `ch03-structured-outputs`, PR to main, tag `ch03` (once merged).

## 2026-12-01: Challenge 4, naive RAG

- Picked a free local embedding model (fastembed bge-small) and Chroma. Found every policy is under 2000 chars, so the PDF's 500-token chunks would make each doc one chunk; used 800 chars / 80 overlap (26 chunks).
- Built chunker, idempotent ingest (hash-based, deletes stale chunks), retrieval with --debug, cited answers, and a deterministic check that cited ids were actually retrieved. Wired into `desk ingest` / `desk ask` (--no-docs keeps the old path).
- Fixed `desk chat` returning exit code 1 after /quit.
- Break It: exact SKU search misses (its own row ranked 6th of 200), absolute scores aren't thresholdable, vague/noisy top-4, citations prove retrieval not support, table question worked (whole table fit one chunk). Retrieval quality is unmeasured: doc-level hit@4 was 10/10 on easy questions, which is a ceiling, not a score.
- Tests: 119 passing.
- Git: branch ch04-naive-rag, PR to main, tag ch04 (once merged).

## 2026-12-02: Challenge 5, advanced RAG

- Added structure-aware chunking and policy metadata (policy ID and
  effective date). Ingestion now updates metadata without re-embedding
  unchanged chunk text.
- Added scope-aware precedence filtering for the newer opened-items
  policy while retaining the standard policy outside that scope.
- Completed hybrid retrieval, RRF, cross-encoder reranking and
  conversational query rewriting.
- Evaluated 40 golden questions: dense + policy filtering Recall@5
  0.925 / MRR 0.833; hybrid 0.925 / 0.848; hybrid + reranking
  1.000 / 0.958.
- Policy spot check returned the 14-day window and 20% restocking fee
  under the policy effective 2026-08-01.
- Test suite: 163 passing (latest reported run).
- Remaining: answer-faithfulness evaluation, retrieval ablation and
  broader validation of explicit policy supersession explanations.

## 2026-12-03: Challenge 6, tool calling

- Implemented five tools: order lookup, catalog search, stock lookup,
  safe arithmetic and policy search using the Ch05 retriever.
- Added Pydantic argument validation, structured errors, tool execution
  logging and a maximum of 8 tool-call rounds.
- Supported multiple tool calls in one model response.
- Migrated tool calling to the Responses API after the configured Azure
  deployment rejected function tools through the Chat Completions path.
- Tested order lookup, unknown orders, discount calculation, stock
  availability, policy retrieval and multiple tool calls.
- Fixed a catalog-filter bug: an empty category was incorrectly treated
  as an active filter. Added a regression test while preserving the
  explicit `hazardous=False` filter.
- Live catalog retest returned 20 ball bearings with one tool call in
  the first round.
- Tests: 194 passing.

## 2026-12-03: Challenge 7 — The agent loop

- Extended the tool-calling engine into a bounded multi-round agent loop.
- Added execution safeguards for tool rounds, token usage, elapsed time,
  and repeated identical tool calls.
- Added `draft_email`, which saves local `.eml` drafts and never sends them.
- Exposed policy retrieval as an agent tool using the Ch05 retriever.
- Added customer order search with actual/projected delay calculation
  and optional database-side `min_delay_days` filtering.
- Reduced the Apex filtered-search result from 45,781 to 3,155 characters.
  The controlled search returned eight qualifying orders in one tool call:
  five actual delays and three projected delays.
- Updated agent instructions to reuse tool results and avoid
  unnecessary repeated lookups.
- Improved CLI trace output to show tool, arguments, result size,
  and token usage without noisy HTTP logging.
- Tests: 207 passing.
- Remaining acceptance checks: complete Apex workflow with stock checks
  and eight local drafts; impossible-task budget stop with progress report.

## 2026-12-03: Challenge 8 — Model Context Protocol (MCP)

- Implemented the `meridian-ops` MCP server in `desk/mcp_server.py`.
- Exposed seven business tools, twelve policy resources and the
  `delay-apology` prompt.
- Added stdio and stateless Streamable HTTP transports, targeting
  protocol revision `2026-07-28`.
- Added HTTP bearer-token authentication with `desk:read` and
  `desk:write` scopes. Verified unauthenticated requests are rejected,
  read access works, and read-only credentials cannot invoke
  `draft_email`.
- Refactored the agent to discover tools dynamically through
  `desk/mcp_client.py` and `mcp_servers.json`.
- Added a third-party filesystem MCP server configuration.
- Verified server tools, resources and prompt using MCP Inspector.
- Verified the same Meridian MCP server from VS Code with GitHub
  Copilot Chat.
- Verified independent stateless HTTP client connections.
- Full test suite: 202 passing.

## 2026-12-05 — Challenge 9: Context Engineering and Memory

Implemented the Challenge 9 context engineering and memory capabilities.

- Added a context budget meter covering system prompts, tool definitions, conversation history and tool results.
- Added tool-result hygiene to save oversized results and retain summaries and retrieval handles.
- Implemented conversation compaction while preserving important task information.
- Added on-demand tool discovery and loading.
- Added persistent scratchpad support and re-reading after compaction.
- Implemented customer-specific long-term memory with separate JSON storage.
- Added provider prompt-cache usage tracking for cached input and cache-write tokens.

Validation and experiments:
- Verified a 60-round agent task preserves its first instruction through compaction.
- Verified context estimates remain approximately stable after compaction.
- Verified customer-memory persistence across separate runs and customer isolation.
- Conducted a three-request provider prompt-cache experiment.
- Recorded estimated prompt-caching savings of 54.63% using configured pricing.
- Automated test suite: 210 tests passed.

The prompt-cache cost comparison is an estimate, not an independently verified Azure invoice measurement. The cache experiment was standalone rather than an end-to-end application benchmark.
