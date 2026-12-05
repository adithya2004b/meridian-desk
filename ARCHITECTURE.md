# Architecture

## Ch01 — One call

```mermaid
flowchart LR
    U[desk ask] --> CLI[cli.py<br/>args, exit codes, hints]
    CLI --> CFG[config.py<br/>env → Settings]
    CLI --> LLM[llm.py<br/>ask, client]
    LLM --> R[retry.py<br/>backoff + jitter, Retry-After]
    R --> SDK[OpenAI SDK<br/>max_retries=0]
    SDK --> T{transport}
    T -->|normal| API[(Azure gateway)]
    T -->|DESK_SIMULATE_FAILURE| F[faults.py<br/>fake 429/500/timeout]
    CLI --> U2[usage.py<br/>cost + footer]
```

| Module | Responsibility | Knows about |
|---|---|---|
| `config.py` | Load and validate settings | env vars, `.env` |
| `llm.py` | Build request, call model, return `LLMReply` | OpenAI SDK |
| `retry.py` | Retry transient errors; classify retryable vs permanent | SDK exception types |
| `faults.py` | Test-only fault injection below the SDK | httpx2 (SDK's HTTP lib) |
| `usage.py` | Cost estimate and footer (pure functions) | `LLMReply` only |
| `cli.py` | Args, error → exit code + hint, printing | everything above |

**Request flow:** `cli` loads `Settings` → `llm.ask` starts a timer → `call_with_retries`
runs the API call → on a transient error, waits (Retry-After if given, else full
jitter) and retries, max 3 attempts → returns `LLMReply` (text, tokens, latency
incl. backoff, attempts) → `usage` formats the footer.

**Boundaries:** only `llm.py` touches OpenAI request/response types; the CLI never does.
The API is stateless: each call carries the system prompt + one question, nothing else.

**Known limitations:** no memory between calls; no streaming (full wait before any
output); ~4.8s startup when the repo is on `/mnt/c` under WSL.

## Ch02 — Conversation

```mermaid
flowchart LR
    U[you>] --> CLI[cli.py run_chat<br/>commands, multi-line, totals]
    CLI <--> CONV[conversation.py<br/>turns, window, note, to/from dict]
    CLI <--> SES[sessions.py<br/>safe names, atomic JSON]
    SES <--> F[(sessions/*.json)]
    CLI -->|windowed messages| LLM[llm.py stream_complete]
    LLM -->|on_text pieces| CLI
    LLM --> R[retry.py<br/>before first token only]
```

**Per turn:** add user message → `windowed_messages(limit)` drops oldest pairs (adds a
note if any were dropped) → `stream_complete` prints pieces as they arrive → add the
assistant reply → print footer and context line.

**Boundaries:** `conversation.py` is pure (no I/O); `sessions.py` owns files;
`llm.py` never prints (callback). Commands are handled by code; anything else goes to the model.

**Known limitations:** window drops by age, not importance; token count is an estimate
(+9–19%); mid-stream failures are not retried; memory lives only in RAM unless /save'd.

## Ch3: extraction pipeline
```mermaid
flowchart LR
  E[email .txt] --> R[request_extraction<br/>LLM + strict json_schema]
  R --> P[parse_extraction<br/>Pydantic validators]
  P -- valid --> OK[status ok]
  P -- validation error, repairs < 2 --> F[append bad output + errors] --> R
  P -- refusal / truncated / repairs used up --> NR[status needs_review]
  R -- LLMCallFailed --> ER[status error, re-runnable]
  OK & NR & ER --> J[out/results.jsonl]
  J --> REP[evals/report.py vs evals/labels]
```
LLM decisions: the extraction itself. Deterministic code: validation, repair routing, batching, scoring.

## Ch4: naive RAG
```mermaid
flowchart LR
  P[data/policies/*.md] --> C[chunk 800 chars / 80 overlap] --> E[fastembed bge-small, local] --> V[(Chroma vectorstore/)]
  Q[question] --> QE[embed query] --> V --> T[top 4 chunks]
  T --> L[LLM: answer only from context, cite doc#n] --> A[answer]
  A --> K[deterministic check: cited ids were retrieved]
```
Deterministic: chunking, hashing/upsert, retrieval ranking, citation-id check. LLM: the answer and the "Not in the documents" decision.
Known gaps: no exact-ID match, fixed top-4 is noisy, no retrieval metric, single-turn only, catalog not indexed.

## Ch05: advanced RAG

```mermaid
flowchart TD
    P[data/policies/*.md] --> C[Structure-aware chunking]
    C --> M[Chunk text + policy metadata]
    M --> E[FastEmbed embeddings]
    M --> V[(Chroma vectorstore)]
    E --> V

    Q[User question + history] --> RW[Query rewriting]
    RW --> D[Dense retrieval]
    RW --> B[BM25 retrieval]
    D --> F[Policy-scope filtering]
    B --> F
    F --> RRF[Reciprocal Rank Fusion]
    RRF --> CE[Cross-encoder reranking]
    CE --> T[Top relevant chunks]
    T --> L[LLM: answer original question]
    L --> A[Answer with citations]
```

**Ingestion:** `chunking.py` splits documents around their heading structure,
preserves tables and other block structures, and adds a context header with
document title, section and effective date. Each `Chunk` also carries its
`policy_id` and `effective_date`. `ingest.py` persists these fields as
Chroma metadata. Metadata-only changes update the stored metadata without
re-embedding unchanged text.

**Retrieval:** dense retrieval remains available as a baseline. Hybrid
retrieval combines dense results and BM25 keyword results using RRF.
Policy-scope filtering is applied before fusion so out-of-scope policy
chunks do not occupy the candidate rankings. The optional cross-encoder
reranker scores the fused candidates and returns the final top-k chunks.

**Conversation:** when RAG chat has conversation history, `query_rewrite.py`
turns a follow-up into a standalone retrieval query. Retrieval uses the
rewritten query, while answer generation retains the user's original
question. If rewriting fails, the original query is used.

**Policy precedence:** `policy_filter.py` encodes the known relationship
between `POL-RET-02` and `POL-RET-01`. The newer opened-items policy
supersedes the older policy's opened-item provisions, not the entire
standard Returns Policy. The current filtering rules are scope-specific;
they are not a general-purpose policy versioning engine.

**Evaluation:** `evals/retrieval.py` measures Recall@5 and MRR against the
40-question golden set. Retrieval metrics do not establish answer
faithfulness; answer-level evaluation and ablation remain separate work.

```markdown
## Ch06: tool calling

```mermaid
flowchart TD
    U[User question] --> CLI[cli.py: desk chat --tools]
    CLI --> TC[tool_calling.py: run_tool_calling]
    TC --> API[Azure Responses API]
    API -->|Final answer| A[Display answer]
    API -->|Function calls| V[Pydantic argument validation]
    V --> D{Tool dispatcher}
    D --> O[get_order: SQLite]
    D --> C[search_catalog: CSV]
    D --> S[check_stock: CSV]
    D --> M[calculate: safe AST evaluator]
    D --> P[search_policies: Ch05 retriever]
    O & C & S & M & P --> R[Structured tool result]
    R --> TC
```
**Tool definitions:** tool_calling.py defines the five function tools
with JSON parameter schemas and descriptions. The definitions are adapted
to the flat function schema expected by the Responses API.

**Execution:** run_tool_calling sends the conversation input and tool
definitions to the model. When the model requests tools, Desk validates
each call's arguments with Pydantic and dispatches it to the corresponding
Python function. Every result is returned using its function call ID.
The model can then use those results to produce an answer or request
another round of tools.

Multiple function calls in one model response are supported. The loop
allows at most 8 tool-call rounds.

**Tool boundaries:**
- get_order reads the SQLite database in read-only mode.
- search_catalog and check_stock read the product catalog.
- calculate uses a restricted Python AST evaluator; it does not use
  eval().
- search_policies reuses the Ch05 dense policy retrieval pipeline.
- execute_tool validates arguments, handles tool errors and logs the
  tool name, arguments, round, status and execution duration.

CLI: --tools enables tool-calling chat. It is mutually exclusive
with --rag, so the two modes cannot be enabled together.

## Ch07: bounded agent loop

```mermaid
flowchart TD
    U[User request] --> CLI[cli.py]
    CLI --> LOOP[tool_calling.py: agent loop]
    LOOP --> API[Responses API]
    API -->|Final answer| A[CLI response]
    API -->|Function calls| V[Pydantic validation]
    V --> D{Tool dispatcher}
    D --> O[Order search / lookup]
    D --> C[Catalog and stock]
    D --> M[Safe calculator]
    D --> P[Policy retrieval]
    D --> E[Local email draft]
    O & C & M & P & E --> R[Tool result]
    R --> LOOP
```

**Agent loop:** run_tool_calling sends the conversation input and
available function definitions to the Responses API. Function calls are
validated with Pydantic, dispatched to Python tools, and returned to the
model using their call IDs. The loop continues until a final response or
a stop condition is reached.

**Execution safeguards:** the loop limits tool rounds, cumulative token
usage, and elapsed time. It also detects repeated identical tool calls
with the same arguments to prevent unproductive repetition.

**Order search:** search_orders performs customer-name matching and
calculates actual or projected delay in SQLite. Its optional
min_delay_days parameter filters orders before line items are fetched.
This reduces unnecessary data sent to the model.

**Policy retrieval:** search_policies exposes the existing Ch05 retrieval
pipeline as an agent tool. The model decides when to retrieve policy
information and can issue a focused follow-up search when necessary.

**Email drafting:** draft_email writes a local .eml file under
outbox/. It does not connect to an email service or send messages.

**Trace:** each executed tool call records its name, arguments, result
size, round, token usage, status, and execution duration. The CLI prints
a compact trace to stderr.

**Boundaries:** tool argument validation and dispatch are deterministic.
The model decides which tools to call and how to use their results.
Email delivery is deliberately outside the system.

**Validation status:** the filtered Apex order search was verified with
one tool call, returning eight qualifying orders in 3,155 characters.
The complete multi-order drafting workflow and impossible-task budget
stop remain outstanding end-to-end acceptance checks.

## Ch08: Model Context Protocol (MCP)

```mermaid
flowchart TD
    U[User request] --> CLI[cli.py: desk chat --tools]
    CLI --> AGENT[tool_calling.py: bounded agent loop]
    AGENT --> CLIENT[mcp_client.py: dynamic MCP client]
    CONFIG[mcp_servers.json] --> CLIENT

    CLIENT -->|stdio| LOCAL[meridian-ops MCP server]
    CLIENT -->|stdio| FS[Third-party filesystem server]
    HTTP[Streamable HTTP clients] --> AUTH[Bearer token authentication]
    AUTH --> SERVER[meridian-ops MCP server]

    LOCAL --> TOOLS[Business tools]
    SERVER --> TOOLS
    TOOLS --> ORD[Orders and catalog]
    TOOLS --> STOCK[Stock and calculator]
    TOOLS --> POLICY[Policy retrieval]
    TOOLS --> EMAIL[Local email drafting]

    SERVER --> RES[Policy resources]
    SERVER --> PROMPT[delay-apology prompt]

    TOOLS --> RESULT[Structured tool results]
    RESULT --> CLIENT
    CLIENT --> AGENT
```

**MCP server:** desk/mcp_server.py exposes the Meridian business
capabilities through one MCP interface:
- Seven tools for order operations, catalog search, stock checks,
  calculation, policy search and local email drafting.
- Twelve policy resources using policy:// URIs.
- The delay-apology prompt for generating a delay-related response.
Transports: the server supports stdio for local processes and
Streamable HTTP for remote clients. HTTP runs in stateless mode, so
requests do not depend on a persistent MCP session.

Authentication and authorization: HTTP requests use bearer-token
authentication. The read token receives desk:read; the write token
receives both desk:read and desk:write. Read tools require the
read scope, while draft_email requires the write scope.

Dynamic MCP client: desk/mcp_client.py reads server definitions
from mcp_servers.json, connects to configured servers, discovers
their available tools and builds the tool definitions dynamically.
The agent dispatches calls through the MCP client rather than
maintaining its own hard-coded business-tool implementations.

Third-party integration: the configuration also includes the
filesystem MCP server, demonstrating that the client can discover
capabilities from another MCP server.

External clients: MCP Inspector was used to inspect tools,
resources and prompts. VS Code with GitHub Copilot Chat was used
to verify that an independent MCP-capable client can invoke the
same Meridian server.

Validation status: verified stdio discovery, HTTP transport,
authentication and scope enforcement, independent stateless HTTP
connections, Inspector access and VS Code tool invocation.
The full test suite passed with 202 tests.

## Ch09: context engineering and memory

```mermaid
flowchart TD
    USER[User request] --> CLI[CLI]
    CLI --> AGENT[Bounded agent loop]
    AGENT --> BUDGET[Context budget meter]
    BUDGET --> PROMPT[System prompt and tool definitions]
    BUDGET --> HISTORY[Conversation history]
    BUDGET --> RESULTS[Tool results]

    AGENT --> DISCOVERY[Tool discovery and on-demand loading]
    DISCOVERY --> MCP[Dynamic MCP tool registry]
    MCP --> AGENT

    AGENT --> HYGIENE[Tool-result hygiene]
    HYGIENE -->|Small result| CONTEXT[Model context]
    HYGIENE -->|Large result| FILE[Saved full result]
    FILE --> HANDLE[Summary and result handle]
    HANDLE --> CONTEXT

    AGENT --> COMPACT[Conversation compaction]
    COMPACT --> SUMMARY[Goal, decisions, open items and IDs]
    COMPACT --> SCRATCH[Re-read scratchpad]
    SCRATCH --> NOTES[notes.md]

    AGENT --> MEMORY[Customer memory tools]
    MEMORY --> STORE[Customer-specific JSON memory]

    AGENT --> API[Responses API]
    API --> USAGE[Provider usage metadata]
    USAGE --> CACHE[Cached input and cache-write tokens]
```
**Context budget meter:** Tracks estimated tokens used by the system prompt, tool definitions, conversation history and tool results.

**Tool-result hygiene:** Small results remain in conversation context. Large results are saved to files, with a concise summary and handle retained in context.

**Conversation compaction:** Summarizes older conversation history while preserving the goal, decisions, open items and important IDs. Scratchpad notes are re-read after compaction.

**Tools on demand:** Discovers available tools and loads relevant definitions only when needed, reducing unnecessary context usage.

**Scratchpad:** Maintains persistent working notes in notes.md so important task information survives conversation compaction.

**Customer memory:** Stores customer-specific information separately in JSON files under out/customer_memory/. Relevant memories can be retrieved across separate runs.

**Prompt-cache tracking:** Reads provider usage metadata to track cached input tokens and cache-write tokens, helping measure prompt-caching benefits.
