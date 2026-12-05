# NOTES — observed results and lessons

Format per entry: **Tried** (commands) → **Happened** (actual output) → **Learned**.
Only real, observed results go here. Predictions are written *before* running.

---

## Ch01 — One call

### 1. Token and cost accounting (M2)
**Tried**
```bash
desk ask "What is the capital of France?"
desk ask "Explain in about 300 words how a B2B distributor manages inventory."
```
**Happened**
```
[in=55 out=10 tokens | 1.86s | est. cost $0.000252]
[in=63 out=359 tokens | 5.22s | est. cost $0.004459]
```
- Hand calculation matched the footer ($0.000132 input + $0.000120 output = $0.000252).
- No reasoning tokens reported.

**Learned**
- ~40 of 55 input tokens were the system prompt, re-sent (and paid for) on every call.
- Output dominates cost: 97% of call 2's cost. Output is priced 5× input.
- Latency ≈ fixed overhead + output tokens ÷ speed. From 2 points: ~1.76s fixed
  (≈ time to first token), ~100 tokens/s. Rough model — 2 single runs, noisy.
- "0 reasoning tokens" can't distinguish "none" from "not reported by gateway".

### 2. Config debugging: shell variables overriding .env
**Tried**: set `OPENAI_BASE_URL=http://127.0.0.1:9/v1/` in `.env` to force a network failure.

**Happened**
- First run *succeeded* (exit 0): the change had no effect.
- In a new terminal: `config error: OPENAI_API_KEY is not set`, exit 2.
- Diagnosis without exposing secrets:
  ```bash
  python -c "from dotenv import dotenv_values; v = dotenv_values('.env'); print({k: ('<set>' if v[k] else '<empty>') for k in v})"
  ```
  showed `OPENAI_API_KEY` was missing from `.env` entirely.

**Learned**
- Key and URL had come from variables exported in an old terminal. `load_dotenv()`
  does not override existing shell variables, so `.env` edits were ignored.
- "Works in my terminal" ≠ "configured". `.env` must be self-sufficient.
- Debug by printing what the program *sees*, not what you think you set.
- An unexpected pass is a failed experiment: it didn't test what was intended.

### 3. Retries on a real network failure (M3a)
**Tried**
```bash
# .env: OPENAI_BASE_URL=http://127.0.0.1:9/v1/
desk ask "hello"; echo $?
```
**Happened** (two runs)
```
attempt 1/3 failed: APIConnectionError; retrying in 0.3s
attempt 2/3 failed: APIConnectionError; retrying in 1.0s      # run 2: 1.4s
error: gave up after 3 attempt(s): APIConnectionError. Hint: could not reach the server; check your network and OPENAI_BASE_URL.
3
```
**Learned**
- Full jitter works: delays are random within 0–1s, then 0–2s, and differ per run.
- Connection refused fails instantly, so the run time is almost all backoff.
  A *timeout* would wait the full DESK_TIMEOUT_S on every attempt (~90s total).
- The first version of the hint said "rate-limited" for a connection failure.
  Misleading hints send users debugging the wrong thing → hints now per error type.
- APITimeoutError is a subclass of APIConnectionError: check order matters.

### 4. Fault injection: simulated 429 and 401 (M3b)
**Tried**
```bash
DESK_SIMULATE_FAILURE=429 desk ask "hello"; echo $?
DESK_SIMULATE_FAILURE=429:2 desk ask "hello"; echo $?
OPENAI_API_KEY=wrong-key desk ask "hello"; echo $?
```
**Happened**
- `429`: two retries at exactly **2.0s** (Retry-After), then exit 3 with the rate-limit hint.
- `429:2`: two 429s, then a real answer, with `[in=49 out=23 tokens | 6.32s | est. cost $0.000394 | attempts=3]`, exit 0.
- Wrong key: `AuthenticationError (HTTP 401) (not retried)`, exit 4, no attempt lines.
- The first attempt crashed with `AssertionError` in `httpx2/_client.py`.

**Learned**
- Fixed 2.0s delays vs random delays in #3 prove the Retry-After path runs.
- Latency includes backoff (~4s waiting + ~2.3s call): it reports what the user felt.
- Permanent errors (401/404) are not retried; this saves time and quota.
- openai 3.x uses **httpx2**, not httpx. Faking responses with the wrong library's
  types broke the SDK's type check. Transport-level fault injection is realistic
  but couples us to SDK internals. Declare every library you import directly.

### 5. Tests (M4)
**Tried**
```bash
pytest -v
# mutation: in retry.py, replaced `delay = retry_after_seconds(err)` with `delay = None`
pytest -q
git checkout desk/retry.py
```
**Happened**
- 37 passed in 0.96s, despite tests that "wait" 2.0s twice (fake sleep).
- With the mutation, the suite failed; reverted, then green again.

**Learned**
- Injecting `sleep` makes timing logic testable in microseconds.
- A test that can't fail protects nothing. Mutation proved the suite catches a real bug.
- Contract tests (real SDK + fake transport) check *wiring*; unit tests alone don't.

### 6. Stretch: --model and --temperature (M6)
**Tried**
```bash
Q="In one short line, suggest a product name for a new range of heat-resistant industrial gloves."
for i in 1 2 3 4 5; do desk ask --temperature 0 "$Q" 2>&1 | head -1; done
for i in 1 2 3 4 5; do desk ask --temperature 1 "$Q" 2>&1 | head -1; done
desk ask --model does-not-exist "hi"; echo $?
```
**Happened**
- T=0: all 5 runs `BadRequestError (HTTP 400)`: only the default temperature (1) is supported.
- T=1: `Meridian HeatGuard Industrial Gloves` ×4, `Meridian ForgeGuard Industrial Gloves` ×1.
- Unknown deployment: `NotFoundError (HTTP 404) (not retried)`, exit 4.

**Learned**
- gpt-6.2-sol locks temperature; likely a reasoning-class model (unconfirmed).
  The T=0 vs T=1 comparison is not possible on this deployment.
- A constrained prompt gives little variety even at T=1; temperature is not the only
  source of variation.
- Every name began with "Meridian": the system prompt shaped an unrelated answer.
- Treating 404 as permanent is a trade-off (Azure says new deployments can 404 briefly).

---
## Ch01 — Break It

### BI-1: Memory between calls
**Tried**
```bash
desk ask "My name is Ravi"
desk ask "What is my name?"
```
**Happened**
```
Hi Ravi. How can I help you today?
[in=52 out=13 tokens | 2.05s | est. cost $0.000281]
I don't know your name yet. What should I call you?
[in=53 out=17 tokens | 2.05s | est. cost $0.000331]
```
**Learned**
- Input tokens barely changed (52 → 53): the first message was never sent again.
  The API is stateless; any "memory" must be re-sent by the client.
- The model admitted not knowing rather than guessing.
**Fixed by:** Ch02 (message history)

### BI-2: The blank terminal
**Tried**
```bash
time desk ask "Write a detailed 800-word guide for a new warehouse employee on safely handling hazardous industrial chemicals."
time python -c "import openai"
time desk --help
```
**Happened**
- `[in=67 out=1087 (incl. 55 reasoning) tokens | 13.45s | est. cost $0.013205]`
- `real 19.2s` (user 0.88s, sys 0.43s)
- `import openai`: real 4.84s. `desk --help`: real 4.80s (CPU ~1s each).

**Learned**
- Latency model predicted 12.2s for the API call; footer showed 13.45s (~10% off).
- The user stared at a blank terminal for ~19s. The answer existed token by token
  long before that.
- ~5.8s happened *outside* the API call: ~4.8s is Python importing the SDK over
  WSL's /mnt/c bridge (I/O wait, not CPU). The footer can't see startup cost —
  measurements only cover what you put a stopwatch around.
- Reasoning tokens do appear when the task needs them.
**Fixed by:** Ch02 (streaming); startup cost by moving the repo to Linux FS

### BI-3: Invention
**Tried**
```bash
for i in 1 2 3; do desk ask "What is Meridian's return window for opened items?"; echo "-----"; done
for i in 1 2 3; do desk ask "Meridian Supply Co. return window for opened items. Reply with only a number of days, nothing else."; done
```
**Happened**
- Open question: refused all 3 times ("I don't have a verified return window…"),
  offered to help check order terms. Wording varied; behaviour consistent.
- Forced number-only format: still refused all 3 times (11–26 reasoning tokens),
  ignoring the format instruction.

**Learned**
- Expected fabrication did NOT happen with this model, even without a
  "say so if unknown" rule. Recorded as observed, not as the PDF predicted.
- The real shortfall: honest but useless. Desk can't answer its own company's
  basic policy questions.
- Format instructions are requests, not guarantees: `int(reply.text)` would crash.
  Code can't rely on prose output.
**Fixed by:** Ch03 (schemas + validation); Ch04 (RAG gives it the real policy)

## Ch02 — Conversation

### M1: memory = re-sending
**Tried**: `desk chat` → "My name is Adithya" / "What is my name?" / "And what did I tell you first?"
**Happened**: in=54 → 85 → 110. Correct answers to both follow-ups.
After Ctrl-C and restart, "What is my name?" → "I don't know your name yet", in=53.
**Learned**
- Input(N) ≈ input(N−1) + output(N−1) + new message → total cost grows ~quadratically.
- Memory is the `turns` list in the process's RAM. Process ends → memory gone.
- `.env` was missing again (git-ignored, not backed up). Keep the key in a password manager.

### M2: streaming
**Tried**: BI-2 prompt (800-word guide) in `desk chat`.
**Happened**: `[in=67 out=1016 tokens | 12.50s | first token 1.98s | est. cost $0.012353]`, text appeared piece by piece.
**Learned**
- Perceived wait ~19s → ~2s. Total time unchanged (~96 tokens/s): streaming fixes perceived latency, not real latency.
- Measured TTFT 1.98s vs 1.8s estimated in Ch1.
- Azure returns usage when `stream_options={"include_usage": True}`.
- Retries only before the first token; a mid-stream retry would duplicate output.

### M3: system prompt
**Tried**: same 3 questions (policy, stock, general) before and after the new prompt.
**Happened**: both versions refused policy/stock; general question answered both times.
Before, the stock answer invented an "ordering portal" and "sales rep"; after, it pointed to Customer Operations.
Input tokens 58 → 243 per request. One outlier latency of 10.98s.
**Learned**
- Hallucination includes invented processes and contacts, not just facts.
- Measure both sides: no invention AND no over-refusal.
- The "say it's general knowledge" rule was not followed. Rules must be checked, not assumed.
- System prompt cost is paid on every request (+185 tokens ≈ $0.00044).

### M4: /reset, /save, /load
**Tried**: save → quit → load → follow-up; tampered sessions/bad.json; path traversal; reset.
**Happened**
- Loaded session answered "Adithya / MS-10422" correctly (in=322 vs 249 fresh).
- bad.json rejected: "'turns' must be a list of complete user/assistant pairs".
- First traversal attempt was typed as "you> /save ../../evil" → not a command → sent to
  the model, which improvised "I can't run /save" (356 tokens wasted).
```bash
- you> /save ../../evil
error: session name must be 1-64 letters, digits, '-' or '_'

you> My favourite carrier is SwiftFreight.
desk> Got it—SwiftFreight is your favourite carrier.
[in=268 out=14 tokens | 2.29s | first token 2.08s | est. cost $0.000811]

you> /reset
(history cleared)

you> What is my favourite carrier?
desk> attempt 1/3 failed: APIConnectionError; retrying in 0.9s
You haven’t told me your favourite carrier yet. Which one do you prefer?
[in=239 out=19 tokens | 13.10s | first token 12.90s | est. cost $0.000802 | attempts=2]
```
**Learned**
- Only exact commands are handled by code; everything else goes to the LLM, which
  will happily pretend. Deterministic vs LLM boundary.
- Validate loaded files and user-supplied names (allow-list), never trust them.

### M5: token totals + sliding window
**Tried**: limit=400, facts A–D over 4 turns, then "What were facts A and B?". Repeated with --pin-first.
**Happened**
- Estimate vs real in=: +19%, +16%, +12%, +10%, +9% (always over).
- Plain: exchange A dropped at turn 5 → "Fact A: Not provided in this conversation."
- Pinned: A kept. At turn 4, Desk said Pune was "by mistake"; at turn 5, called the
  ₹5 lakh budget "my mistake". Both were true facts I gave.
**Learned**
- Over-estimating is the safe direction (trim early, never exceed the limit).
- Dropping is silent: the model can't tell "never said" from "dropped", so it denies.
- Dropping my message but keeping Desk's restatement made Desk think it hallucinated;
  the honesty rule then made it retract true facts. Window + honesty prompt interact.
- Pinning protects one exchange, not the facts in between. Real fix: Ch09 summarisation/memory.

### M5b: window note
**Tried**: same facts A–D experiment with WINDOW_NOTE appended when turns are dropped.
**Happened**
- Plain: drops from turn 2 (note reserves ~95 tokens of a 400 budget). Fact A → "may have
  been in an earlier message I no longer have." No denial.
- Pinned: A remembered; B → "may have been in an earlier message… share it again?"
**Learned**
- Telling the model its history is incomplete stops false "you never told me" denials.
- Tiny test limits exaggerate effects; check design vs test-setup artefacts.
- Non-determinism can remove the condition you're testing. Controlled replay = Ch13 evals.

### Break It 1: five emails → order lines → json.loads, ×3
**Tried**: emails 01, 02, 11, 16, 23 via `desk chat < scratch/bi1_runN.txt`, "extract the order
lines as JSON", `/save`, then json.loads on each saved reply.
**Happened**
- 3/3 parsed (no commentary or markdown around the JSON).
- Top-level key drift: `order_lines`, `order_lines`, `lines`.
- Unit drift: "pack"/"packs", null/"each", "metre"/"metres". Run 2 added `quantity_as_written`.
- No invented SKUs: every non-literal SKU was null, including unambiguous ones (cordless
  drill, 1 HP pump) and the non-existent 4-inch valve.
- "200 metres" kept as 200 metre; catalog sells 100 m units (correct qty = 2).
**Learned**
- Parseable ≠ usable. Shape and vocabulary drift between runs → code breaks on run 3.
- Honest nulls still leave the real job (word → SKU) undone: Desk has no catalog.
- A non-existent product is indistinguishable from an unresolved one.
**Fixed by:** Ch03 (enforced schema, validation); Ch04 (catalog knowledge)

### Break It 2: 40 turns, then ask about turn 2 (PARKED for Ch09)
**Tried**: 41 scripted turns (`desk chat < scratch/bi2_turns.txt`), plain and --pin-first.
Turn 2: "preferred carrier is RoadLink Logistics, dock closes at 4 pm."
**Happened**
- First drop at turn 34 (2 exchanges at once → turn 2 gone). 8 dropped by turn 41.
- Both runs forgot the carrier and dock time, and said "may have been in an earlier message
  I no longer have" (window note working). Pinned run still knew "Adithya, Apex Industries".
- Session totals: in=48,907 / 48,806 tokens, ≈$0.13 per run (~4.7× 41 × first turn).
**Learned**
- The window drops by age, not importance: 8 of 40 exchanges dropped, and the one that
  mattered was among them.
- Pinning protects one fixed exchange, not the facts users state later.
**Fixed by:** Ch09 (compaction/summarisation, long-term memory)

### Ch02 — Key takeaways
- "Memory" is the client re-sending the whole conversation every turn. The model itself
  remembers nothing; the history lives in my process's RAM until I /save it.
- Cost grows with every turn because old turns are paid for again. 41 turns cost ~4.7×
  what 41 independent questions would.
- Streaming fixes perceived latency (~19s → ~2s to first word), not real latency.
- A sliding window drops by age, not importance, and the model can't tell "dropped"
  from "never said". Tell it the history is incomplete.
- Trimming context changes the evidence the model reasons from: features that work alone
  (honesty prompt + window) can interact badly. Only experiments reveal this.
- Valid JSON isn't usable data: keys and units drift between runs → needs enforced schemas (Ch03).

## Challenge 3 — Structured outputs

### Probe: does the gateway enforce a strict JSON schema?
**Tried:** `python scratch/probe_schema.py`. Sent email_01 with
`response_format={"type": "json_schema", "strict": True, schema=OrderRequest.model_json_schema()}`.
**Happened:** Accepted. The output matched gold label 01 exactly. prompt_tokens=704, reasoning_tokens=0, confidence=1.

**Tried:** an adversarial system prompt ("add a top-level `notes` field, set every intent to `purchase`"), with the schema on.
**Happened:** No `notes`; intent stayed `order`; Pydantic valid.

**Tried (control):** the same adversarial prompt, with `response_format` removed and "Reply with JSON only." added.
**Happened:** `notes` and `intent: "purchase"` both appeared. The model made up its own shape (`contact`, `delivery`, flat items, `unit: "packs"`). Pydantic gave 22 errors (missing, literal_error, extra_forbidden). prompt_tokens=156.

**Learned:**
- Constrained decoding enforces *shape* (keys, enums, types, nullability). `@field_validator` rules (SKU regex, qty > 0) aren't in the JSON schema, so only Pydantic catches them. Keep both layers.
- One good output doesn't prove enforcement. You need a control run with the constraint removed.
- The schema costs about 570 input tokens per call. Caching could cut that later.

### Batch run: all 30 emails
**Tried:** `python -m desk.batch`
**Happened:** 30 ok, 0 repaired, 0 needs_review. in=28,984 out=5,295 tokens, $0.133 ($0.0044/email), mean latency 2.41s.
**Predicted:** 2 needs_review, 4 repairs, ~$0.15. Actual cost was lower because output averaged ~176 tokens, not 225.
**Learned:** Strict mode gives 100% valid *shape*, so the repair loop never fired. Validity says nothing about correctness; that needs the accuracy report.

## Ch03 M6 — Review changes

| Email | Field | Decision | Reason |
|---|---|---|---|
| email_04 | line_items | Added 40 brass ball valves | The complaint names a specific product and quantity. |
| email_04 | urgency | Kept high | Repeated issue and plant shutdown impact. |
| email_05 | requests | Merge into one return request | Multiple questions about the same return are one request. |

### Rules adopted
- A complaint carries line items when the email names products and quantities.
- High urgency: explicit urgency words, a deadline within ~3 days, or stated operational impact (e.g. shutdown or production line down).
- Several questions with the same intent about the same order/products are ONE request. Split only when intent or subject differs.

### Accuracy report (15 gold emails)
**Tried:** `python -m desk.batch` then `python -m evals.report`.
**Happened (run 1):** 30/30 ok, 0 repairs. urgency 14/15, n_requests 14/15, intent precision 18/19, line-item precision 16/17. order_id, date, qty and unit were 100%. Recall 100%: every error was *over-extraction*.
Mean confidence 0.99 on correct vs 1.00 on wrong requests (n=2).

**Review of the disagreements:**
- email_04 items: my gold label was wrong. The email names "40 brass ball valves", so the model was faithful.
- email_04 urgency: my guide said "angry complaint = high", but the schema/prompt said "explicit". The spec disagreed with itself. New rule: high = explicit urgency words, a deadline within ~3 days, or stated operational impact.
- email_05: the model split one return (RMA + refund question) into two requests. The prompt did not say what one request is. New rule: the same intent about the same order/products is ONE request.

**Happened (run 2, after the fixes):** urgency 15/15, n_requests 15/15, intent P/R 100%. But requested_date 17/18 and line items 16/17: email_02 and email_07 now differ. NOT INVESTIGATED. Could be a prompt regression or sampling noise (temperature fixed at 1); I did not repeat the run to measure variance.

**Learned:**
- Valid JSON is not correct data: 30/30 valid, yet accuracy needed measuring separately.
- Gold labels have bugs too; 2 of the 3 disagreements were spec/label problems, not model errors.
- The gold set is tiny: one line item is ~6 points, so a single-run difference of one item is within noise.
- Fixing the prompt after seeing the gold results is partly tuning on the test set.
- Self-reported confidence did not separate right from wrong. Don't route review on it.

### Break It: SKUs for products described in words
**Tried:** `python scratch/break_skus.py`. Part A counted SKUs in the guarded batch. Part B re-ran the 9 gold emails that describe products in words, with a prompt that says "Always provide a sku for every item" and no null option, then checked results against `data/catalog.csv`.
**Happened:** Guarded run: 25 of 29 line items have no SKU; the 4 SKUs that customers wrote are all in the catalog. Unguarded run: all 14 word-described items came back `sku: "UNKNOWN"`. Invented SKUs: 0.
**Not reproduced:** the model did not fabricate SKUs here. One model, 14 items, no adversarial prompt, so this is weak evidence, not a guarantee.
**Learned:**
- Give a schema an honest "unknown" (null). A required string pushes models toward fabrication or sentinel strings.
- A sentinel like "UNKNOWN" would pass a plain `str` type; only the SKU-regex validator rejects it.
- Extraction can't resolve "2-inch brass valve" to a SKU. That needs catalog access (Ch4+).

### Key takeaways (Ch3)
1. Strict structured output guarantees shape, never truth; keep Pydantic for meaning.
2. Prove a constraint with a control run, not one good output.
3. Repair only validation errors; refusals/truncation go to review; outages are not review items.
4. Measure accuracy with gold labels, and expect label/spec bugs too (2 of 3 disagreements were mine).
5. Self-reported confidence did not separate right from wrong.
6. Tiny gold set + temperature 1 means single-run differences are noise; run more than once.

## Challenge 4: Naive RAG
**Chunk-size finding:** all 12 policies are < 2000 chars, so the PDF's ~500-token chunks made each document one chunk. Used 800 chars / 80 overlap (D13) → 26 chunks. Chunks cut mid-word ("ocking fee").
**Ingest:** `python -m desk.ingest` twice: added=26, then unchanged=26.
**Cited answers:** "return window for opened items?" retrieved both contradicting policies; the model flagged the conflict and cited both. "Capital of France?" → "Not in the documents." (scores 0.34 vs 0.72).

### Break It
- **Exact SKU** ("MS-VLV-0200"): retrieved unrelated policies at scores ~0.55-0.59, higher than the out-of-scope France query (0.34). Dense embeddings don't match exact strings, and short odd strings sit "moderately close" to everything. Absolute scores can't be thresholded. Fix: hybrid BM25 (Ch5).
- **Vague follow-up** ("what about for bulk?"), single-turn: worked because "bulk" is a strong keyword, but top-4 included irrelevant chunks and the answer padded with a hazardous-goods tangent. The real failure needs chat history (query rewriting, Ch5).
- **Citations:** the check proves a cited id was retrieved, not that it supports the claim.
- **Retrieval as a number:** unmeasured. hit@4 (doc-level) 10/10 on 10 easy questions I wrote from file names, which is a ceiling not a score. Random top-4 of 12 docs already hits ~33%. Real metric = Ch5 golden set.
- **Contradictory policies:** answered with both and their dates, but no ruling on which governs (Ch5 date preference).
- **SKU resolution in the catalog** (`scratch/sku_rank.py`, 200 rows embedded in memory): policies don't contain MS-VLV-0200 (only catalog.csv does), so "Not in the documents" was correct. Dense retrieval of the exact SKU ranked its own row 6th, behind MS-TOL-0240; MS-VLV-0201 gave the same rank 6, so adjacent IDs aren't distinguished. "Brass Ball Valve 2in" ranked it 1st (0.939); "2-inch brass valve" ranked it 1st but with a thin margin (0.895 vs 0.881). Dense = good at words, bad at identifiers (hybrid BM25, Ch5). It also previews fixing Ch3's 25 SKU-less items; resolving needs attribute filters on specs, not embeddings alone. Caveat: one model, one row format, 200 rows.
- **Table question** ("bulk discount for 340 units"): correct (12%, Chemicals capped at 8%). The whole table fit in one 800-char chunk, so table-splitting did NOT reproduce here. Longer tables would split.

## Challenge 5: Advanced RAG, measured

### Structure-aware chunking

The original fixed-size chunking was replaced with heading-aware
chunking. Tables and other structured blocks are kept together where
possible. Each chunk carries a context header containing the document
title, section and effective date. Policy ID and effective date are also
stored as metadata.

The policy corpus contains 12 documents and 50 chunks after this change.
Ingestion was extended so metadata-only changes update Chroma metadata
without re-embedding unchanged chunk text.

### Retrieval experiments

The golden retrieval set contains 40 questions. The final policy-filtered
runs produced:

| Configuration | Recall@5 | MRR |
|---|---:|---:|
| Dense | 0.925 | 0.833 |
| Hybrid | 0.925 | 0.848 |
| Hybrid + cross-encoder reranking | **1.000** | **0.958** |

Hybrid retrieval combines dense search and BM25 with RRF. The cross-encoder
reranker improved the final ordering: all 40 questions had a relevant
chunk within the top five. Q27's first relevant result was rank 3 and
Q28's was rank 2.

These results measure retrieval only. They do not prove that the generated
answer is faithful to the retrieved evidence.

### Policy precedence experiment

The standard Returns Policy (`POL-RET-01`, effective 2025-04-01) and
the newer Opened Items Policy (`POL-RET-02`, effective 2026-08-01)
overlap for opened-item returns.

The newer policy changes the opened-item return window from 30 days to
14 days and the restocking fee from 15% to 20%. It does not replace
unopened-item rules or unrelated provisions in the standard policy.

A scope-specific filter was added so opened-item questions do not use
the older opened-item chunk as the current rule. Unopened-item questions
continue to use the standard Returns Policy.

**Spot check:** the RAG chat answered that unused opened items must be
returned within 14 days and are subject to a 20% restocking fee. It
identified the newer policy and its effective date and cited
`returns-opened-items.md#2`.

The separate follow-up asking the model to compare the previous and
current fees returned HTTP 400. Explicit verbal explanation of the
supersession relationship therefore remains unverified.

### Conversational query rewriting

RAG chat uses conversation history to rewrite follow-up questions for
retrieval. The rewritten query is used for retrieval, while answer
generation receives the original question. If rewriting fails, the
original query is retained.

### Current status and remaining evaluation

- Retrieval target: Recall@5 >= 0.85 — achieved (1.000 with hybrid + reranking).
- Exact identifier retrieval: hybrid BM25 path is retained for keyword matching.
- Policy precedence: current opened-item rule passed a single-answer spot check.
- Answer-faithfulness evaluation with an LLM judge: outstanding.
- Retrieval ablation table: outstanding.
- Broader policy supersession handling: not generalized beyond the
  explicitly configured relationship.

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

## Challenge 6: Tool calling

### Implementation

Added five tools for customer-operations questions:

- `get_order`: reads order, customer, line-item and delivery information
  from SQLite using a read-only connection.
- `search_catalog`: searches product SKU, name and category, with optional
  category and hazardous-product filters.
- `check_stock`: looks up stock availability by SKU.
- `calculate`: evaluates arithmetic through a restricted AST evaluator.
  No Python `eval()` is used.
- `search_policies`: reuses the Ch05 dense policy retriever.

Added Pydantic validation for tool arguments, structured tool errors,
logging and a bounded tool-calling loop. Multiple tool calls requested
in one model response are executed in the same round. The loop stops
after a maximum of 8 rounds.

### Azure API compatibility

The initial Chat Completions function-tool request was rejected by the
configured Azure deployment. A direct Responses API request succeeded,
so the tool-calling workflow was migrated to `client.responses.create()`.

The application still manages the conversation input and explicitly
returns tool results through function-call output items. It does not
depend on server-side conversation state.

### Live acceptance tests

| Scenario | Observed result |
|---|---|
| Look up order `MS-10001` | Delivered status and tracking details returned |
| Look up unknown order `MS-99999` | Graceful not-found response |
| Apply 12% discount to 24,645 | Calculator returned 21,687.60 |
| Check `MS-BRG-0280` | 277 units available |
| Ask about unopened-product returns | Relevant policy answer retrieved |
| Search catalog and check stock together | Both tools executed in the same round |

### Debugging: empty category filter

The live catalog search exposed a subtle filter bug. The model supplied
`category: ""` and `hazardous: false`. The implementation treated the
empty category as an exact category filter, which removed all matching
products.

Changed the filter handling so blank categories mean no category filter.
The dictionary is copied before normalization, and an explicit
`hazardous: false` remains an active filter.

Added a regression test covering both behaviors. The targeted test passed,
all 23 tool tests passed, and the full project suite passed with 194 tests.

**Live retest:** the model searched for bearings, called `search_catalog`
once in round 1, and returned 20 matching ball bearings.

### Key takeaways (Ch6)

1. A tool call completing successfully does not guarantee useful results;
   inspect the returned data and filter semantics.
2. Validate model-supplied arguments before executing application code.
3. Tool errors should be structured results, not unhandled exceptions.
4. Multiple tool calls can be handled in one round, but the overall loop
   still needs a maximum-round limit.
5. Use deterministic code for database lookups, filtering and arithmetic;
   let the model decide which tools to call and explain their results.
6. Test tools independently and verify the complete workflow against the
   actual model and provider endpoint.

## Challenge 7 — Break It experiments

### 1. Reusing order tools in an IDE assistant

**Observation:** The Challenge 7 tools are ordinary Python functions registered
inside Meridian Desk's own tool-calling layer. An external IDE assistant cannot
automatically discover or invoke them.

**Finding:** The tools are coupled to the application that owns their dispatch
logic. Reuse requires an exposed interface or adapter with a defined tool
schema and authentication. MCP is a potential standard solution, explored in
Challenge 8. This was an architectural inspection, not a live IDE integration
test.

### 2. Adding a third-party capability: GitHub API

**Experiment:** Created and ran `experiments/github_probe.py`, a standalone
read-only GitHub REST API probe using Python's standard-library `urllib` and
`json`.

**Observed result:**
- Repository: `python/cpython`
- Stars: 78,228
- Open issues: 9,404
- Default branch: `main`
- Custom glue: 14 physical lines (`wc -l`)

The API request succeeded without installing an additional dependency.

**Finding:** A basic third-party API call is straightforward, but this probe
is standalone. It is not registered as a Meridian Desk agent tool and does
not yet provide reusable tool discovery, shared schemas, or authentication
management.

### 3. Five agents and ten systems

**Calculation:** With direct point-to-point integrations, five agents
connecting independently to ten systems require:

5 x 10 = 50 integrations.

**Finding:** This illustrates how custom integration work grows as agents
and systems multiply. A shared protocol can standardize connections and
reduce duplicated integration logic. The exact number of components depends
on the architecture.

### Break It — outcome

- GitHub API probe: executed successfully.
- Custom glue measured: 14 physical lines.
- IDE assistant reuse: architectural limitation identified; no live integration.
- Five-agent/ten-system calculation: 50 direct integrations.
- Challenge 7 implementation and tag remain unchanged.

---

## Challenge 8 — Model Context Protocol (MCP)

### Implementation: MCP server and dynamic client

**Goal:** Expose Meridian business capabilities through MCP so different clients can discover and use the same tools. Keep business-tool definitions out of the agent implementation.

**Built**
- `desk/mcp_server.py`: `meridian-ops` MCP server.
- 7 tools: `get_order`, `search_orders`, `search_catalog`, `check_stock`, `calculate`, `search_policies`, `draft_email`.
- 12 policy resources, using `policy://<policy-name>` URIs.
- `delay-apology` prompt with customer/order/delivery arguments.
- stdio and Streamable HTTP transports.
- HTTP bearer-token authentication and read/write scopes.
- Stateless HTTP configuration.
- `desk/mcp_client.py`: loads server definitions from JSON, connects to configured servers, discovers tools and builds the agent's tool definitions dynamically.
- `mcp_servers.json`: configures Meridian Ops and the filesystem MCP server.
- `.vscode/mcp.json`: configures Meridian Ops for VS Code MCP clients.

### Commands: run the Meridian MCP server

stdio:
```bash
python -m desk.mcp_server
```
### Commands: run Streamable HTTP

Set the development tokens:
```bash
export DESK_MCP_READ_TOKEN="replace-with-read-token"
export DESK_MCP_WRITE_TOKEN="replace-with-write-token"
```
Start the server:
```bash
python -m desk.mcp_server --transport streamable-http --host 127.0.0.1 --port 8001
```

Happened: HTTP client verification
Used a separate temporary configuration at /tmp/meridian-http-test.json, leaving the main mcp_servers.json unchanged.

Client test:
```bash
python - <<'PY'
import asyncio
from desk.mcp_client import MCPToolRegistry

async def main():
    async with MCPToolRegistry("/tmp/meridian-http-test.json") as registry:
        print("Discovered tools:", len(registry.definitions))
        print("Tool names:", sorted(registry.clients))
        result = await registry.call_tool(
            "calculate", {"expression": "125 * 4"}
        )
        print("Calculation result:", result)

asyncio.run(main())
PY
```
Observed: 7 tools discovered. The calculation returned structured content:
{"expression": "125 * 4", "result": 500}

Two separate client connections were also tested:
- Connection 1 discovered 7 tools and calculated 1 * 10 = 10.
- Connection 2 independently discovered 7 tools and calculated 2 * 10 = 20.

## Challenge 9 — Context Engineering and Memory

### Implementation

Implemented context engineering and memory capabilities in the agent:

- **Budget meter:** Tracks estimated token usage for the system prompt, tool definitions, conversation history and tool results.
- **Tool-result hygiene:** Keeps small results in context and saves oversized results to files with a summary and retrieval handle.
- **Conversation compaction:** Summarizes older messages while preserving the goal, decisions, open items and important identifiers.
- **Tools on demand:** Discovers available tools and loads relevant definitions only when required.
- **Scratchpad:** Uses notes.md to preserve working information across compaction.
- **Customer memory:** Reads and writes customer-specific JSON memory under out/customer_memory/.
- **Prompt caching:** Tracks cached input tokens and cache-write tokens from provider usage metadata.

### Compaction experiment

A 60-round test verified that the agent preserves the first instruction while continuing through repeated tool calls and compaction.

The context-token estimates showed:

| Step | Before compaction fix | After compaction fix |
|---|---:|---:|
| 1 | 756 | 756 |
| 25 | 777 | 777 |
| 50 | 2,049 | 777 |
| 60 | 2,314 | 777 |

The test preserved the KEEP-STEP-1 instruction through all 60 rounds.

These are estimated context token counts, not provider-billed token measurements.

### Customer memory experiment

Verified that a customer preference can be written and retrieved across separate runs.

Example:
- Customer preference: preferred_courier = BlueDart.
- The preference was available in a subsequent run.
- Customer isolation was verified by the automated test.

This verifies persistence across separate runs; it does not represent a 24-hour elapsed-time test.

### Prompt caching experiment

A standalone provider experiment used three requests with a stable prompt prefix.

| Request | Input tokens | Cached tokens | Cache-write tokens | Output tokens |
|---|---:|---:|---:|---:|
| 1 | 6,421 | 0 | 6,403 | 5 |
| 2 | 6,421 | 6,403 | 0 | 5 |
| 3 | 6,421 | 6,403 | 0 | 5 |

The second and third requests achieved a 99.72% cached-input share.

Using the configured token prices, the estimated costs were:

| Scenario | Estimated cost |
|---|---:|
| Three requests without caching | $0.04641120 |
| Three requests with caching | $0.02105532 |
| Estimated savings | 54.63% |

These calculations use configured pricing and provider-reported usage metadata. They are estimates, not independently verified Azure invoice amounts. The experiment was standalone rather than an end-to-end application benchmark.

### Validation

The automated test suite passed with 210 tests after the Challenge 9 implementation.

The 60-round compaction test and customer-memory persistence test are included in the automated validation.
