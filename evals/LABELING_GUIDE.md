# Labelling guide: gold set for Ch3 extraction

The gold set is 15 emails from `data/emails/`, labelled against `desk/schema.py::OrderRequest`.
Answer keys live in `evals/labels/`, never in `data/`, so the extractor can't see them (evaluation leakage).

> **Provenance:** these labels were first drafted by an AI assistant and then reviewed by me.
> Changes I made in review are listed at the bottom. Keep this in mind: an LLM labelling data
> for an LLM extractor can share the same blind spots.

## Core rule
**Extract what the email says; don't interpret it.** If a value isn't stated, use `null` (or `[]`).
No guessing SKUs, quantities, dates or customer names.

## Fields

### customer
- Take it from the email body or the signature's company name only.
- Never infer it from the sender's email domain (emails 15 and 28 → `null`).

### urgency
- `high`: explicit urgency ("urgent", "ASAP", a line-down or shutdown, an angry complaint about lateness).
- `low`: explicitly not urgent ("no rush", "whenever").
- `normal`: everything else.

### requests (one per distinct ask)
- **Several asks mean several requests** (D10). Each is scored with multiset precision/recall.
- **Intent mapping:**
  - `order`: buy something new, or add items to an existing order.
  - `status`: where is it, when will it ship.
  - `complaint`: lateness, damage, wrong items, **billing disputes** (06).
  - `return`: send goods back, RMA, refund for returned goods.
  - `other`: quotes or pricing questions (10), **cancellations** (12), **credit-limit requests** (23).
- A delay complaint that also asks "when will it arrive?" is **one** complaint, not complaint + status (04).

### line_items
- Include line items only when the request concerns specific products. A complaint about a whole order has `[]`.
- `sku`: only if the email literally writes it in `MS-ABC-1234` format. A product described in words gets `sku: null` and its words go in `description`.
- `description`: the customer's words, lightly trimmed. Don't normalise to catalogue names.
- `quantity`: the stated number, or `null` if none is stated.
- `unit`:
  - Use it only if it maps cleanly to one of each/pack/box/metre/litre/drum.
  - "nos" or "pcs" → `each`.
  - Units outside the list ("pairs", "sets") → `null`, with the number still kept in `quantity` (06).
  - A bare count with no unit word → `null`.
- A repeat order with no products named ("same as last time, doubled") → an `order` with `[]` (22).

### order_id
- Only an `MS-12345` ID that the request is about.
- An ID mentioned as context for a different request isn't copied onto it.

### requested_date
- This is the date the customer **wants** something by. Use ISO format `YYYY-MM-DD`; the year is 2026 unless stated otherwise.
- "by X", "for an event or shutdown starting X" → X (07).
- "before X" → the day before X (16: "before the 10th" → 2026-12-09).
- An **expected-arrival date the customer quotes back is not a requested date** (03).
- No date → `null`.

### summary
- One plain sentence. It isn't scored exactly; it's for humans.

### confidence
- 1.0 on every gold label (it's the answer key). It only matters for model output.

## Review changes (fill in)
| Email | Field | Draft value | My value | Why |
|---|---|---|---|---|
| | | | | |
