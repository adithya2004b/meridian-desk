# Desk — Meridian Supply Co. customer-ops assistant

Learning project: *Agentic AI Engineering — 15 Progressive Coding Challenges*.
Desk grows from a single LLM call (Ch01) to a production agent service (Ch15).

**Current stage: Ch01 — one call.** Single question → single answer, with token,
latency and cost accounting, and retries for transient failures.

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

Shell variables override `.env`.

## Usage
```bash
desk ask "What does Meridian sell?"
desk ask --model <deployment> "..."
desk ask --temperature 1 "..."     # some models only accept 1
```

## Exit codes
| Code | Meaning |
|---|---|
| 0 | success |
| 2 | configuration error |
| 3 | transient failure persisted after 3 attempts |
| 4 | request rejected (400/401/404), not retried |

## Tests
```bash
pytest -q        # no network, no API cost
```

## Project docs
`ARCHITECTURE.md` · `DECISIONS.md` · `NOTES.md` (experiments and Break It) · `ACTIVITY_LOG.md`
