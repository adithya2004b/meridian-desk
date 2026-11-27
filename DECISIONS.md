# Decisions

## D1 — Provider: OpenAI (Ch1)
Already have a key. Model name comes from env (DESK_MODEL), never hard-coded.

## D2 — Chat Completions API, not Responses API (Ch1–7)
Responses API can store conversation state server-side, which would hide history management (the point of Ch2). Chat Completions format is also supported by many other providers → portable.

## D3 — SDK retries disabled (max_retries=0) (Ch1)
We implement our own retry/backoff. Leaving the SDK's on would multiply attempts and make our logs inaccurate.