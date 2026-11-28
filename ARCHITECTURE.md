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
