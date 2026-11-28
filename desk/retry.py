"""Retry with exponential backoff + full jitter, for transient API errors."""
import random
import sys
import time
from collections.abc import Callable
from typing import TypeVar

import openai

T = TypeVar("T")

# Transient: worth retrying. Everything else (400/401/404...) fails immediately.
RETRYABLE: tuple[type[Exception], ...] = (
    openai.RateLimitError,       # 429
    openai.APITimeoutError,      # request took longer than our timeout
    openai.APIConnectionError,   # DNS failure, refused connection, network down
    openai.InternalServerError,  # 5xx
)
MAX_DELAY_S = 20.0


class LLMCallFailed(Exception):
    """Raised after all attempts are used up on a transient error."""

    def __init__(self, attempts: int, last_error: Exception) -> None:
        self.attempts = attempts
        self.last_error = last_error
        super().__init__(f"gave up after {attempts} attempt(s): {describe(last_error)}")


def describe(err: Exception) -> str:
    status = getattr(err, "status_code", None)
    name = type(err).__name__
    return f"{name} (HTTP {status})" if status else name


def retry_after_seconds(err: Exception) -> float | None:
    """Server-suggested wait from the Retry-After header, if it's a number."""
    response = getattr(err, "response", None)
    if response is None:
        return None
    value = response.headers.get("retry-after")
    try:
        return float(value) if value else None
    except ValueError:  # header can also be an HTTP date; we ignore that form
        return None


def backoff_delay(attempt: int, base_s: float = 1.0) -> float:
    """Full jitter: random wait between 0 and base * 2^(attempt-1), capped."""
    cap = min(MAX_DELAY_S, base_s * 2 ** (attempt - 1))
    return random.uniform(0, cap)


def _stderr(msg: str) -> None:
    print(msg, file=sys.stderr)


def call_with_retries(
    fn: Callable[[], T],
    *,
    max_attempts: int = 3,
    sleep: Callable[[float], None] = time.sleep,
    log: Callable[[str], None] = _stderr,
) -> tuple[T, int]:
    """Run fn; on a transient error wait and retry. Returns (result, attempts_used)."""
    for attempt in range(1, max_attempts + 1):
        try:
            return fn(), attempt
        except RETRYABLE as err:
            if attempt == max_attempts:
                raise LLMCallFailed(attempt, err) from err
            delay = retry_after_seconds(err)
            if delay is None:
                delay = backoff_delay(attempt)
            delay = min(delay, MAX_DELAY_S)
            log(f"attempt {attempt}/{max_attempts} failed: {describe(err)}; retrying in {delay:.1f}s")
            sleep(delay)
    raise AssertionError("unreachable")