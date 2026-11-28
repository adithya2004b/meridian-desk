from types import SimpleNamespace

import openai
import pytest

from desk import retry
from desk.retry import LLMCallFailed, backoff_delay, call_with_retries, retry_after_seconds


class Transient(Exception):
    """Fake transient error, so loop logic is tested independently of the SDK."""


@pytest.fixture
def transient_is_retryable(monkeypatch):
    # The except clause reads retry.RETRYABLE at runtime, so patching it works.
    monkeypatch.setattr(retry, "RETRYABLE", (Transient,))


def quiet(_msg: str) -> None:
    pass


def scripted(*outcomes):
    """fn that raises or returns each outcome in turn; also counts calls."""
    it = iter(outcomes)
    calls = []

    def fn():
        calls.append(1)
        outcome = next(it)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome
    return fn, calls


def test_success_first_try_never_sleeps():
    sleeps = []
    assert call_with_retries(lambda: "ok", sleep=sleeps.append, log=quiet) == ("ok", 1)
    assert sleeps == []


def test_recovers_after_two_transient_failures(transient_is_retryable):
    fn, calls = scripted(Transient(), Transient(), "ok")
    sleeps = []
    assert call_with_retries(fn, sleep=sleeps.append, log=quiet) == ("ok", 3)
    assert len(calls) == 3 and len(sleeps) == 2


def test_gives_up_after_max_attempts(transient_is_retryable):
    fn, calls = scripted(Transient(), Transient(), Transient())
    with pytest.raises(LLMCallFailed) as exc_info:
        call_with_retries(fn, max_attempts=3, sleep=lambda s: None, log=quiet)
    assert len(calls) == 3
    assert exc_info.value.attempts == 3
    assert isinstance(exc_info.value.last_error, Transient)


def test_non_retryable_error_fails_immediately():
    fn, calls = scripted(ValueError("bad request"))
    with pytest.raises(ValueError):
        call_with_retries(fn, sleep=lambda s: None, log=quiet)
    assert len(calls) == 1


def test_auth_errors_are_not_classified_as_retryable():
    assert not any(issubclass(openai.AuthenticationError, t) for t in retry.RETRYABLE)


@pytest.mark.parametrize("attempt", [1, 2, 3, 4, 5, 6])
def test_backoff_stays_within_jittered_cap(attempt):
    cap = min(retry.MAX_DELAY_S, 2 ** (attempt - 1))
    for _ in range(200):          # random, so sample many times
        assert 0 <= backoff_delay(attempt) <= cap


@pytest.mark.parametrize("headers, expected", [
    ({"retry-after": "3"}, 3.0),
    ({"retry-after": "Wed, 21 Oct 2026 07:28:00 GMT"}, None),   # date form: ignored
    ({}, None),
])
def test_retry_after_parsing(headers, expected):
    err = SimpleNamespace(response=SimpleNamespace(headers=headers))   # duck-typed fake
    assert retry_after_seconds(err) == expected


def test_retry_after_when_error_has_no_response():
    assert retry_after_seconds(ValueError("x")) is None


# --- contract test: real SDK + fault transport ---
def test_real_sdk_429_is_retried_using_retry_after(fault_client):
    client = fault_client("429")
    sleeps = []
    with pytest.raises(LLMCallFailed) as exc_info:
        call_with_retries(
            lambda: client.chat.completions.create(
                model="m", messages=[{"role": "user", "content": "hi"}]),
            sleep=sleeps.append, log=quiet,
        )
    assert isinstance(exc_info.value.last_error, openai.RateLimitError)
    assert sleeps == [2.0, 2.0]      # Retry-After honoured, not random backoff