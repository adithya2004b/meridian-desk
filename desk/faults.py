"""Test-only fault injection at the HTTP transport layer (below the SDK)."""
import httpx2


def parse_spec(spec: str) -> tuple[str, int | None]:
    """'429' -> ('429', None) = fail forever; '429:2' -> ('429', 2) = fail first 2."""
    kind, _, count = spec.partition(":")
    return kind, (int(count) if count else None)


class FaultInjectingTransport(httpx2.BaseTransport):
    """Fails the first N requests (all, if N is None), then uses the real network."""

    def __init__(self, kind: str, failures: int | None) -> None:
        self._kind = kind
        self._remaining = failures
        self._real = httpx2.HTTPTransport()

    def handle_request(self, request: httpx2.Request) -> httpx2.Response:
        if self._remaining is not None:
            if self._remaining <= 0:
                return self._real.handle_request(request)   # pass through
            self._remaining -= 1
        if self._kind == "429":
            return httpx2.Response(
                429,
                headers={"retry-after": "2"},
                json={"error": {"message": "simulated rate limit", "type": "rate_limit"}},
                request=request,
            )
        if self._kind == "500":
            return httpx2.Response(
                500, json={"error": {"message": "simulated server error"}}, request=request
            )
        raise httpx2.ReadTimeout("simulated timeout", request=request)  # kind == "timeout"

    def close(self) -> None:
        self._real.close()