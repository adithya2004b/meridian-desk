"""Shared fixtures. pytest auto-loads this file."""
import pytest
from openai import DefaultHttpxClient, OpenAI

from desk.faults import FaultInjectingTransport, parse_spec


@pytest.fixture
def fault_client():
    """Real OpenAI client whose transport always fails. Never touches the network.

    Only use permanent specs ('429', '500', 'timeout'). A ':N' spec would pass
    through to the real network after N failures.
    """
    def make(spec: str) -> OpenAI:
        kind, failures = parse_spec(spec)
        return OpenAI(
            api_key="test-key",
            base_url="http://test.invalid/v1/",
            max_retries=0,
            http_client=DefaultHttpxClient(transport=FaultInjectingTransport(kind, failures)),
        )
    return make