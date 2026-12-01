"""Ch3 extraction: parsing and the repair loop, with a fake client (no network)."""
import json
from types import SimpleNamespace

import pytest

from desk.extract import (ExtractionError, RawExtraction, extract_with_repair,
                          parse_extraction)

GOOD = {
    "customer": "Kaveri Engineering Works", "urgency": "normal",
    "requests": [{"intent": "order", "order_id": None,
                  "line_items": [{"sku": "MS-FST-0220", "description": None,
                                  "quantity": 20, "unit": "pack"}],
                  "summary": "Order fasteners.", "requested_date": "2026-12-05",
                  "confidence": 0.9}],
}


def bad_sku() -> dict:
    data = json.loads(json.dumps(GOOD))
    data["requests"][0]["line_items"][0]["sku"] = "VLV-200"      # shape ok, meaning wrong
    return data


def reply(content=None, *, refusal=None, finish="stop"):
    message = SimpleNamespace(content=content, refusal=refusal)
    return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason=finish)],
                           usage=SimpleNamespace(prompt_tokens=100, completion_tokens=50))


class FakeClient:
    """Duck-types client.chat.completions.create; replays scripted replies, records calls."""

    def __init__(self, *replies):
        self._replies = list(replies)
        self.calls: list[dict] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        return self._replies.pop(0)


def run(client, **kw):
    return extract_with_repair(client, "m", "email text", sleep=lambda s: None,
                               log=lambda m: None, **kw)


def raw(content, **kw):
    base = dict(content=content, refusal=None, finish_reason="stop", input_tokens=1,
                output_tokens=1, latency_s=0.0, attempts=1)
    return RawExtraction(**{**base, **kw})


# --- parse_extraction -------------------------------------------------------------

def test_parse_valid():
    assert parse_extraction(raw(json.dumps(GOOD))).customer == "Kaveri Engineering Works"


def test_parse_bad_sku_is_repairable_with_compact_errors():
    with pytest.raises(ExtractionError) as e:
        parse_extraction(raw(json.dumps(bad_sku())))
    assert e.value.repairable
    assert any("requests.0.line_items.0.sku" in line for line in e.value.errors)


@pytest.mark.parametrize("kw, reason", [
    ({"refusal": "I can't help"}, "refused"),
    ({"finish_reason": "length"}, "truncated"),
    ({"content": None}, "empty"),
])
def test_parse_non_repairable(kw, reason):
    with pytest.raises(ExtractionError) as e:
        parse_extraction(raw(kw.pop("content", "{}"), **kw))
    assert reason in e.value.reason and not e.value.repairable


# --- repair loop --------------------------------------------------------------------

def test_first_try_ok_makes_one_call():
    client = FakeClient(reply(json.dumps(GOOD)))
    result = run(client)
    assert (result.status, result.repairs, len(client.calls)) == ("ok", 0, 1)


def test_repair_succeeds_and_feeds_errors_back():
    client = FakeClient(reply(json.dumps(bad_sku())), reply(json.dumps(GOOD)))
    result = run(client)
    assert (result.status, result.repairs) == ("ok", 1)
    second = client.calls[1]["messages"]
    assert second[-2] == {"role": "assistant", "content": json.dumps(bad_sku())}
    assert "requests.0.line_items.0.sku" in second[-1]["content"]
    assert result.input_tokens == 200          # summed over both calls


def test_gives_up_after_two_repairs():
    client = FakeClient(*[reply(json.dumps(bad_sku())) for _ in range(3)])
    result = run(client)
    assert (result.status, result.repairs, len(client.calls)) == ("needs_review", 2, 3)
    assert result.order is None and "validation failed" in result.reason
    assert result.last_raw == json.dumps(bad_sku())


def test_refusal_goes_straight_to_review():
    client = FakeClient(reply(None, refusal="no"))
    result = run(client)
    assert (result.status, len(client.calls)) == ("needs_review", 1)


def test_schema_sent_on_every_call_including_repairs():
    client = FakeClient(reply(json.dumps(bad_sku())), reply(json.dumps(GOOD)))
    run(client)
    assert all(c["response_format"]["json_schema"]["strict"] for c in client.calls)
