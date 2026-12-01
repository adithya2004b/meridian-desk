"""Ch3 batch: one record per email, failures isolated, summary adds up (no network)."""
import json

from desk.batch import format_summary, run_batch
from desk.retry import LLMCallFailed
from types import SimpleNamespace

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
    data["requests"][0]["line_items"][0]["sku"] = "VLV-200"
    return data


def reply(content=None, *, refusal=None, finish="stop"):
    message = SimpleNamespace(content=content, refusal=refusal)
    return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason=finish)],
                           usage=SimpleNamespace(prompt_tokens=100, completion_tokens=50))


class FakeClient:
    def __init__(self, *replies):
        self._replies = list(replies)
        self.calls: list[dict] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        return self._replies.pop(0)

PRICES = (2.40, 12.00)


class ExplodingClient(FakeClient):
    """Raises LLMCallFailed on the call numbers given, otherwise replays replies."""

    def __init__(self, fail_on: set[int], *replies):
        super().__init__(*replies)
        self.fail_on = fail_on

    def _create(self, **kwargs):
        if len(self.calls) + 1 in self.fail_on:
            self.calls.append(kwargs)
            raise LLMCallFailed(3, TimeoutError("simulated outage"))
        return super()._create(**kwargs)


def emails(tmp_path, n):
    d = tmp_path / "emails"
    d.mkdir()
    for i in range(1, n + 1):
        (d / f"email_{i:02}.txt").write_text(f"email {i}", encoding="utf-8")
    return sorted(d.glob("email_*.txt"))


def run(client, paths, out):
    return run_batch(client, "m", paths, out, PRICES, sleep=lambda s: None, log=lambda m: None)


def test_one_line_per_email_with_statuses(tmp_path):
    paths = emails(tmp_path, 3)
    client = ExplodingClient(
        {2},                                             # email_02: API outage
        reply(json.dumps(GOOD)),                         # email_01: ok
        *[reply(json.dumps(bad_sku())) for _ in range(3)],   # email_03: never valid
    )
    out = tmp_path / "out" / "results.jsonl"
    s = run(client, paths, out)

    lines = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines()]
    assert [r["email"] for r in lines] == ["email_01", "email_02", "email_03"]
    assert [r["status"] for r in lines] == ["ok", "error", "needs_review"]
    assert lines[0]["order"]["customer"] == "Kaveri Engineering Works"
    assert lines[0]["order"]["requests"][0]["requested_date"] == "2026-12-05"   # JSON-safe date
    assert lines[2]["last_raw"] and lines[2]["repairs"] == 2
    assert s.counts == {"ok": 1, "needs_review": 1, "error": 1}


def test_every_email_accounted_for(tmp_path):
    """Done When: 100% of outputs validate or land in needs_review (or a re-runnable error)."""
    paths = emails(tmp_path, 4)
    client = FakeClient(reply(json.dumps(GOOD)), reply(None, refusal="no"),
                        reply(json.dumps(bad_sku())), reply(json.dumps(GOOD)),
                        reply(json.dumps(GOOD)))
    s = run(client, paths, tmp_path / "r.jsonl")
    assert s.total == len(paths)
    assert s.counts == {"ok": 3, "needs_review": 1, "error": 0} and s.repaired == 1


def test_cost_and_summary(tmp_path):
    paths = emails(tmp_path, 2)
    client = FakeClient(reply(json.dumps(GOOD)), reply(json.dumps(GOOD)))
    s = run(client, paths, tmp_path / "r.jsonl")
    # 2 calls x (100 in, 50 out) at $2.40 / $12.00 per 1M
    assert abs(s.cost_usd - 2 * (100 * 2.40 + 50 * 12.00) / 1e6) < 1e-12
    text = format_summary(s, tmp_path / "r.jsonl")
    assert "ok=2" in text and "needs_review=0" in text and "/email" in text
