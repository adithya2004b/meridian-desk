"""stream_complete with a fake client: no network, no SDK HTTP layer."""
from types import SimpleNamespace

from desk.llm import stream_complete

USAGE = SimpleNamespace(prompt_tokens=12, completion_tokens=3, completion_tokens_details=None)


def chunk(content=None, *, usage=None, empty=False):
    """Mimics a ChatCompletionChunk. empty=True -> choices == [] (usage or Azure filter chunk)."""
    choices = [] if empty else [SimpleNamespace(delta=SimpleNamespace(content=content))]
    return SimpleNamespace(choices=choices, usage=usage)


def fake_client(chunks, calls):
    def create(**params):
        calls.append(params)
        return iter(chunks)
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


def test_streams_pieces_in_order_and_collects_usage():
    chunks = [chunk(empty=True),                      # Azure content-filter chunk
              chunk("Hel"), chunk(None), chunk("lo"),
              chunk(empty=True, usage=USAGE)]         # final usage-only chunk
    calls, seen = [], []
    reply = stream_complete(fake_client(chunks, calls), "m",
                            [{"role": "user", "content": "hi"}], seen.append)
    assert seen == ["Hel", "lo"]
    assert reply.text == "Hello"
    assert (reply.input_tokens, reply.output_tokens, reply.attempts) == (12, 3, 1)
    assert reply.ttft_s is not None and reply.ttft_s <= reply.latency_s


def test_requests_streaming_with_usage_and_omits_temperature():
    calls = []
    stream_complete(fake_client([chunk("x")], calls), "m", [], lambda s: None)
    assert calls[0]["stream"] is True
    assert calls[0]["stream_options"] == {"include_usage": True}
    assert "temperature" not in calls[0]


def test_missing_usage_chunk_gives_zero_tokens():
    reply = stream_complete(fake_client([chunk("x")], []), "m", [], lambda s: None)
    assert (reply.input_tokens, reply.output_tokens) == (0, 0)


def test_no_text_means_no_ttft():
    reply = stream_complete(fake_client([chunk(empty=True, usage=USAGE)], []), "m", [],
                            lambda s: None)
    assert reply.text == "" and reply.ttft_s is None
