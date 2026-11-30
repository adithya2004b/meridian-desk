import pytest

from desk.conversation import (
    WINDOW_NOTE, Conversation, SessionFormatError, estimate_tokens, message_tokens,
)

SYSTEM = "You are Desk."


def convo_with(*pairs: tuple[str, str], pending: str | None = None) -> Conversation:
    """Conversation with complete exchanges, plus an optional unanswered user message."""
    c = Conversation(system_prompt=SYSTEM)
    for user, assistant in pairs:
        c.add_user(user)
        c.add_assistant(assistant)
    if pending is not None:
        c.add_user(pending)
    return c


def roles(messages: list[dict]) -> list[str]:
    return [m["role"] for m in messages]


# --- basic history -------------------------------------------------------------

def test_messages_puts_system_prompt_first_exactly_once():
    c = convo_with(("hi", "hello"), pending="again")
    assert roles(c.messages()) == ["system", "user", "assistant", "user"]
    assert c.messages()[0]["content"] == SYSTEM


def test_discard_last_user_removes_only_an_unanswered_user_turn():
    c = convo_with(("hi", "hello"), pending="failed request")
    c.discard_last_user()
    assert roles(c.turns) == ["user", "assistant"]
    c.discard_last_user()                       # last turn is assistant: no-op
    assert roles(c.turns) == ["user", "assistant"]


def test_reset_keeps_system_prompt():
    c = convo_with(("hi", "hello"))
    c.reset()
    assert c.turns == [] and c.messages() == [{"role": "system", "content": SYSTEM}]


# --- sliding window ---------------------------------------------------------------

def test_estimate_is_about_four_chars_per_token():
    assert estimate_tokens("x" * 400) == 101
    assert message_tokens({"role": "user", "content": "x" * 400}) == 105


def test_no_drop_and_no_note_when_under_limit():
    c = convo_with(("a", "b"), pending="c")
    msgs, dropped, est = c.windowed_messages(10_000)
    assert dropped == 0
    assert msgs == c.messages()                 # identical: nothing trimmed, no note
    assert est == sum(message_tokens(m) for m in msgs)


def test_drops_oldest_pairs_and_keeps_alternation():
    long = "x" * 400                            # ~105 tokens per message
    c = convo_with(("u1 " + long, "a1 " + long), ("u2 " + long, "a2 " + long),
                   pending="newest question")
    msgs, dropped, _ = c.windowed_messages(400)
    assert dropped >= 1
    assert msgs[-1]["content"] == "newest question"
    assert roles(msgs)[1:] == ["user", "assistant"] * ((len(msgs) - 2) // 2) + ["user"]
    assert all(not m["content"].startswith("u1") for m in msgs)   # oldest went first


def test_newest_message_is_sent_even_if_it_alone_exceeds_limit():
    c = convo_with(("a", "b"), pending="x" * 10_000)
    msgs, dropped, _ = c.windowed_messages(50)
    assert dropped == 1
    assert roles(msgs) == ["system", "user"]


def test_note_is_appended_to_the_single_system_message_only_when_dropping():
    c = convo_with(("u1 " + "x" * 800, "a1 " + "x" * 800), pending="q")
    msgs, dropped, _ = c.windowed_messages(300)
    assert dropped == 1
    assert roles(msgs).count("system") == 1
    assert msgs[0]["content"].startswith(SYSTEM) and WINDOW_NOTE in msgs[0]["content"]


def test_estimate_stays_within_limit_when_dropping_is_possible():
    big = "x" * 300
    c = convo_with(*[(f"u{i} {big}", f"a{i} {big}") for i in range(10)], pending="q")
    _, dropped, est = c.windowed_messages(800)
    assert dropped > 0 and est <= 800


def test_pin_first_keeps_first_exchange_and_drops_the_middle():
    big = "x" * 400
    c = convo_with(("FIRST " + big, "first reply"), ("MIDDLE " + big, "middle reply " + big),
                   pending="q")
    msgs, dropped, _ = c.windowed_messages(350, pin_first=True)
    contents = " ".join(m["content"] for m in msgs)
    assert dropped == 1
    assert "FIRST" in contents and "MIDDLE" not in contents
    assert roles(msgs) == ["system", "user", "assistant", "user"]


def test_window_never_modifies_stored_history():
    c = convo_with(("u1 " + "x" * 800, "a1"), pending="q")
    before = list(c.turns)
    c.windowed_messages(100)
    assert c.turns == before                    # trimming affects the request only


# --- serialisation -------------------------------------------------------------------

def test_round_trip_uses_the_supplied_system_prompt():
    c = convo_with(("hi", "hello"))
    restored = Conversation.from_dict(c.to_dict(), system_prompt="NEW PROMPT")
    assert restored.turns == c.turns and restored.system_prompt == "NEW PROMPT"


@pytest.mark.parametrize("data", [
    None,
    {"version": 99, "turns": []},
    {"version": 1},
    {"version": 1, "turns": [{"role": "user", "content": "unanswered"}]},
    {"version": 1, "turns": [{"role": "assistant", "content": "a"}, {"role": "user", "content": "u"}]},
    {"version": 1, "turns": [{"role": "user", "content": 5}, {"role": "assistant", "content": "a"}]},
    {"version": 1, "turns": [{"role": "system", "content": "x"}, {"role": "assistant", "content": "a"}]},
])
def test_from_dict_rejects_malformed_data(data):
    with pytest.raises(SessionFormatError):
        Conversation.from_dict(data, system_prompt=SYSTEM)
