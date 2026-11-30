import pytest

from desk.conversation import Conversation
from desk.sessions import SessionError, load_session, save_session, session_path


def sample() -> Conversation:
    c = Conversation(system_prompt="old prompt")
    c.add_user("My name is Adithya")
    c.add_assistant("Hi Adithya")
    return c


def test_save_then_load_round_trip(tmp_path):
    path = save_session(sample(), "demo", model="m", base=tmp_path)
    assert path == tmp_path / "demo.json"
    loaded = load_session("demo", system_prompt="current prompt", base=tmp_path)
    assert loaded.turns == sample().turns
    assert loaded.system_prompt == "current prompt"     # D8: prompt comes from code


def test_save_leaves_no_temp_files(tmp_path):
    save_session(sample(), "demo", model="m", base=tmp_path)
    assert [p.name for p in tmp_path.iterdir()] == ["demo.json"]


@pytest.mark.parametrize("name", ["../evil", "a/b", "..", "", "x" * 65, "demo.json", "has space"])
def test_unsafe_names_are_rejected(tmp_path, name):
    with pytest.raises(SessionError):
        session_path(name, tmp_path)


def test_rejected_name_writes_nothing(tmp_path):
    with pytest.raises(SessionError):
        save_session(sample(), "../evil", model="m", base=tmp_path / "sessions")
    assert not (tmp_path / "evil.json").exists() and not (tmp_path / "sessions").exists()


def test_missing_session(tmp_path):
    with pytest.raises(SessionError, match="no saved session"):
        load_session("nope", system_prompt="p", base=tmp_path)


def test_corrupt_json(tmp_path):
    (tmp_path / "bad.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(SessionError, match="not valid JSON"):
        load_session("bad", system_prompt="p", base=tmp_path)


def test_wrong_shape(tmp_path):
    (tmp_path / "bad.json").write_text('{"version": 1, "turns": [{"role": "assistant", "content": "hi"}]}',
                                       encoding="utf-8")
    with pytest.raises(SessionError, match="complete user/assistant pairs"):
        load_session("bad", system_prompt="p", base=tmp_path)
