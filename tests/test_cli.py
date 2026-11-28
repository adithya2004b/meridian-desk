import openai
import pytest

from desk import cli, config


def test_config_error_exits_with_code_2(monkeypatch, capsys):
    monkeypatch.setattr(config, "load_dotenv", lambda *a, **k: False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert cli.main(["ask", "hi"]) == 2
    assert "config error" in capsys.readouterr().err


def test_timeout_gets_timeout_hint_not_connection_hint(fault_client):
    client = fault_client("timeout")
    with pytest.raises(openai.APITimeoutError) as exc_info:
        client.chat.completions.create(model="m", messages=[{"role": "user", "content": "hi"}])
    err = exc_info.value
    assert isinstance(err, openai.APIConnectionError)   # the subclass trap is real
    assert "timed out" in cli.failure_hint(err)