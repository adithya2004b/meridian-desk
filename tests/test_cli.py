import openai
import pytest
import argparse
from desk import cli, config

@pytest.mark.parametrize("value, ok", [("0", True), ("1.5", True), ("2", True),
                                       ("-0.1", False), ("2.1", False)])
def test_temperature_range(value, ok):
    if ok:
        assert cli.temperature_arg(value) == float(value)
    else:
        with pytest.raises(argparse.ArgumentTypeError):
            cli.temperature_arg(value)
            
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