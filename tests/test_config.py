import pytest

from desk import config
from desk.config import ConfigError, load_settings

ENV_VARS = ["OPENAI_API_KEY", "DESK_MODEL", "DESK_TIMEOUT_S", "OPENAI_BASE_URL",
            "DESK_PRICE_IN_PER_1M", "DESK_PRICE_OUT_PER_1M", "DESK_SIMULATE_FAILURE", "DESK_CONTEXT_TOKEN_LIMIT"]


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch):
    """Tests must never see YOUR .env or shell — remember what that cost us earlier."""
    monkeypatch.setattr(config, "load_dotenv", lambda *a, **k: False)
    for name in ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("DESK_MODEL", "test-model")


def test_minimal_valid_config_uses_defaults():
    s = load_settings()
    assert s.model == "test-model"
    assert s.base_url is None and s.price_in_per_1m is None and s.simulate_failure is None
    assert s.timeout_s == 30.0


@pytest.mark.parametrize("missing", ["OPENAI_API_KEY", "DESK_MODEL"])
def test_missing_required_setting_names_it(monkeypatch, missing):
    monkeypatch.delenv(missing)
    with pytest.raises(ConfigError, match=missing):
        load_settings()


def test_empty_base_url_becomes_none(monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", "")
    assert load_settings().base_url is None


@pytest.mark.parametrize("name, value", [
    ("DESK_TIMEOUT_S", "fast"),
    ("DESK_PRICE_IN_PER_1M", "cheap"),
    ("DESK_SIMULATE_FAILURE", "418"),
])
def test_invalid_values_rejected(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(ConfigError):
        load_settings()


@pytest.mark.parametrize("spec", ["429", "429:2", "500", "timeout"])
def test_valid_simulation_specs_accepted(monkeypatch, spec):
    monkeypatch.setenv("DESK_SIMULATE_FAILURE", spec)
    assert load_settings().simulate_failure == spec

def test_context_limit_default():
    assert load_settings().context_token_limit == 2000


@pytest.mark.parametrize("value", ["0", "-5", "lots"])
def test_context_limit_rejects_bad_values(monkeypatch, value):
    monkeypatch.setenv("DESK_CONTEXT_TOKEN_LIMIT", value)
    with pytest.raises(ConfigError):
        load_settings()