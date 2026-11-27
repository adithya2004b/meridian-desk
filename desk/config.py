"""Settings loaded from environment variables (and .env)."""
import os
from dataclasses import dataclass

from dotenv import load_dotenv


class ConfigError(Exception):
    """Raised when required configuration is missing or invalid."""


@dataclass(frozen=True)
class Settings:
    api_key: str
    model: str
    timeout_s: float
    base_url: str | None
    price_in_per_1m: float | None      
    price_out_per_1m: float | None     

def _optional_float(name: str) -> float | None:
    value = os.getenv(name)

    if value is None or value.strip() == "":
        return None

    try:
        return float(value)
    except ValueError as exc:
        raise ConfigError(f"{name} must be a number") from exc

def load_settings() -> Settings:
    load_dotenv()  # reads .env if present; real env vars take precedence
    api_key = os.getenv("OPENAI_API_KEY")
    model = os.getenv("DESK_MODEL")
    if not api_key:
        raise ConfigError("OPENAI_API_KEY is not set (copy .env.example to .env)")
    if not model:
        raise ConfigError("DESK_MODEL is not set (see .env.example)")
    try:
        timeout_s = float(os.getenv("DESK_TIMEOUT_S", "30"))
    except ValueError as exc:
        raise ConfigError("DESK_TIMEOUT_S must be a number") from exc
    return Settings(api_key=api_key, model=model, timeout_s=timeout_s, base_url=os.getenv("OPENAI_BASE_URL") or None, price_in_per_1m=_optional_float("DESK_PRICE_IN_PER_1M"),
        price_out_per_1m=_optional_float("DESK_PRICE_OUT_PER_1M"))