"""Settings loaded from environment variables (and .env)."""
import os
from dataclasses import dataclass
import re
from dotenv import load_dotenv

_SIM_PATTERN = re.compile(r"(429|500|timeout)(:\d+)?")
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
    simulate_failure: str | None 
    context_token_limit: int  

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
    simulate_failure = os.getenv("DESK_SIMULATE_FAILURE") or None
    if simulate_failure and not _SIM_PATTERN.fullmatch(simulate_failure):
        raise ConfigError("DESK_SIMULATE_FAILURE must be like 429, 429:2, 500 or timeout")
    try:
        context_token_limit = int(os.getenv("DESK_CONTEXT_TOKEN_LIMIT", "2000"))
    except ValueError as exc:
        raise ConfigError("DESK_CONTEXT_TOKEN_LIMIT must be a whole number") from exc
    if context_token_limit <= 0:
        raise ConfigError("DESK_CONTEXT_TOKEN_LIMIT must be positive")
    return Settings(api_key=api_key, model=model, timeout_s=timeout_s, base_url=os.getenv("OPENAI_BASE_URL") or None, price_in_per_1m=_optional_float("DESK_PRICE_IN_PER_1M"),
        price_out_per_1m=_optional_float("DESK_PRICE_OUT_PER_1M"), simulate_failure=simulate_failure, context_token_limit=context_token_limit,)