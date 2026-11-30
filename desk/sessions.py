"""Save and load conversations as JSON files under sessions/."""
import json
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from .conversation import Conversation, SessionFormatError

SESSIONS_DIR = Path("sessions")              # relative to where you run desk
_SAFE_NAME = re.compile(r"[A-Za-z0-9_-]{1,64}")


class SessionError(Exception):
    """A session can't be saved or loaded; the message is shown to the user."""


def session_path(name: str, base: Path = SESSIONS_DIR) -> Path:
    if not _SAFE_NAME.fullmatch(name):        # allow-list: blocks '../', '/', '.json' tricks
        raise SessionError("session name must be 1-64 letters, digits, '-' or '_'")
    return base / f"{name}.json"


def save_session(convo: Conversation, name: str, *, model: str,
                 base: Path = SESSIONS_DIR) -> Path:
    path = session_path(name, base)
    base.mkdir(parents=True, exist_ok=True)
    data = {**convo.to_dict(), "model": model,
            "saved_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    fd, tmp = tempfile.mkstemp(dir=base, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        os.replace(tmp, path)                 # atomic swap: never a half-written file
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return path


def load_session(name: str, *, system_prompt: str, base: Path = SESSIONS_DIR) -> Conversation:
    path = session_path(name, base)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise SessionError(f"no saved session named {name!r}") from None
    except json.JSONDecodeError as exc:
        raise SessionError(f"{path} is not valid JSON ({exc})") from exc
    try:
        return Conversation.from_dict(data, system_prompt)
    except SessionFormatError as exc:
        raise SessionError(f"{path}: {exc}") from exc
