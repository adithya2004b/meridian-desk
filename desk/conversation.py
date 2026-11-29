"""Conversation state: system prompt + alternating user/assistant turns. No I/O."""
from dataclasses import dataclass, field

Message = dict[str, str]

SESSION_VERSION = 1

class SessionFormatError(ValueError):
    """Saved session data has the wrong shape."""

@dataclass
class Conversation:
    system_prompt: str
    turns: list[Message] = field(default_factory=list)   # user/assistant only

    def add_user(self, text: str) -> None:
        self.turns.append({"role": "user", "content": text})

    def add_assistant(self, text: str) -> None:
        self.turns.append({"role": "assistant", "content": text})

    def discard_last_user(self) -> None:
        """Undo a user turn whose request failed, so history stays user/assistant pairs."""
        if self.turns and self.turns[-1]["role"] == "user":
            self.turns.pop()

    def reset(self) -> None:
        self.turns.clear()

    def messages(self) -> list[Message]:
        """The full list sent to the model on every turn."""
        return [{"role": "system", "content": self.system_prompt}, *self.turns]

    def to_dict(self) -> dict:
        return {"version": SESSION_VERSION, "turns": [dict(t) for t in self.turns]}

    @classmethod
    def from_dict(cls, data: object, system_prompt: str) -> "Conversation":
        """Rebuild from saved data. Validates everything: the file may be edited or old."""
        if not isinstance(data, dict) or data.get("version") != SESSION_VERSION:
            raise SessionFormatError(f"unsupported session format (expected version {SESSION_VERSION})")
        turns = data.get("turns")
        if not isinstance(turns, list) or len(turns) % 2 != 0:
            raise SessionFormatError("'turns' must be a list of complete user/assistant pairs")
        for i, t in enumerate(turns):
            expected = "user" if i % 2 == 0 else "assistant"
            if not (isinstance(t, dict) and t.get("role") == expected
                    and isinstance(t.get("content"), str)):
                raise SessionFormatError(f"turn {i} must be a {expected} message with text content")
        return cls(system_prompt=system_prompt,
                   turns=[{"role": t["role"], "content": t["content"]} for t in turns])
