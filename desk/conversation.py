"""Conversation state: system prompt + alternating user/assistant turns. No I/O."""
from dataclasses import dataclass, field

Message = dict[str, str]

SESSION_VERSION = 1
MESSAGE_OVERHEAD_TOKENS = 4      # role markers / separators per message (approximate)

WINDOW_NOTE = (
    "Note: older parts of this conversation were removed to save space. If the user "
    "refers to something you cannot see, say it may have been in an earlier message you "
    "no longer have. Do not claim they never said it, and do not treat your own earlier "
    "statements as mistakes just because the user message behind them is missing."
)

def estimate_tokens(text: str) -> int:
    """~4 characters per token for English. Approximate, checked against real usage."""
    return len(text) // 4 + 1


def message_tokens(m: Message) -> int:
    return estimate_tokens(m["content"]) + MESSAGE_OVERHEAD_TOKENS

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

    def windowed_messages(self, limit: int, *, pin_first: bool = False) -> tuple[list[Message], int, int]:
        """Messages to send within ~limit tokens.

        Drops the oldest complete user/assistant pairs. Never drops the system prompt
        or the newest user message; with pin_first, never drops the first exchange.
        Returns (messages, exchanges_dropped, estimated_tokens).
        """
        system = {"role": "system", "content": self.system_prompt}
        pinned = self.turns[:2] if pin_first and len(self.turns) > 2 else []
        rest = self.turns[len(pinned):]
        note_tokens = estimate_tokens(WINDOW_NOTE) + 1  
        fixed = (message_tokens(system) + note_tokens + sum(message_tokens(m) for m in pinned))

        dropped = 0
        while len(rest) > 1 and fixed + sum(message_tokens(m) for m in rest) > limit:
            rest = rest[2:]              # oldest user+assistant pair
            dropped += 1
        if dropped:
            system = {"role": "system", "content": f"{self.system_prompt}\n\n{WINDOW_NOTE}"}
        messages = [system, *pinned, *rest]
        return messages, dropped, sum(message_tokens(m) for m in messages)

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
