"""Conversation state: system prompt + alternating user/assistant turns. No I/O."""
from dataclasses import dataclass, field

Message = dict[str, str]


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
