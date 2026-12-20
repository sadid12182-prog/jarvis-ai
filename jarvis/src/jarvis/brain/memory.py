"""Small in-memory conversation history used by the local brain."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ConversationMemory:
    """Maintain a system message plus a bounded number of recent messages."""

    system_prompt: str
    max_messages: int = 12
    messages: list[dict[str, str]] = field(init=False)

    def __post_init__(self) -> None:
        self.messages = [{"role": "system", "content": self.system_prompt}]

    def add_user(self, content: str) -> None:
        self.messages.append({"role": "user", "content": content})
        self._trim()

    def add_assistant(self, content: str) -> None:
        self.messages.append({"role": "assistant", "content": content})
        self._trim()

    def remove_pending_user(self) -> None:
        if self.messages and self.messages[-1]["role"] == "user":
            self.messages.pop()

    def as_messages(self) -> list[dict[str, str]]:
        # Return a new list so a request cannot mutate internal history.
        return [self.messages[0], *self.messages[1:]]

    def _trim(self) -> None:
        if self.max_messages < 2:
            self.max_messages = 2
        if len(self.messages) > self.max_messages + 1:
            self.messages = [self.messages[0], *self.messages[-self.max_messages :]]
