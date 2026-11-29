"""Controlled access to explicitly supplied scripted histories."""

from typing import Protocol

from conversation.conversation import Conversation
from target.chat import Chat


class ScriptedHistory(Chat, Protocol):
    """A participant whose supplied histories can be inspected in order."""

    def transcript(self, index: int) -> Conversation:
        ...

    @property
    def histories(self) -> list[Conversation]:
        ...

    @property
    def prefixes(self) -> list[str]:
        ...
