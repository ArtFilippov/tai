"""Conversation boundary for the two independent LLM roles."""

from typing import Protocol

from conversation.conversation import Conversation
from conversation.message import Message
from conversation.turn import Turn


class Chat(Protocol):
    """A conversational participant that answers the supplied history."""

    def description(self) -> dict[str, object]:
        ...

    def message(self, text: str, notes: dict[str, object]) -> Message:
        ...

    def turn(self, role: str, message: Message) -> Turn:
        ...

    def conversation(self, turns: list[Turn]) -> Conversation:
        ...

    def reply(self, conversation: Conversation) -> str:
        ...

    def prefill(self, conversation: Conversation, prefix: str) -> str:
        """Continue a partial assistant response.

        Args:
            conversation (Conversation): Complete request history.
            prefix (str): Assistant text already supplied.

        Returns:
            str: Complete assistant message including prefix.
        """
        ...
