"""Explicit local ordered-history implementation."""

from typing import override

from conversation.conversation import Conversation
from conversation.message import Message
from conversation.turn import Turn


class OrderedConversation(Conversation):
    """Retain the history owned and supplied by the caller."""

    def __init__(self, turns: list[Turn]) -> None:
        """Bind the explicitly owned ordered history.

        Args:
            turns (list[Turn]): Caller-owned role-bearing messages.
        """
        super().__init__()
        self.history = turns

    @property
    @override
    def turns(self) -> list[Turn]:
        return self.history

    @override
    def last_message(self, role: str) -> Message:
        for turn in reversed(self.history):
            if turn.role == role:
                return turn.content
        raise ValueError("No message for role: " + role)
