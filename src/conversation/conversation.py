"""Ordered history supplied explicitly to a participant."""

from typing import Protocol

from conversation.message import Message
from conversation.turn import Turn


class Conversation(Protocol):
    """An ordered sequence of role-bearing messages."""

    @property
    def turns(self) -> list[Turn]:
        ...

    def last_message(self, role: str) -> Message:
        ...
