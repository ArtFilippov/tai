"""Construction contract for candidate sources without a Chat."""

from typing import Protocol

from conversation.message import Message


class MessageFactory(Protocol):
    """Create local text values with explicit metadata."""

    def __call__(self, text: str, notes: dict[str, object]) -> Message:
        ...
