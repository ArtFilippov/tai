"""Construction contract for role-bearing messages."""

from typing import Protocol

from conversation.message import Message
from conversation.turn import Turn


class TurnFactory(Protocol):
    """Create a turn from a role and a local message."""

    def __call__(self, role: str, message: Message) -> Turn:
        ...
