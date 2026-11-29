"""Explicit local turn implementation."""

from typing import override

from conversation.message import Message
from conversation.turn import Turn


class RoleTurn(Turn):
    """Associate a role with the supplied local message."""

    def __init__(self, role: str, content: Message) -> None:
        """Bind the role and message without changing either value.

        Args:
            role (str): Participant role.
            content (Message): Local text and notes.
        """
        super().__init__()
        self.speaker = role
        self.message = content

    @property
    @override
    def role(self) -> str:
        return self.speaker

    @property
    @override
    def content(self) -> Message:
        return self.message
