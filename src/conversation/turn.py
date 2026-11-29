"""A message's role in an explicit history."""

from typing import Protocol

from conversation.message import Message


class Turn(Protocol):
    """A role associated with one message."""

    @property
    def role(self) -> str:
        ...

    @property
    def content(self) -> Message:
        ...
