"""Text and metadata shared by conversational participants."""

from typing import Protocol


class Message(Protocol):
    """A text value with message-level notes."""

    @property
    def text(self) -> str:
        ...

    @property
    def notes(self) -> dict[str, object]:
        ...
