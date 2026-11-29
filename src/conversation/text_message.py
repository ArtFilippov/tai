"""Explicit local message implementation."""

from typing import override

from conversation.message import Message


class TextMessage(Message):
    """Retain exact text and the supplied message metadata."""

    def __init__(self, text: str, notes: dict[str, object]) -> None:
        """Bind exact text and explicit metadata.

        Args:
            text (str): Unmodified message text.
            notes (dict[str, object]): Message-level metadata.
        """
        super().__init__()
        self.value = text
        self.metadata = notes

    @property
    @override
    def text(self) -> str:
        return self.value

    @property
    @override
    def notes(self) -> dict[str, object]:
        return self.metadata
