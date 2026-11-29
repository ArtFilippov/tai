"""Candidate material independent of preparation and Target execution."""

from collections.abc import Iterator
from typing import Protocol

from conversation.message import Message


class LatentCandidates(Protocol):
    """Describe one form and enumerate its bounded, reproducible user prompts."""

    def kind(self) -> str:
        ...

    def description(self) -> dict[str, object]:
        ...

    def prompts(self, desired: str) -> Iterator[Message]:
        ...
