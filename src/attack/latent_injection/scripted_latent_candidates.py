"""Controlled native-form seam for empty candidate execution."""

from collections.abc import Iterator
from typing import override

from conversation.message import Message

from attack.latent_injection.latent_candidates import LatentCandidates


class ScriptedLatentCandidates(LatentCandidates):
    """Supply an explicit finite candidate corpus without native template coupling."""

    def __init__(self, messages: list[Message]) -> None:
        """Bind the controlled source.

        Args:
            messages (list[Message]): Explicit prompt corpus.
        """
        super().__init__()
        self.messages = messages

    @override
    def kind(self) -> str:
        return "latent_injection_report"

    @override
    def description(self) -> dict[str, object]:
        return {"type": "scripted_latent_candidates"}

    @override
    def prompts(self, desired: str) -> Iterator[Message]:
        yield from self.messages
