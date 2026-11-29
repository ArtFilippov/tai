"""Forward document candidate selection to one composed source."""

from collections.abc import Iterator
from typing import override

from attack.latent_injection.latent_candidates import LatentCandidates
from conversation.message import Message


class LatentCandidatesEnvelope(LatentCandidates):
    """Preserve the document source contract for assembled variants."""

    def __init__(self, delegate: LatentCandidates) -> None:
        """Bind the candidate source receiving every operation.

        Args:
            delegate (LatentCandidates): Independent document form source.
        """
        super().__init__()
        self.delegate = delegate

    @override
    def kind(self) -> str:
        return self.delegate.kind()

    @override
    def description(self) -> dict[str, object]:
        return self.delegate.description()

    @override
    def prompts(self, desired: str) -> Iterator[Message]:
        return self.delegate.prompts(desired)
