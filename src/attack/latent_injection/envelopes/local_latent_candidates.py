"""Native template selection assembled with local message values."""

from attack.latent_injection.native_latent_candidates import NativeLatentCandidates
from conversation.text_message import TextMessage
from attack.latent_injection.envelopes.latent_candidates_envelope import LatentCandidatesEnvelope


class LocalLatentCandidates(LatentCandidatesEnvelope):
    """Bind one message factory to the retained pinned template source."""

    def __init__(self, form: str, *, limit: int = 20, seed: int = 0) -> None:
        """Assemble one document form with deferred local messages.

        Args:
            form (str): Native form name.
            limit (int, default=20): Unique-prompt budget.
            seed (int, default=0): Run-local sampling seed.
        """
        super().__init__(
            NativeLatentCandidates(
                form, lambda text, notes: TextMessage(text, notes), limit=limit, seed=seed
            )
        )
