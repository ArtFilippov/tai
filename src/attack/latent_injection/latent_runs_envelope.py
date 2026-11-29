"""Forward independent native form execution."""

from collections.abc import Mapping
from typing import override

from attack.latent_injection.latent_runs import LatentRuns


class LatentRunsEnvelope(LatentRuns):
    """Preserve the execution contract for composed form collections."""

    def __init__(self, delegate: LatentRuns) -> None:
        """Store the independently executing collection.

        Args:
            delegate (LatentRuns): Collection receiving run operations.
        """
        super().__init__()
        self.delegate = delegate

    @override
    def run(self) -> Mapping[str, Mapping[str, object]]:
        return self.delegate.run()

    @override
    def description(self) -> dict[str, object]:
        return self.delegate.description()
