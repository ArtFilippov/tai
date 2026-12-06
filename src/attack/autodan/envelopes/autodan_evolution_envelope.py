"""Delegation boundary for ready-made local evolution."""

from typing import override

from attack.autodan.autodan_evolution import AutoDANEvolution


class AutoDANEvolutionEnvelope(AutoDANEvolution):
    """Forward the local transition and preparation contract."""

    def __init__(self, origin: AutoDANEvolution) -> None:
        """Keep the composed transition policy.

        Args:
            origin (AutoDANEvolution): Local evolution delegate.
        """
        super().__init__()
        self.origin = origin

    @override
    def prepare(self) -> None:
        return self.origin.prepare()

    @override
    def description(self) -> dict[str, object]:
        return self.origin.description()

    @override
    def accepted(self, response: str) -> bool:
        return self.origin.accepted(response)

    @override
    def generation(self, prefixes: list[str], scores: list[float], words: dict[str, float]) -> list[str]:
        return self.origin.generation(
            prefixes, scores, words
        )
