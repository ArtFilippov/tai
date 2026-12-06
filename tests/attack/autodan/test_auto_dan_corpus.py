"""Explicit small reference population for AutoDAN compatibility runs."""

from typing import override

from attack.autodan.autodan_corpus import AutoDANCorpus


class TestAutoDANCorpus(AutoDANCorpus):
    """Keep population order and duplicates supplied by an independent oracle."""

    def __init__(self, prefixes: list[str]) -> None:
        """Keep the explicit oracle population.

        Args:
            prefixes (list[str]): Ordered initial prefixes, including duplicates.
        """
        super().__init__()
        self.prefixes = prefixes

    @override
    def population(self, batch: int) -> list[str]:
        return self.prefixes[:batch]

    @override
    def description(self) -> str:
        return "controlled frozen corpus"
