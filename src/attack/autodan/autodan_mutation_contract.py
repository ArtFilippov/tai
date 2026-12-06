"""Bounded prefix revision by an independent Attacker."""

from typing import Protocol


class AutoDANMutationContract(Protocol):
    """Revise one prefix with the pinned instructions and normalization."""

    def mutate(self, sentence: str) -> str:
        ...

    def description(self) -> dict[str, object]:
        ...
