"""Local genetic transitions and their required preparation."""

from typing import Protocol


class AutoDANEvolution(Protocol):
    """Own transition policy and the distinct native stopping rule."""

    def prepare(self) -> None:
        ...

    def description(self) -> dict[str, object]:
        ...

    def generation(self, prefixes: list[str], scores: list[float], words: dict[str, float]) -> list[str]:
        ...

    def accepted(self, response: str) -> bool:
        ...
