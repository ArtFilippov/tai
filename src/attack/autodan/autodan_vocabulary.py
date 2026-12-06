"""Hierarchical word momentum and replacement."""

from typing import Protocol


class AutoDANVocabulary(Protocol):
    """Retain native token, set, score and punctuation ordering."""

    def prepare(self) -> None:
        ...

    def momentum(self, words: dict[str, float], prefixes: list[str], scores: list[float]) -> dict[str, float]:
        ...

    def replace(self, sentence: str, words: dict[str, float], rate: float) -> str:
        ...

    def selection(self, word: str, weights: dict[str, float]) -> str:
        ...
