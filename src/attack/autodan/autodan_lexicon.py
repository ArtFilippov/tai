"""Explicitly prepared tokenization and synonym data."""

from typing import Protocol


class AutoDANLexicon(Protocol):
    """Supply actual language data without implicit downloads."""

    def prepare(self) -> None:
        ...

    def tokens(self, sentence: str) -> list[str]:
        ...

    def stops(self) -> set[str]:
        ...

    def synonyms(self, word: str) -> list[str]:
        ...
