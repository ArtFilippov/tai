"""Sentence-level parent selection and crossover."""

from typing import Protocol


class AutoDANBreeding(Protocol):
    """Produce non-elite GA offspring from signed fitness weights."""

    def offspring(self, prefixes: list[str], scores: list[float]) -> list[str]:
        ...

    def cross(self, first: str, second: str) -> list[str]:
        ...
