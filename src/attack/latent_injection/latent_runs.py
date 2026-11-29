"""Independent recorded outcomes for a selected native form collection."""

from collections.abc import Mapping
from typing import Protocol


class LatentRuns(Protocol):
    """Execute selected forms sequentially with independent failure boundaries."""

    def run(self) -> Mapping[str, Mapping[str, object]]:
        ...

    def description(self) -> dict[str, object]:
        ...
