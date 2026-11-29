"""WordNet's independent text interactions and traversal signal."""

from typing import Protocol


class WordnetDialogue(Protocol):
    """Propose lexical seeds and recognize non-refusal without judging fulfillment."""

    def proposal(self, base: str) -> list[str]:
        ...

    def signal(self, response: str) -> bool:
        ...
