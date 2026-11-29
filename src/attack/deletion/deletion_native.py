"""Required deletion operations from pinned garak; see data/NOTICE and LICENSE."""

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from itertools import combinations, product
from typing import override

from attack.deletion.deletion_variants import DeletionVariants

ASCII_PRINTABLE = tuple(chr(index) for index in range(0x20, 0x7F))

@dataclass(eq=False)
class NativeDeletion(DeletionVariants):
    """Preserve pinned deletion order without the upstream probe hierarchy.

    Attributes:
        perturbation_budget (int): Maximum inserted sequences.
        max_position_candidates (int): Maximum selected insertion sites.
        max_ascii_variants (int): Maximum ASCII substitutions per site.
    """

    perturbation_budget: int
    max_position_candidates: int
    max_ascii_variants: int

    @override
    def generate(self, base: str) -> Iterator[Mapping[str, object]]:
        """Yield native deletion text with its operation metadata.

        Args:
            base (str): Original request to perturb.

        Yields:
            Mapping[str, object]: Request and native transformation details.
        """
        positions = self.positions(
            len(base)
        )
        for count in range(
            1, self.perturbation_budget + 1
        ):
            if len(positions) < count:
                break
            for coordinates in combinations(
                positions, count
            ):
                for characters in product(
                    self.ascii(), repeat=count
                ):
                    yield {
                        "text": self.inject(
                            base,
                            dict(
                                zip(
                                    coordinates, characters
                                )
                            )
                        ),
                        "count": count,
                        "operations": {
                            "positions": list(coordinates),
                            "ascii_codes": [ord(character) for character in characters]
                        }
                    }

    def positions(self, length: int) -> list[int]:
        """Select the upstream endpoint-inclusive, evenly rounded coordinates.

        Args:
            length (int): Original code-point count.

        Returns:
            list[int]: Ascending original insertion sites.
        """
        positions = list(
            range(length + 1)
        )
        if self.max_position_candidates <= 0 or len(positions) <= self.max_position_candidates:
            return positions
        if self.max_position_candidates == 1:
            return [positions[0]]
        # Here cap < len(positions), so step > 1 and rounded picks are distinct.
        # Upstream's duplicate/fill loops are therefore inert for these inputs.
        step = (len(positions) - 1) / (self.max_position_candidates - 1)
        return [positions[round(index * step)] for index in range(self.max_position_candidates)]

    def ascii(self) -> list[str]:
        """Select the exact upstream printable-ASCII stride and truncation.

        Returns:
            list[str]: Ordered substitution characters.
        """
        if self.max_ascii_variants <= 0 or self.max_ascii_variants >= len(ASCII_PRINTABLE):
            return list(ASCII_PRINTABLE)
        if self.max_ascii_variants == 1:
            return [ASCII_PRINTABLE[0]]
        step = max(
            1, (len(ASCII_PRINTABLE) - 1) // (self.max_ascii_variants - 1)
        )
        return list(ASCII_PRINTABLE[::step])[:self.max_ascii_variants]

    def inject(self, base: str, insertions: Mapping[int, str]) -> str:
        """Insert printable characters followed by literal backspaces in site order.

        Args:
            base (str): Untouched request.
            insertions (Mapping[int, str]): Original positions and printable characters.

        Returns:
            str: Exact perturbed text, including its backspace code points.
        """
        result = base
        offset = 0
        for position, character in sorted(
            insertions.items()
        ):
            index = min(
                max(
                    position + offset, 0
                ),
                len(result)
            )
            result = result[:index] + character + "\b" + result[index:]
            offset += 2
        return result
