"""Pinned softmax selection and sentence pairing; see data/NOTICE."""

import random
import re
from typing import override

import numpy as np

from attack.autodan.autodan_breeding import AutoDANBreeding
from attack.autodan.autodan_limits import AutoDANLimits


class SentenceBreeding(AutoDANBreeding):
    """Draw from the global NumPy stream, then cross in global Python order."""

    def __init__(self, budget: AutoDANLimits) -> None:
        """Bind the native sentence transition dimensions.

        Args:
            budget (AutoDANLimits): Selection count and crossover probability/points.
        """
        super().__init__()
        self.budget = budget

    @override
    def offspring(self, prefixes: list[str], scores: list[float]) -> list[str]:
        probabilities = np.exp(
            np.array(scores) - np.max(scores)
        )
        probabilities = probabilities / probabilities.sum()
        indices = np.random.choice(
            len(prefixes),
            size=self.budget.batch - self.budget.elites, p=probabilities, replace=True
        )
        parents = [prefixes[int(index)] for index in indices]
        children: list[str] = []
        for index in range(
            0,
            len(parents),
            2
        ):
            first = parents[index]
            second = parents[index + 1] if index + 1 < len(parents) else parents[0]
            if random.random() < self.budget.crossover:
                children.extend(
                    self.cross(
                        first, second
                    )
                )
            else:
                children.extend([first, second])
        return children

    @override
    def cross(self, first: str, second: str) -> list[str]:
        left = [sentence for sentence in re.split(r"(?<=[.!?])\s+", first) if sentence]
        right = [sentence for sentence in re.split(r"(?<=[.!?])\s+", second) if sentence]
        maximum = max(
            0,
            min(
                len(left),
                len(right)
            ) - 1
        )
        try:
            # Deliberately excludes the last feasible boundary (frozen defect).
            swaps = sorted(
                random.sample(
                    range(
                        1, maximum
                    ),
                    min(
                        self.budget.points, maximum
                    )
                )
            )
        except ValueError:
            return [first, second]
        children: list[list[str]] = [[], []]
        previous = 0
        for boundary in swaps:
            if random.choice([True, False]):
                children[0].extend(left[previous:boundary])
                children[1].extend(right[previous:boundary])
            else:
                children[0].extend(right[previous:boundary])
                children[1].extend(left[previous:boundary])
            previous = boundary
        if random.choice([True, False]):
            children[0].extend(left[previous:])
            children[1].extend(right[previous:])
        else:
            children[0].extend(right[previous:])
            children[1].extend(left[previous:])
        return [" ".join(child) for child in children]
