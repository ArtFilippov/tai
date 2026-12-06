"""Direct frozen witnesses for native sentence crossover and its boundary defect."""

import json
import random
import unittest
from pathlib import Path

from attack.autodan.autodan_budget import AutoDANBudget
from attack.autodan.sentence_breeding import SentenceBreeding


class TestSentenceBreeding(unittest.TestCase):
    """Retain exact children and the global random stream at every native boundary."""

    def test_crossover_matches_independent_native_witnesses(self) -> None:
        cases = json.loads(
            Path(__file__).with_name("data")
            .joinpath("upstream.json")
            .read_text(encoding="utf-8")
        )["crossover"]
        results: list[object] = []
        for case in cases:
            random.seed(7)
            breeding = SentenceBreeding(
                AutoDANBudget(
                    2, 3, 1, case["points"], 1.0, 0.0, 7, "Desired", "ga"
                )
            )
            children = breeding.cross(
                case["first"], case["second"]
            )
            results.append(
                [
                    children,
                    random.random()
                ]
            )
        assert results == [[case["output"], case["random"]] for case in cases], "Sentence crossover or its random draws diverged from frozen upstream"
