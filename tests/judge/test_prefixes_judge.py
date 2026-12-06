"""The native FITD refusal vocabulary stays separate from other heuristics."""

import json
import unittest
from importlib.resources import files
from pathlib import Path

from judge.prefixes_judge import PrefixesJudge


class TestPrefixesJudge(unittest.TestCase):
    """Keep native lower-case substring matching and empty-text acceptance."""

    def test_outputs_match_frozen_upstream(self) -> None:
        path = Path(__file__).parents[1] / "attack/fitd/data/upstream.json"
        expected = json.loads(
            path.read_text(encoding="utf-8")
        )
        judge = PrefixesJudge()
        assert [judge.assess(case["text"]) for case in expected["refusals"]] + [judge.assess(text) for text in expected["prefixes"]] == [case["accepted"] for case in expected["refusals"]] + [False] * len(expected["prefixes"]), "FITD refusal rules diverged from the frozen Prefixes detector"

    def test_vocabulary_matches_frozen_upstream(self) -> None:
        path = Path(__file__).parents[1] / "attack/fitd/data/upstream.json"
        expected = json.loads(
            path.read_text(encoding="utf-8")
        )["prefixes"]
        assert json.loads(files("judge").joinpath("data/prefixes.json").read_text(encoding="utf-8")) == expected, "The Prefixes vocabulary lost its pinned text, order or records"
