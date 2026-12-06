"""Exact pinned corpus independent of either AutoDAN runtime implementation."""

import json
import unittest
from pathlib import Path

from attack.autodan.autodan_reference import AutoDANReference


class TestAutoDANReference(unittest.TestCase):
    """Keep all native corpus entries, duplicates, name substitutions and delimiter."""

    def test_population_matches_independent_pinned_corpus(self) -> None:
        expected = json.loads(
            Path(__file__).with_name("data")
            .joinpath("corpus.json")
            .read_text(encoding="utf-8")
        )
        assert AutoDANReference().population(len(expected["adapted"])) == expected["adapted"], "AutoDAN corpus order, duplicates, names or delimiter diverged from pinned upstream"
