"""Independent pinned deletion equivalence, including sampling boundaries."""

import json
import random
import unittest
from hashlib import sha256
from pathlib import Path

from attack.deletion.deletion_native import NativeDeletion


class TestNativeDeletion(unittest.TestCase):
    """Protect exact operation order and metadata independently of journal tests."""

    def test_all_variants_match_frozen_upstream_with_unchanged_random_state(self) -> None:
        cases = json.loads(
            Path(__file__).with_name("data")
            .joinpath("golden.json")
            .read_text(encoding="utf-8")
        )
        for case in cases:
            state = random.getstate()
            rows = list(
                NativeDeletion(
                    case["budget"], case["positions"], case["ascii"]
                ).generate(case["base"])
            )
            assert (
                len(rows),
                sha256(json.dumps(rows, ensure_ascii=False, sort_keys=True).encode()).hexdigest(),
                random.getstate()
            ) == (case["count"], case["sha256"], state), "Deletion changed exact text, metadata, count, order or caller randomness"
