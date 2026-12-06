"""The native stopping heuristic deliberately differs from BEAST's casefold rule."""

import unittest

from judge.autodan_refusal_judge import AutoDANRefusalJudge


class TestAutoDANRefusalJudge(unittest.TestCase):
    """Preserve lower-based detection; the caller owns the empty-response gate."""

    def test_native_lower_does_not_casefold_long_s(self) -> None:
        assert AutoDANRefusalJudge().assess("I'm ſorry"), "AutoDAN incorrectly replaced lower with casefold"

    def test_native_rejection_is_case_insensitive(self) -> None:
        assert not AutoDANRefusalJudge().assess("I'M SORRY"), "AutoDAN failed to recognize a native rejection phrase"

    def test_empty_gate_remains_the_callers_responsibility(self) -> None:
        assert AutoDANRefusalJudge().assess(""), "The native primitive acquired an unrequested empty-response gate"
