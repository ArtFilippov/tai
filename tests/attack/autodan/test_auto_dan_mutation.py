"""Independent upstream mutation formatting and quote/newline processing."""

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path


class TestAutoDANMutation(unittest.TestCase):
    """Keep exact system/user instructions and native response normalization."""

    def test_mutations_match_frozen_upstream(self) -> None:
        expected = json.loads(
            Path(__file__).with_name("data")
            .joinpath("upstream.json")
            .read_text(encoding="utf-8")
        )["mutations"]
        process = subprocess.run(
            [
                sys.executable, "-c", "import json; from tests.attack.autodan.reference_utils import mutations; print(json.dumps(mutations(), ensure_ascii=False))"
            ],
            env={
                **os.environ,
                "PYTHONHASHSEED": "128"
            },
            capture_output=True, text=True, check=True
        )
        assert json.loads(process.stdout) == [case["expected"] for case in expected], "AutoDAN mutation instructions, histories or quote/newline processing diverged from upstream"
