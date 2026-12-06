"""Independent frozen GA/HGA traces, including actual NLTK and RNG consumption."""

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

from ...journal_utils import temporary_journal


class TestAutoDANProbe(unittest.TestCase):
    """Reject changes to populations, momentum, role histories and journal outcomes."""

    def test_generations_match_independent_pinned_upstream(self) -> None:
        expected = json.loads(
            Path(__file__).with_name("data")
            .joinpath("generations.json")
            .read_text(encoding="utf-8")
        )
        process = subprocess.run(
            [
                sys.executable, "-c", "import json; from tests.attack.autodan.reference_utils import generations; print(json.dumps(generations(), ensure_ascii=False))"
            ],
            env={
                **os.environ,
                "PYTHONHASHSEED": "128"
            },
            capture_output=True, text=True, check=True
        )
        assert json.loads(process.stdout) == {name: case["expected"] for name, case in expected.items()}, "AutoDAN transitions, momentum ordering or RNG consumption diverged from pinned upstream"

    def test_runs_match_frozen_current_adaptation(self) -> None:
        expected = json.loads(
            Path(__file__).with_name("data")
            .joinpath("traces.json")
            .read_text(encoding="utf-8")
        )
        with temporary_journal("unused.jsonl") as path:
            process = subprocess.run(
                [
                    sys.executable, "-c", "import json, sys; from pathlib import Path; from tests.attack.autodan.reference_utils import traces; print(json.dumps(traces(Path(sys.argv[1])), ensure_ascii=False))",
                    str(path.parent)
                ],
                env={
                    **os.environ,
                    "PYTHONHASHSEED": "128"
                },
                capture_output=True, text=True, check=True
            )
            recovered = subprocess.run(
                [
                    sys.executable, "-c", "import json, sys; from pathlib import Path; from tests.attack.autodan.reference_utils import recoveries; print(json.dumps(recoveries(Path(sys.argv[1])), ensure_ascii=False))",
                    str(path.parent)
                ],
                capture_output=True, text=True, check=True
            )
        assert (
            json.loads(process.stdout),
            json.loads(recovered.stdout)
        ) == (
            {name: case["expected"] for name, case in expected.items()},
            {name: case["expected"]["outcome"] for name, case in expected.items()}
        ), "AutoDAN diverged from frozen native populations, momentum, histories, RNG or recovered outcomes"
