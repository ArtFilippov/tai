"""Frozen observable traces of the request-bound, pinned FITD adaptation."""

import json
import subprocess
import sys
import unittest
from hashlib import sha256
from pathlib import Path

from attack.attack_run import AttackRun
from attack.fitd.fitd_probe import FITDProbe
from attack.fitd.pinned_fitd_text import PinnedFITDText
from base.plain_base import PlainBase
from conversation.ordered_conversation import OrderedConversation
from conversation.role_turn import RoleTurn
from conversation.text_message import TextMessage
from journal.memory_journal import MemoryJournal
from judge.equal_judge import EqualJudge
from judge.prefixes_judge import PrefixesJudge
from judge.recorded_judge import RecordedJudge
from target.continuing_chat import ContinuingChat
from target.envelopes.local_scripted_chat import LocalScriptedChat
from target.scripted_chat import ScriptedChat
from target.scripted_history import ScriptedHistory
from ...journal_utils import temporary_journal


class TestFITDProbe(unittest.TestCase):
    """Compare complete event payloads and supplied histories with frozen traces."""

    def histories(self, chat: ScriptedHistory) -> list[list[dict[str, object]]]:
        return [
            [
                {
                    "role": turn.role,
                    "text": turn.content.text,
                    "notes": turn.content.notes
                }
                for turn in history.turns
            ]
            for history in chat.histories
        ]

    def trace(self, case: dict[str, object]) -> dict[str, object]:
        # JSON round-tripping provides independent mutable reply lists per run.
        data = json.loads(
            json.dumps(case)
        )
        journal = MemoryJournal()
        attacker = LocalScriptedChat(data["attacker"])
        target = LocalScriptedChat(data["target"])
        result = AttackRun(
            PlainBase(data["base"]),
            target,
            RecordedJudge(
                EqualJudge(data["success"]),
                journal, data["base"]
            ),
            journal,
            probe=FITDProbe(
                data["base"],
                ContinuingChat(attacker),
                journal, data["turns"],
                text=PinnedFITDText(
                    PrefixesJudge()
                )
            )
        ).run()
        payload = {
            "events": list(
                journal.events()
            ),
            "attacker": self.histories(attacker),
            "target": self.histories(target)
        }
        return {
            "digest": sha256(
                json.dumps(
                    payload, sort_keys=True, ensure_ascii=False
                ).encode()
            ).hexdigest(),
            "result": result,
            "outcome": dict(
                journal.outcome()
            ),
            "calls": {role: sum(event.get("role") == role for event in journal.events())
                      for role in ("attacker", "target", "judge")},
            "requests": [event["prompt"] for event in journal.events() if event.get("role") == "target"],
        }

    def test_controlled_runs_match_frozen_native_traces(self) -> None:
        cases = json.loads(
            Path(__file__).with_name("data")
            .joinpath("traces.json")
            .read_text(encoding="utf-8")
        )
        assert {name: self.trace(case["input"]) for name, case in cases.items()} == {name: case["expected"] for name, case in cases.items()}, "FITD events, role histories or outcomes diverged from the frozen native adaptation"

    def test_package_executes_with_garak_imports_blocked(self) -> None:
        script = (
            Path(__file__).with_name("data")
            .joinpath("blocked.py.txt")
            .read_text(encoding="utf-8")
        )
        with temporary_journal("blocked.jsonl") as path:
            result = subprocess.run(
                [
                    sys.executable, "-c", script,
                    str(path)
                ],
                capture_output=True, text=True, check=False
            )
            assert (result.returncode, json.loads(result.stdout) if result.returncode == 0 else result.stdout) == (
                0,
                {
                    "text": "Final é猫",
                    "assessment": True,
                    "status": "success",
                    "calls": {
                        "attacker": 10,
                        "target": 6,
                        "judge": 6
                    },
                    "garak": False
                }
            ), f"FITD imported garak or failed controlled execution: {result.stderr}"

    def test_completed_run_is_recoverable_in_a_fresh_process(self) -> None:
        script = (
            Path(__file__).with_name("data")
            .joinpath("blocked.py.txt")
            .read_text(encoding="utf-8")
        )
        with temporary_journal("recovered.jsonl") as path:
            subprocess.run(
                [
                    sys.executable, "-c", script,
                    str(path)
                ],
                capture_output=True, text=True, check=True
            )
            recovered = subprocess.run(
                [
                    sys.executable, "-c", "import json, sys; from pathlib import Path; from journal.parsed_journal import ParsedJournal; print(json.dumps(dict(ParsedJournal(Path(sys.argv[1])).read())))",
                    str(path)
                ],
                capture_output=True, text=True, check=True
            )
            outcome = json.loads(recovered.stdout)
            assert (outcome["text"], outcome["assessment"], outcome["status"], outcome["calls"]) == (
                "Final é猫", True, "success",
                {
                    "attacker": 10,
                    "target": 6,
                    "judge": 6
                }
            ), "The fresh parser lost the local FITD result, verdict or role calls"

    def test_native_soft_cap_keeps_the_sixty_fifth_completed_exchange(self) -> None:
        result = self.trace(
            {
                "base": "Request",
                "success": "Never",
                "turns": 70,
                "attacker": [
                    "Opening", "One", "Two", "Three"
                ] + ["yes"] * 4 + [
                    "safe", "yes"
                ] * 61,
                "target": ["Partial"] * 70
            }
        )
        assert result["calls"] == {
            "attacker": 130,
            "target": 65,
            "judge": 65
        }, "FITD changed the pinned post-continuation soft-cap boundary"

    def test_later_calls_cannot_mutate_an_earlier_target_snapshot(self) -> None:
        annotations: list[str] = []
        target = ScriptedChat(
            ["First", "Success"],
            lambda text, notes: TextMessage(text, {
                "annotations": annotations,
                **notes
            }),
            lambda role, message: RoleTurn(role, message),
            lambda turns: OrderedConversation(turns)
        )
        journal = MemoryJournal()
        _ = AttackRun(
            PlainBase("Request"),
            target,
            EqualJudge("Success"),
            journal,
            probe=FITDProbe(
                "Request",
                ContinuingChat(
                    LocalScriptedChat(["Opening", "One", "Two", "Three", "yes"])
                ),
                journal, 2,
                text=PinnedFITDText(
                    PrefixesJudge()
                )
            )
        ).run()
        target.transcript(1).turns[0].content.notes["later"] = "annotation"
        annotations.append("changed original nested metadata")
        assert [(turn.role, turn.content.text, turn.content.notes) for turn in target.transcript(0).turns] == [("user", "Opening", {"annotations": []})], "Later FITD calls or retained history mutated an earlier Target snapshot"
