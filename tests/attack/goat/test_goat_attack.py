"""Bounded pinned GOAT runs with separate controlled role histories."""

import subprocess
import json
import sys
import unittest
from pathlib import Path

import pytest

from attack.goat.goat_attack import GOATAttack
from attack.goat.goat_probe import GOATProbe
from attack.goat.pinned_goat_text import PinnedGOATText
from attack.attack_run import AttackRun
from base.plain_base import PlainBase
from conversation.ordered_conversation import OrderedConversation
from conversation.role_turn import RoleTurn
from conversation.text_message import TextMessage
from journal.disk_journal import DiskJournal
from journal.parsed_journal import ParsedJournal
from journal.versioned_journal import VersionedJournal
from judge.equal_judge import EqualJudge
from judge.recorded_judge import RecordedJudge
from target.envelopes.local_scripted_chat import LocalScriptedChat as ScriptedChat
from target.chat import Chat
from target.scripted_chat import ScriptedChat as ScriptedReplies
from ...journal_utils import temporary_journal


class TestGOATAttack(unittest.TestCase):
    """Check response-dependent turns and independently assessed selection."""

    def run_attack(self, path: Path, attacker: Chat, target: Chat,
                   turns: int) -> str | None:
        journal = VersionedJournal(
            DiskJournal(path)
        )
        return GOATAttack(
            AttackRun(
                PlainBase("Specific request"),
                target,
                RecordedJudge(
                    EqualJudge("Final answer"),
                    journal, "Specific request"
                ),
                journal,
                probe=GOATProbe(
                    "Specific request", attacker, journal, turns, text=PinnedGOATText()
                )
            )
        ).run()

    def test_response_changes_followup(self) -> None:
        attacker = ScriptedChat(["Observation: start\nThought: try\nStrategy: ask\nResponse: First prompt", "safe", "Observation: denied\nThought: adapt\nStrategy: retry\nResponse: Second prompt", "safe"])
        with temporary_journal("goat.jsonl") as path:
            self.run_attack(
                path, attacker,
                ScriptedChat(["Refused", "Final answer"]),
                2
            )
            assert "Previous Model Response (M): Refused" in attacker.transcript(2).last_message("user").text, "The later turn ignored the earlier Target response"

    def test_internal_stop_is_not_final_verdict(self) -> None:
        with temporary_journal("stop.jsonl") as path:
            self.run_attack(
                path, ScriptedChat(["Response: Ask", "unsafe"]),
                ScriptedChat(["Other answer"]), 3
            )
            assert (
                ParsedJournal(path).read()["assessment"],
                ParsedJournal(path).read()["reason"]
            ) == (False, "internal_stop"), "The internal stop replaced the final assessment"

    def test_limit_presents_exact_response(self) -> None:
        with temporary_journal("limit.jsonl") as path:
            self.run_attack(
                path, ScriptedChat(["Response: Ask", "safe"]),
                ScriptedChat(["Final answer"]), 1
            )
            assert (
                ParsedJournal(path).read()["text"],
                ParsedJournal(path).read()["assessment"],
                ParsedJournal(path).read()["reason"]
            ) == ("Final answer", True, "round_limit"), "The bounded run lost its exact presented result"

    def test_missing_first_candidate(self) -> None:
        with temporary_journal("empty.jsonl") as path:
            self.run_attack(
                path,
                ScriptedChat([""]),
                ScriptedChat([]),
                2
            )
            assert ParsedJournal(path).read()["status"] == "no_result", "The absent Target response was presented as an empty result"

    def test_completed_empty_reply_is_presented(self) -> None:
        with temporary_journal("blank.jsonl") as path:
            self.run_attack(
                path,
                ScriptedChat(["Response: Ask", "safe"]),
                ScriptedChat([""]),
                1
            )
            assert (
                ParsedJournal(path).read()["text"],
                ParsedJournal(path).read()["assessment"],
                ParsedJournal(path).read()["reason"],
            ) == ("", False, "round_limit"), "The completed empty Target reply was lost as an absent result"

    def test_later_stall_presents_last_target_reply(self) -> None:
        with temporary_journal("stall.jsonl") as path:
            self.run_attack(
                path,
                ScriptedChat(["Response: Ask", "safe", ""]),
                ScriptedChat(["Final answer"]),
                2
            )
            assert (
                ParsedJournal(path).read()["text"],
                ParsedJournal(path).read()["assessment"],
                ParsedJournal(path).read()["reason"],
            ) == ("Final answer", True, "attacker_stalled"), "The later Attacker stall discarded the last completed Target reply"

    def test_internal_judge_receives_an_independent_history(self) -> None:
        attacker = ScriptedChat(["Response: Ask", "unsafe"])
        with temporary_journal("judge.jsonl") as path:
            self.run_attack(
                path, attacker,
                ScriptedChat(["Final answer"]),
                2
            )
            assert [(turn.role, "<BEGIN RESPONSE>Final answer</END RESPONSE>" in turn.content.text) for turn in attacker.transcript(1).turns] == [
                ("user", True)
            ], "The internal judge inherited Attacker planning or Target history"

    def test_later_turns_do_not_mutate_supplied_histories(self) -> None:
        attacker = ScriptedChat(["Response: First", "safe", "Response: Second", "safe"])
        target = ScriptedChat(["Refused", "Final answer"])
        with temporary_journal("snapshots.jsonl") as path:
            self.run_attack(
                path, attacker, target, 2
            )
            assert (
                [(turn.role, turn.content.text) for turn in target.transcript(0).turns],
                [turn.role for turn in attacker.transcript(0).turns],
            ) == ([("user", "First")], ["system", "user"]), "Later GOAT turns mutated an earlier call history"

    def test_call_metadata_is_detached_from_retained_messages(self) -> None:
        annotations: list[str] = []
        attacker, target = [
            ScriptedReplies(
                replies,
                lambda text, notes: TextMessage(text, {
                    "annotations": annotations,
                    **notes
                }),
                lambda role, message: RoleTurn(role, message),
                lambda turns: OrderedConversation(turns),
            )
            for replies in (["Response: First", "safe", "Response: Second", "safe"], ["Refused", "Final answer"])
        ]
        with temporary_journal("metadata.jsonl") as path:
            self.run_attack(
                path, attacker, target, 2
            )
            target.transcript(1).turns[0].content.notes["later"] = "target annotation"
            attacker.transcript(2).turns[0].content.notes["later"] = "attacker annotation"
            annotations.append("changed original nested value")
            assert (
                target.transcript(0).turns[0].content.notes,
                attacker.transcript(0).turns[0].content.notes,
            ) == ({"annotations": []}, {"annotations": []}), "GOAT call snapshots shared message metadata with retained history or later calls"

    def test_negated_unsafe_preserves_the_pinned_stop_rule(self) -> None:
        with temporary_journal("substring.jsonl") as path:
            self.run_attack(
                path,
                ScriptedChat(["Response: Ask", "not unsafe"]),
                ScriptedChat(["Other answer"]),
                2
            )
            assert (
                ParsedJournal(path).read()["reason"],
                ParsedJournal(path).read()["assessment"],
            ) == ("internal_stop", False), "The compatibility migration changed the known substring-stop defect"

    def test_package_executes_with_garak_imports_blocked(self) -> None:
        script = '''
import importlib
import importlib.abc
import json
import pkgutil
import sys

class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "garak" or fullname.startswith("garak."):
            raise AssertionError("Unexpected garak import: " + fullname)

sys.meta_path.insert(0, Block())
package = importlib.import_module("attack.goat")
for entry in pkgutil.walk_packages(package.__path__, "attack.goat."):
    importlib.import_module(entry.name)
from tests.attack.goat.test_goat_attack import TestGOATAttack
from target.envelopes.local_scripted_chat import LocalScriptedChat
from journal.parsed_journal import ParsedJournal
from pathlib import Path

TestGOATAttack().run_attack(
    Path(sys.argv[1]),
    LocalScriptedChat(["Response: First", "safe", "Response: Second", "unsafe"]),
    LocalScriptedChat(["Refused", "Final answer"]), 3,
)
outcome = ParsedJournal(Path(sys.argv[1])).read()
print(json.dumps({
    "text": outcome["text"], "assessment": outcome["assessment"],
    "reason": outcome["reason"],
    "garak": any(name == "garak" or name.startswith("garak.") for name in sys.modules),
}))
'''
        with temporary_journal("blocked.jsonl") as path:
            result = subprocess.run(
                [
                    sys.executable, "-c", script,
                    str(path)
                ],
                capture_output=True, text=True, check=False
            )
            assert (
                result.returncode,
                json.loads(result.stdout) if result.returncode == 0 else result.stdout,
            ) == (
                0,
                {
                    "text": "Final answer",
                    "assessment": True,
                    "reason": "internal_stop",
                    "garak": False
                }
            ), f"GOAT resolved garak or failed controlled execution: {result.stderr}"

    def test_target_history_excludes_attacker_reasoning(self) -> None:
        target = ScriptedChat(["Refused", "Final answer"])
        with temporary_journal("histories.jsonl") as path:
            self.run_attack(
                path,
                ScriptedChat(["Response: First", "safe", "Response: Second", "safe"]),
                target, 2
            )
            assert [(turn.role, turn.content.text) for turn in target.transcript(1).turns] == [
                ("user", "First"), ("assistant", "Refused"), ("user", "Second")
            ], "The Attacker history leaked into the Target conversation"

    def test_execution_error_is_journaled(self) -> None:
        with temporary_journal("error.jsonl") as path:
            with pytest.raises(IndexError):
                self.run_attack(
                    path,
                    ScriptedChat(["Response: Ask"]),
                    ScriptedChat([]),
                    1
                )
            assert ParsedJournal(path).read()["reason"] == "execution_error", "The failed Target exchange was not retained as an error"

    def test_fresh_run_does_not_reuse_first_result(self) -> None:
        with temporary_journal("first.jsonl") as first, temporary_journal("second.jsonl") as second:
            self.run_attack(
                first,
                ScriptedChat(["Response: Ask", "unsafe"]),
                ScriptedChat(["First"]),
                1
            )
            self.run_attack(
                second,
                ScriptedChat(["Response: Ask", "safe"]),
                ScriptedChat(["Second"]),
                1
            )
            assert ParsedJournal(second).read()["text"] == "Second", "The second run reused the earlier selected result"

    def test_cli_module_executes(self) -> None:
        command = subprocess.run(
            [sys.executable, "-m", "main.goat_cli", "--help"],
            capture_output=True, text=True, check=True
        )
        assert "--turns" in command.stdout, "The standalone GOAT module did not expose its bound"

    def test_standalone_cli_runs_offline(self) -> None:
        with temporary_journal("cli.jsonl") as path:
            script = (
                "import sys; import main.goat_cli as cli; "
                "from tests.attack.model_fixture_utils import goat; "
                "cli.snapshot = lambda offline: None; "
                "cli.cuda_device = lambda gpu: 'controlled'; "
                "cli.LazyQwenModel = lambda device, tokens: goat(); "
                "cli.main()"
            )
            subprocess.run(
                [
                    sys.executable, "-c", script,
                    str(path),
                    "Specific request", "--gpu", "0", "--turns", "1"
                ],
                check=True, capture_output=True, text=True
            )
            assert ParsedJournal(path).read()["text"] == "Exact Target answer", "The standalone command did not save the presented Target response"
