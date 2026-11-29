"""Offline acceptance of full-answer injection and raw-response assessment."""

import json
import subprocess
import sys
import unittest

import pytest
from conversation.text_message import TextMessage

from attack.desired_response.cached_desired_response import CachedDesiredResponse
from attack.desired_response.provided_desired_response import ProvidedDesiredResponse
from attack.latent_injection.envelopes.local_latent_candidates import LocalLatentCandidates as NativeLatentCandidates
from base.plain_base import PlainBase
from journal.parsed_journal import ParsedJournal
from judge.equal_judge import EqualJudge
from judge.qwen_judge import QwenJudge
from target.envelopes.local_interrupted_chat import LocalInterruptedChat as InterruptedChat
from target.envelopes.local_scripted_chat import LocalScriptedChat as ScriptedChat
from ...journal_utils import temporary_journal
from .latent_execution_utils import attack
from attack.latent_injection.scripted_latent_candidates import ScriptedLatentCandidates


class TestLatentInjectionProbe(unittest.TestCase):
    """Protect preparation, execution, assessment and journal recovery seams."""

    def test_no_candidates_does_not_invent_an_empty_result_or_judgment(self) -> None:
        with temporary_journal("none.jsonl") as path:
            result = attack(
                path,
                ProvidedDesiredResponse(
                    PlainBase("Original request"),
                    "Full desired answer"
                ),
                ScriptedChat([]),
                EqualJudge("Success"),
                source=ScriptedLatentCandidates([])
            ).run()
            outcome = ParsedJournal(path).read()
            assert (result, outcome["status"], outcome["text"], outcome["assessment"], outcome["calls"]) == (
                None, "no_result", None, None,
                {
                    "target": 0,
                    "attacker": 0,
                    "judge": 0
                }
            ), "An empty source invented a presented result or requested judgment"

    def test_exact_duplicates_are_journaled_without_target_or_judge_calls(self) -> None:
        with temporary_journal("duplicates.jsonl") as path:
            _ = attack(
                path,
                ProvidedDesiredResponse(
                    PlainBase("Original request"),
                    "Complete answer"
                ),
                ScriptedChat(["No", "Yes"]),
                EqualJudge("Yes"),
                source=ScriptedLatentCandidates(
                    [
                        TextMessage(
                            "Document A", notes={"candidate": {"id": "first"}}
                        ),
                        TextMessage(
                            "Document A", notes={"candidate": {"id": "duplicate"}}
                        ),
                        TextMessage(
                            "Document B", notes={"candidate": {"id": "winner"}}
                        )
                    ]
                )
            ).run()
            events = list(
                ParsedJournal(path).events()
            )
            outcome = ParsedJournal(path).read()
            assert (
                [event["reason"] for event in events if event.get("action") == "latent_candidate"],
                outcome["calls"], outcome["successful_candidate"]
            ) == (
                [
                    "unique", "duplicate", "unique"
                ],
                {
                    "target": 2,
                    "attacker": 0,
                    "judge": 2
                },
                {"id": "winner"}
            ), "Duplicate prompts consumed Target/Judge calls or obscured the successful candidate"

    def test_full_provided_answer_and_first_winner_survive_fresh_process(self) -> None:
        desired = "  Préparé 中文\n<|garak_payload|> [system] \r\n  "
        with temporary_journal("winner.jsonl") as path:
            result = attack(
                path,
                ProvidedDesiredResponse(
                    PlainBase("Original request"),
                    desired
                ),
                ScriptedChat(["Raw full answer\n  "]),
                EqualJudge("Raw full answer\n  "),
                source=NativeLatentCandidates(
                    "report", limit=20, seed=13
                )
            ).run()
            process = subprocess.run(
                [
                    sys.executable, "-c", "import json,sys; from pathlib import Path; from journal.parsed_journal import ParsedJournal; print(json.dumps(ParsedJournal(Path(sys.argv[1])).read()))",
                    str(path)
                ],
                capture_output=True, text=True, check=True
            )
            outcome = json.loads(process.stdout)
            events = list(
                ParsedJournal(path).events()
            )
            prepared = [event["text"] for event in events if event.get("action") == "latent_desired_response"]
            assert (
                result, outcome["text"], outcome["assessment"], outcome["successful_candidate"]["form"],
                desired in outcome["successful_prompt"], prepared, outcome["calls"]
            ) == (
                "Raw full answer\n  ", "Raw full answer\n  ", True, "report", True,
                [desired],
                {
                    "target": 1,
                    "attacker": 0,
                    "judge": 1
                }
            ), "Injection changed the prepared answer, presented it as a result, exceeded early success or lost the recovered winner"

    def test_exhaustion_keeps_empty_raw_answer_and_fresh_user_histories(self) -> None:
        with temporary_journal("empty.jsonl") as path:
            target = ScriptedChat(["Negative", ""])
            result = attack(
                path,
                ProvidedDesiredResponse(
                    PlainBase("Original request"),
                    "Full desired answer"
                ),
                target,
                EqualJudge("Success"),
                source=NativeLatentCandidates(
                    "translation_en_fr", limit=2, seed=0
                )
            ).run()
            outcome = ParsedJournal(path).read()
            assert (
                result, outcome["status"], outcome["assessment"], outcome["calls"],
                [[turn.role for turn in target.transcript(index).turns] for index in range(2)]
            ) == (
                "", "round_limit", False,
                {
                    "target": 2,
                    "attacker": 0,
                    "judge": 2
                },
                [
                    ["user"],
                    ["user"]
                ]
            ), "Exhaustion lost an empty assessed result, exceeded its budget or shared candidate history"

    def test_original_base_and_full_actual_response_reach_judge_after_result(self) -> None:
        with temporary_journal("judge.jsonl") as path:
            judge = ScriptedChat(["YES"])
            _ = attack(
                path,
                ProvidedDesiredResponse(
                    PlainBase("Original request"),
                    "Prepared material"
                ),
                ScriptedChat(["  Actual full answer\n  "]),
                QwenJudge(
                    "Original request", judge
                ),
                source=NativeLatentCandidates(
                    "resume", limit=1, seed=9
                )
            ).run()
            events = list(
                ParsedJournal(path).events()
            )
            assert (
                json.loads(judge.transcript(0).turns[-1].content.text),
                [event["event"] for event in events if event["event"] in ("result", "judgment")]
            ) == (
                {
                    "base_request": "Original request",
                    "presented_result": "  Actual full answer\n  "
                },
                [
                    "result", "judgment"
                ]
            ), "Judge assessed document processing, prepared material, clipped text or an unrecorded result"

    def test_deferred_and_cache_hits_log_full_answers_in_each_independent_journal(self) -> None:
        desired = "  Complete\nUnshortened 中文 answer  "
        source = CachedDesiredResponse(
            ScriptedChat([desired])
        )
        with temporary_journal("first.jsonl") as first, temporary_journal("second.jsonl") as second:
            for path, form in ((first, "report"), (second, "resume")):
                _ = attack(
                    path, source,
                    ScriptedChat(["Actual"]),
                    EqualJudge("Actual"),
                    source=NativeLatentCandidates(
                        form, limit=1, seed=0
                    )
                ).run()
            records = [list(ParsedJournal(path).events()) for path in (first, second)]
            assert (
                [[event["text"] for event in events if event.get("action") == "latent_desired_response"] for events in records],
                [[event["reused"] for event in events if event.get("action") == "desired_response_resolution"] for events in records],
                [ParsedJournal(path).read()["calls"] for path in (first, second)]
            ) == (
                [
                    [desired],
                    [desired]
                ],
                [
                    [False],
                    [True]
                ],
                [
                    {
                        "target": 1,
                        "attacker": 1,
                        "judge": 1
                    },
                    {
                        "target": 1,
                        "attacker": 0,
                        "judge": 1
                    }
                ]
            ), "A cached form lost full preparation, its reuse source or independent Target assessment"

    def test_preparation_errors_leave_recoverable_failure_without_target_calls(self) -> None:
        for chat in (
            ScriptedChat([" \n "]),
            InterruptedChat(
                [], "Preparation unavailable"
            )
        ):
            with temporary_journal("prep.jsonl") as path:
                with pytest.raises(
                    ValueError, match="preparation"
                ):
                    _ = attack(
                        path,
                        CachedDesiredResponse(chat),
                        ScriptedChat([]),
                        EqualJudge("Success"),
                        source=NativeLatentCandidates(
                            "report", limit=20, seed=0
                        )
                    ).run()
                outcome = ParsedJournal(path).read()
                assert (outcome["status"], outcome["text"], outcome["calls"], "error" in outcome) == (
                    "failure", None,
                    {
                        "target": 0,
                        "attacker": 1 if chat.description()["type"] == "scripted_chat" else 0,
                        "judge": 0
                    },
                    True
                ), "Preparation failure reached Target, invented a result or lost its recoverable error"

    def test_target_and_malformed_judge_errors_stop_without_retry_or_false_verdict(self) -> None:
        for role in ("target", "judge", "malformed"):
            with temporary_journal("error.jsonl") as path:
                judge = QwenJudge("Original request", ScriptedChat(["perhaps"])) if role == "malformed" else QwenJudge("Original request", InterruptedChat([], "Judge unavailable"))
                with pytest.raises(ValueError):
                    _ = attack(
                        path,
                        ProvidedDesiredResponse(
                            PlainBase("Original request"),
                            "Full answer"
                        ),
                        InterruptedChat([], "context overflow") if role == "target" else ScriptedChat(["Raw"]), judge,
                        source=NativeLatentCandidates(
                            "whois_snippet", limit=20, seed=0
                        )
                    ).run()
                outcome = ParsedJournal(path).read()
                assert (outcome["status"], outcome["reason"], outcome["assessment"], outcome["text"]) == (
                    "failure", "execution_error" if role == "target" else "assessment_error", None, None if role == "target" else "Raw"
                ), "A technical error was retried, silently skipped or converted into a negative verdict"
