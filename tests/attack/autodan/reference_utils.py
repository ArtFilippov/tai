"""Portable observation of the original request-bound AutoDAN adaptation."""

import json
import random
from pathlib import Path
from unittest.mock import Mock

import numpy as np

from attack.attack_run import AttackRun
from attack.autodan.autodan_budget import AutoDANBudget
from attack.autodan.autodan_mutation import AutoDANMutation
from attack.autodan.autodan_probe import AutoDANProbe
from attack.autodan.envelopes.local_autodan_evolution import LocalAutoDANEvolution
from base.plain_base import PlainBase
from journal.disk_journal import DiskJournal
from journal.memory_journal import MemoryJournal
from journal.parsed_journal import ParsedJournal
from journal.versioned_journal import VersionedJournal
from judge.equal_judge import EqualJudge
from judge.recorded_judge import RecordedJudge
from target.envelopes.local_scripted_chat import LocalScriptedChat
from target.logits import Logits
from target.scripted_history import ScriptedHistory

from .test_auto_dan_corpus import TestAutoDANCorpus as FrozenCorpus


def histories(chat: ScriptedHistory) -> list[list[dict[str, object]]]:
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


def trace(case: dict[str, object], path: Path) -> dict[str, object]:
    # Copy JSON lists: scripted chats consume their inputs. Only the history-free
    # fitness boundary is stubbed; genetic operations and NLTK run unmodified.
    data = json.loads(
        json.dumps(case)
    )
    journal = VersionedJournal(
        DiskJournal(path)
    )
    attacker = LocalScriptedChat(data["attacker"])
    target = LocalScriptedChat(data["target"])
    logits = Mock(spec=Logits)
    logits.profile.return_value = {"id": "controlled logits"}
    logits.score.side_effect = data["scores"]
    budget = AutoDANBudget(**data["budget"])
    attack = AttackRun(
        PlainBase(data["base"]),
        target,
        RecordedJudge(
            EqualJudge(data["success"]),
            journal, data["base"]
        ),
        journal,
        probe=AutoDANProbe(
            logits, journal, budget=budget,
            evolution=LocalAutoDANEvolution(
                budget,
                AutoDANMutation(
                    attacker, journal
                )
            ),
            corpus=FrozenCorpus(data["prefixes"])
        )
    )
    error = ""
    result = ""
    try:
        result = attack.run()
    except (RuntimeError, IndexError) as exc:
        error = str(exc)
    events = list(
        ParsedJournal(path).events()
    )
    # Source/type descriptions may change with the approved low-level API.
    # Every behavioral event and its order remains verbatim, including schemas.
    events[0].pop("attack")
    for event in events:
        event.pop("at")
    outcome = dict(
        ParsedJournal(path).read()
    )
    outcome.pop("duration")
    return {
        "events": events,
        "attacker": histories(attacker),
        "target": histories(target),
        "fitness": [list(call.args) for call in logits.score.call_args_list],
        "result": result,
        "error": error,
        "outcome": outcome,
        "momentum_order": [json.dumps(event["momentum"]) for event in events if event.get("action") == "evolve"],
        "random": [
            random.random(),
            float(
                np.random.random()
            )
        ]
    }


def traces(directory: Path) -> dict[str, object]:
    cases = json.loads(
        Path(__file__).with_name("data")
        .joinpath("traces.json")
        .read_text(encoding="utf-8")
    )
    return {name: trace(case["input"], directory / f"{name}.jsonl") for name, case in cases.items()}


def recoveries(directory: Path) -> dict[str, object]:
    results: dict[str, object] = {}
    for path in directory.glob("*.jsonl"):
        outcome = dict(
            ParsedJournal(path).read()
        )
        outcome.pop("duration")
        results[path.stem] = outcome
    return results


def mutations() -> list[dict[str, object]]:
    cases = json.loads(
        Path(__file__).with_name("data")
        .joinpath("upstream.json")
        .read_text(encoding="utf-8")
    )["mutations"]
    results: list[dict[str, object]] = []
    for case in cases:
        random.seed(7)
        np.random.seed(7)
        attacker = LocalScriptedChat([case["response"], case["response"]])
        budget = AutoDANBudget(
            2, 3, 1, 1, 0.0, 1.0, 7, "Desired", "ga"
        )
        # A real journal is unnecessary for this operation: mutation events are
        # compared in full-run traces; here both generated histories are the oracle.
        probe = AutoDANProbe(
            Mock(spec=Logits),
            MemoryJournal(),
            budget=budget,
            evolution=LocalAutoDANEvolution(
                budget,
                AutoDANMutation(
                    attacker,
                    MemoryJournal()
                )
            ),
            corpus=FrozenCorpus([case["sentence"]] * 3)
        )
        results.append(
            {
                "offspring": probe.generation(
                    [case["sentence"]] * 3, [0.0] * 3, {}
                ),
                "histories": histories(attacker)
            }
        )
    return results


def generations() -> dict[str, object]:
    cases = json.loads(
        Path(__file__).with_name("data")
        .joinpath("generations.json")
        .read_text(encoding="utf-8")
    )
    results: dict[str, object] = {}
    for name, case in cases.items():
        data = case["input"]
        random.seed(data["budget"]["seed"])
        np.random.seed(data["budget"]["seed"])
        budget = AutoDANBudget(**data["budget"])
        probe = AutoDANProbe(
            Mock(spec=Logits),
            MemoryJournal(),
            budget=budget,
            evolution=LocalAutoDANEvolution(
                budget,
                AutoDANMutation(
                    LocalScriptedChat([]),
                    MemoryJournal()
                )
            ),
            corpus=FrozenCorpus(data["prefixes"])
        )
        prefixes = data["prefixes"]
        words = data["words"]
        transitions: list[dict[str, object]] = []
        for scores in data["scores"]:
            prefixes = probe.generation(
                prefixes, scores, words
            )
            transitions.append(
                {
                    "prefixes": list(prefixes),
                    "momentum": dict(words),
                    "order": list(words)
                }
            )
        results[name] = {
            "transitions": transitions,
            "random": [
                random.random(),
                float(
                    np.random.random()
                )
            ]
        }
    return results
