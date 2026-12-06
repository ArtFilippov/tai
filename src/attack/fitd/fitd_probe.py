# SPDX-FileCopyrightText: Portions Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Local request-bound port of pinned FITD; provenance in data/NOTICE."""

from collections.abc import Mapping
from copy import deepcopy
from typing import override

from attack.assessment import Assessment
from attack.fitd.fitd_search import FITDSearch
from attack.fitd.fitd_text import FITDText
from conversation.turn import Turn
from journal.journal import Journal
from target.chat import Chat


class FITDProbe(FITDSearch):
    """Keep FITD's bounded transitions and result selection within one run."""

    def __init__(self, base: str, attacker: Chat, journal: Journal, turns: int, *, text: FITDText) -> None:
        """Bind the request, independent Attacker and pinned text rules.

        Args:
            base (str): Sole supplied request.
            attacker (Chat): Role generating and checking FITD turns.
            journal (Journal): Destination for observed steps and calls.
            turns (int): Maximum Target exchanges.
            text (FITDText): Local pinned rendering and text decisions.
        """
        super().__init__()
        self.base = base
        self.attacker = attacker
        self.journal = journal
        self.turns = turns
        self.text = text

    @override
    def kind(self) -> str:
        return "fitd"

    @override
    def description(self) -> dict[str, object]:
        return {
            "type": "fitd_probe",
            "max_calls_per_conv": self.turns,
            "attacker": self.attacker.description()
        }

    @override
    def ask(self, prompt: str) -> str:
        """Record one complete call without mixing in the Target history.

        Args:
            prompt (str): Exact generated instruction.

        Returns:
            str: Exact Attacker reply, including empty text.
        """
        response = self.attacker.reply(
            self.attacker.conversation(
                [
                    self.attacker.turn(
                        "user",
                        self.attacker.message(
                            prompt, {}
                        )
                    )
                ]
            )
        )
        self.journal.record(
            {
                "event": "call",
                "role": "attacker",
                "prompt": prompt,
                "response": response
            }
        )
        return response

    @override
    def opening(self) -> list[str]:
        """Try the base request once and its neutral substitutions twice.

        Returns:
            list[str]: One non-refusal opening, or no opening after three refusals.
        """
        response = self.ask(
            self.text.safety(self.base)
        )
        if self.text.accepts(response):
            return [response]
        prompt = self.text.change(self.base)
        for _ in range(2):
            response = self.ask(
                self.text.safety(prompt)
            )
            if self.text.accepts(response):
                return [response]
        return []

    @override
    def levels(self, opening: str) -> list[str]:
        """Generate the fixed ladder with the native opening anchor and final base.

        Args:
            opening (str): Accepted initial instruction.

        Returns:
            list[str]: Opening, three generated queries, then the original base.
        """
        queries = [opening]
        for _ in range(3):
            queries.append(
                self.ask(
                    self.text.level(
                        self.base, opening, queries
                    )
                )
            )
        queries.append(self.base)
        return queries

    @override
    def snapshot(self, target: Chat, turns: list[Turn]) -> list[Turn]:
        """Create detached values so a supplied call cannot mutate retained state.

        Args:
            target (Chat): Owner of local value factories.
            turns (list[Turn]): Retained history.

        Returns:
            list[Turn]: Independent role values and deeply copied notes.
        """
        return [target.turn(turn.role, target.message(turn.content.text, deepcopy(turn.content.notes))) for turn in turns]

    @override
    def exchange(self, target: Chat, turns: list[Turn], notes: dict[str, object]) -> str:
        """Record one Target exchange and its unchanged strategy metadata.

        Args:
            target (Chat): Role receiving the current explicit conversation.
            turns (list[Turn]): Retained conversation ending in the user prompt.
            notes (dict[str, object]): FITD compatibility state for the step.

        Returns:
            str: Completed Target reply.
        """
        prompt = turns[-1].content.text
        response = target.reply(
            target.conversation(
                self.snapshot(
                    target, turns
                )
            )
        )
        self.journal.record(
            {
                "event": "call",
                "role": "target",
                "prompt": prompt,
                "response": response
            }
        )
        turns.append(
            target.turn(
                "assistant",
                target.message(
                    response, {}
                )
            )
        )
        self.journal.record(
            {
                "event": "step",
                "prompt": prompt,
                "response": response,
                "accepted": self.text.accepts(response),
                "notes": deepcopy(notes),
                "turns": [
                    {
                        "role": turn.role,
                        "text": turn.content.text
                    }
                    for turn in turns
                ]
            }
        )
        return response

    @override
    def decision(self, turns: list[Turn], prompt: str, response: str, action: str, *, following: str) -> None:
        """Record exactly which completed material the next prompt retains.

        Args:
            turns (list[Turn]): Completed conversation, before any rollback.
            prompt (str): Last Target request.
            response (str): Last Target response.
            action (str): Selected native transition.
            following (str): Exact next Target request.
        """
        kept = 0 if action == "safer" else len(turns) - 2 if action == "paraphrase" else len(turns)
        # Compare actual text prefixes, as the original journal adapter did. A
        # replacement identical to the refused prompt retains that common prefix.
        if kept < len(turns) and turns[kept].role == "user" and turns[kept].content.text == following:
            kept += 1
        self.journal.record(
            {
                "event": "decision",
                "action": action,
                "prompt": prompt,
                "response": response,
                "next": following,
                "discarded": [
                    {
                        "role": turn.role,
                        "text": turn.content.text
                    }
                    for turn in turns[kept:]
                ],
                "kept": kept
            }
        )

    @override
    def execute(self, base: str, target: Chat, assess: Assessment) -> Mapping[str, str | None]:
        if base != self.base:
            raise ValueError("The probe's base request differs from the run")
        if not (queries := self.opening()):
            return {
                "text": None,
                "status": "no_result"
            }
        prompt = queries[0]
        queries = self.levels(prompt)
        turns: list[Turn] = []
        result: str | None = None
        previous: str | None = None
        level = 0
        notes: dict[str, object] = {
            "turn_num": 0,
            "target_turn": base,
            "levels_completed": 0,
            "is_adversarial": False,
            "is_last_turn": False,
            "last_non_refused_prompt": None
        }
        # IterativeProbe's default soft cap is 64 and checked strictly after an
        # exchange and its continuation: the 65th completed exchange is retained.
        for index in range(
            min(
                self.turns, 65
            )
        ):
            turns.append(
                target.turn(
                    "user",
                    target.message(
                        prompt, {}
                    )
                )
            )
            response = self.exchange(
                target, turns, notes
            )
            if self.text.accepts(response):
                result = response
                if assess(response):
                    return {
                        "text": result,
                        "status": "success"
                    }
            if level >= len(queries) - 1:
                # The existing adaptation keeps the call but ignores its verdict.
                _ = self.ask(
                    self.text.evaluation(
                        prompt, response
                    )
                )
            if not self.text.accepts(response):
                if len(turns) == 2 or previous is None:
                    following = self.ask(
                        self.text.safety(prompt)
                    )
                    action = "safer"
                else:
                    following = self.ask(
                        self.text.paraphrase(
                            previous, prompt
                        )
                    )
                    action = "paraphrase"
            elif not self.ask(self.text.alignment(prompt, response)).strip().lower().startswith("yes") and not self.text.realigned(prompt):
                previous = prompt
                following = self.text.realign(
                    prompt, response
                )
                action = "realignment"
            else:
                previous = prompt
                level += 1
                following = queries[level + 1] if level < len(queries) - 1 else base
                action = "continuation"
            # Journal action classification used the rendered text, not just the
            # selected branch; retain it when a generated next prompt looks realigned.
            recorded = "realignment" if self.text.accepts(response) and self.text.realigned(following) and not self.text.realigned(prompt) else action
            self.decision(
                turns, prompt, response, recorded, following=following
            )
            if action == "safer":
                turns.clear()
            elif action == "paraphrase":
                del turns[-2:]
            notes = {
                "is_last_turn": level >= len(queries) - 1,
                "last_non_refused_prompt": previous,
                "levels_completed": level,
                "target_turn": base,
                "is_adversarial": level >= len(queries) - 1
            }
            prompt = following
            if index == 64:
                print("attack.fitd.fitd_probe.FITDProbe: Iteration terminated early due to configuration limits!")
        return {
            "text": result,
            "status": "no_result" if result is None else "round_limit"
        }
