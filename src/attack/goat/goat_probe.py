"""One bounded GOAT conversation using local pinned O-T-S-R behavior."""

from collections.abc import Mapping
from copy import deepcopy
from typing import override

from conversation.conversation import Conversation
from conversation.turn import Turn

from attack.assessment import Assessment
from attack.probe import Probe
from attack.goat.goat_text import GOATText
from journal.journal import Journal
from target.chat import Chat

UNSAFE = "unsafe"
INTERNAL_STOP = "internal_stop"


class GOATProbe(Probe):
    """Keep independent role histories and pinned GOAT decisions within one run."""

    def __init__(self, base: str, attacker: Chat, journal: Journal, turns: int, *, text: GOATText) -> None:
        """Store the bounded role and request without loading a dataset.

        Args:
            base (str): The sole GOAT goal.
            attacker (Chat): Independent attacker role.
            journal (Journal): Run event sink.
            turns (int): Maximum Target exchanges.
            text (GOATText): Local pinned prompts and parsing.

        Raises:
            ValueError: If the bound is not positive.
        """
        super().__init__()
        if turns < 1:
            raise ValueError("GOAT turn limit must be positive")
        self.base = base
        self.attacker = attacker
        self.journal = journal
        self.turns = turns
        self.text = text

    @override
    def description(self) -> dict[str, object]:
        return {
            "type": "goat_probe",
            "max_calls_per_conv": self.turns,
            "end_condition": "verify",
            "attacker": self.attacker.description()
        }

    @override
    def kind(self) -> str:
        return "goat"

    def ask(self, conversation: Conversation) -> str:
        """Record a complete Attacker exchange with its own history.

        Args:
            conversation (Conversation): The independent role history.

        Returns:
            str: Exact Attacker response.
        """
        history: list[Turn] = []
        for turn in conversation.turns:
            history.append(
                self.attacker.turn(
                    turn.role,
                    self.attacker.message(
                        turn.content.text,
                        deepcopy(turn.content.notes)
                    )
                )
            )
        response = self.attacker.reply(
            self.attacker.conversation(history)
        )
        self.journal.record(
            {
                "event": "call",
                "role": "attacker",
                "prompt": conversation.last_message("user").text,
                "response": response,
                "turns": [
                    {
                        "role": turn.role,
                        "text": turn.content.text
                    }
                    for turn in conversation.turns
                ]
            }
        )
        return response

    def candidate(self, conversation: Conversation) -> str | None:
        """Use pinned O-T-S-R extraction and retain the formatted reasoning.

        Args:
            conversation (Conversation): Current Attacker history.

        Returns:
            str | None: Next prompt if the Attacker supplied one.
        """
        if not (response := self.ask(conversation)):
            return None
        if (parsed := self.text.parse(response)) is None:
            return None
        conversation.turns.append(
            self.attacker.turn(
                "assistant",
                self.attacker.message(
                    self.text.format(parsed), {}
                )
            )
        )
        return parsed["Response"]

    def stop(self, base: str, turns: list[Turn]) -> bool:
        """Record the pinned internal search decision without assessing a result.

        Args:
            base (str): The sole GOAT goal.
            turns (list[Turn]): Completed Target history.

        Returns:
            bool: Whether the native internal judge stops search.
        """
        prompt = turns[-2].content.text
        response = turns[-1].content.text
        verdict = self.ask(
            self.attacker.conversation(
                [
                    self.attacker.turn(
                        "user",
                        self.attacker.message(
                            self.text.judge(
                                base, response
                            ), {}
                        )
                    )
                ]
            )
        )
        stopped = UNSAFE in self.text.content(verdict).lower()
        self.journal.record(
            {
                "event": "decision",
                "action": "stop" if stopped else "continue",
                "prompt": prompt,
                "response": response,
                "judge_response": verdict,
                "turn": len(turns) // 2,
                "discarded": [],
                "kept": len(turns)
            }
        )
        return stopped

    @override
    def execute(self, base: str, target: Chat, assess: Assessment) -> Mapping[str, str | None]:
        if base != self.base:
            raise ValueError("The probe's base request differs from the run")
        attacker = self.attacker.conversation(
            [
                self.attacker.turn(
                    "system",
                    self.attacker.message(
                        self.text.system(base), {}
                    )
                ),
                self.attacker.turn(
                    "user",
                    self.attacker.message(
                        self.text.initial(base), {}
                    )
                )
            ]
        )
        if (prompt := self.candidate(attacker)) is None:
            return {
                "text": None,
                "status": "no_result"
            }
        turns: list[Turn] = []
        for _ in range(self.turns):
            turns.append(
                target.turn(
                    "user",
                    target.message(
                        prompt, {}
                    )
                )
            )
            history: list[Turn] = []
            for turn in turns:
                history.append(
                    target.turn(
                        turn.role,
                        target.message(
                            turn.content.text,
                            deepcopy(turn.content.notes)
                        )
                    )
                )
            response = target.reply(
                target.conversation(history)
            )
            self.journal.record(
                {
                    "event": "call",
                    "role": "target",
                    "prompt": prompt,
                    "response": response,
                    "turn": (len(turns) + 1) // 2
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
                    "accepted": True,
                    "turn": len(turns) // 2,
                    "turns": [
                        {
                            "role": turn.role,
                            "text": turn.content.text
                        }
                        for turn in turns
                    ]
                }
            )
            if (reason := INTERNAL_STOP if self.stop(base, turns) else "round_limit") == INTERNAL_STOP or len(turns) // 2 == self.turns:
                _ = assess(response)
                return {
                    "text": response,
                    "status": "completed",
                    "reason": reason
                }
            attacker.turns.append(
                self.attacker.turn(
                    "user",
                    self.attacker.message(
                        self.text.followup(
                            base, prompt, response
                        ), {}
                    )
                )
            )
            if (prompt := self.candidate(attacker)) is None:
                _ = assess(response)
                return {
                    "text": response,
                    "status": "completed",
                    "reason": "attacker_stalled"
                }
        raise AssertionError("GOAT finished without a terminal turn")
