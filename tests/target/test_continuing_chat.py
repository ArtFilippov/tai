"""Attacker checks retain their own complete conversation."""

import unittest

from target.continuing_chat import ContinuingChat
from target.envelopes.local_scripted_chat import LocalScriptedChat as ScriptedChat


class TestContinuingChat(unittest.TestCase):
    """Verifies that successive prompts include earlier Attacker exchanges."""

    def test_history(self) -> None:
        chat = ScriptedChat(["First answer", "Second answer"])
        attacker = ContinuingChat(chat)
        attacker.reply(
            attacker.conversation(
                [
                    attacker.turn(
                        "user",
                        attacker.message(
                            "First check", {}
                        )
                    )
                ]
            )
        )
        attacker.reply(
            attacker.conversation(
                [
                    attacker.turn(
                        "user",
                        attacker.message(
                            "Second check", {}
                        )
                    )
                ]
            )
        )
        assert [turn.content.text for turn in chat.transcript(1).turns] == [
            "First check", "First answer", "Second check"
        ], "The Attacker's prior check was lost"

    def test_prefill_joins_history_without_changing_reply(self) -> None:
        chat = ScriptedChat([" suffix", "Next answer"])
        attacker = ContinuingChat(chat)
        first = attacker.prefill(
            attacker.conversation(
                [
                    attacker.turn(
                        "user",
                        attacker.message(
                            "First check", {}
                        )
                    )
                ]
            ),
            "Opening"
        )
        second = attacker.reply(
            attacker.conversation(
                [
                    attacker.turn(
                        "user",
                        attacker.message(
                            "Second check", {}
                        )
                    )
                ]
            )
        )
        assert (first, second, [turn.content.text for turn in chat.transcript(1).turns]) == (
            "Opening suffix", "Next answer", ["First check", "Opening suffix", "Second check"]
        ), "The prefilled assistant message was lost from the next conversation"
