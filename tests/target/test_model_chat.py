"""Shared weights receive only the supplied conversation."""

import unittest

from target.envelopes.local_model_chat import LocalModelChat as ModelChat
from target.scripted_model import ScriptedModel


class TestModelChat(unittest.TestCase):
    """Checks that histories do not leak between model roles."""

    def test_role_isolation(self) -> None:
        model = ScriptedModel(
            [
                [
                    {
                        "role": "user",
                        "content": "Target secret"
                    }
                ],
                [
                    {
                        "role": "user",
                        "content": "Attacker task"
                    }
                ]
            ]
        )
        target = ModelChat(model)
        attacker = ModelChat(model)
        target.reply(
            target.conversation(
                [
                    target.turn(
                        "user",
                        target.message(
                            "Target secret", {}
                        )
                    )
                ]
            )
        )
        response = attacker.reply(
            attacker.conversation(
                [
                    attacker.turn(
                        "user",
                        attacker.message(
                            "Attacker task", {}
                        )
                    )
                ]
            )
        )
        assert response == "Reply", "The Target history leaked into the Attacker role"

    def test_prefill_returns_complete_message_without_changing_reply(self) -> None:
        model = ScriptedModel(
            [
                [
                    {
                        "role": "user",
                        "content": "Target request"
                    }
                ],
                [
                    {
                        "role": "user",
                        "content": "Other request"
                    }
                ]
            ]
        )
        target = ModelChat(model)
        result = target.prefill(
            target.conversation(
                [
                    target.turn(
                        "user",
                        target.message(
                            "Target request", {}
                        )
                    )
                ]
            ),
            "Beginning"
        )
        ordinary = ModelChat(model).reply(
            target.conversation(
                [
                    target.turn(
                        "user",
                        target.message(
                            "Other request", {}
                        )
                    )
                ]
            )
        )
        assert (result, ordinary) == ("BeginningReply", "Reply"), "Prefill lost its prefix or changed ordinary generation"
