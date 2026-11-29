"""Local value factories and retained scripted histories."""

import unittest

from conversation.conversation import Conversation
from conversation.message import Message
from conversation.turn import Turn
from target.continuing_chat import ContinuingChat
from target.envelopes.local_scripted_chat import LocalScriptedChat


class TestScriptedChat(unittest.TestCase):
    """Exercise value construction through the public participant contract."""

    def test_factory_preserves_exact_text_and_nested_metadata(self) -> None:
        chat = ContinuingChat(
            LocalScriptedChat([])
        )
        message: Message = chat.message(
            "  中文\r\n", {"nested": {"items": ["", 2]}}
        )
        turn: Turn = chat.turn(
            "user", message
        )
        conversation: Conversation = chat.conversation([turn])
        assert (
            conversation.turns[0].role,
            conversation.last_message("user").text,
            message.notes
        ) == (
            "user", "  中文\r\n", {"nested": {"items": ["", 2]}}
        ), "Participant factories changed text, role or nested notes"

    def test_transcript_retains_the_supplied_local_history(self) -> None:
        chat = LocalScriptedChat([" suffix"])
        conversation = chat.conversation(
            [
                chat.turn(
                    "user",
                    chat.message(
                        "request", {}
                    )
                )
            ]
        )
        _ = chat.prefill(
            conversation, "Opening"
        )
        conversation.turns.append(
            chat.turn(
                "assistant",
                chat.message(
                    "caller addition", {}
                )
            )
        )
        assert chat.transcript(0) is conversation, "The scripted transcript stopped retaining its supplied history"
