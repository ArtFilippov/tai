"""Explicit local history behavior through the conversation contract."""

import unittest

import pytest

from conversation.conversation import Conversation
from conversation.ordered_conversation import OrderedConversation
from conversation.role_turn import RoleTurn
from conversation.text_message import TextMessage


class TestOrderedConversation(unittest.TestCase):
    """Protect ordered history and role-specific message selection."""

    def test_last_message_selects_the_latest_matching_role(self) -> None:
        conversation: Conversation = OrderedConversation(
            [
                RoleTurn(
                    "user",
                    TextMessage(
                        "first", {}
                    )
                ),
                RoleTurn(
                    "assistant",
                    TextMessage(
                        "reply", {}
                    )
                ),
                RoleTurn(
                    "user",
                    TextMessage(
                        "", {"nested": {"items": [1, "two"]}}
                    )
                )
            ]
        )
        assert (
            conversation.last_message("user").text,
            conversation.last_message("user").notes
        ) == (
            "", {"nested": {"items": [1, "two"]}}
        ), "The latest empty message or its nested notes were lost"

    def test_absent_role_is_not_an_empty_message(self) -> None:
        conversation: Conversation = OrderedConversation(
            [
                RoleTurn(
                    "user",
                    TextMessage(
                        "", {}
                    )
                )
            ]
        )
        with pytest.raises(
            ValueError, match="No message for role: assistant"
        ):
            conversation.last_message("assistant")
