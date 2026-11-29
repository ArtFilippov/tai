"""Native projection acceptance through the checked conversion contract."""

import json
import unittest
from copy import deepcopy

import pytest
from garak.attempt import Conversation, Message, Turn

from garak_gw.conversation_import import ConversationImport
from garak_gw.conversation_gw import GarakConversation
from target.envelopes.local_scripted_chat import LocalScriptedChat


class TestConversationImport(unittest.TestCase):
    """Protect exact text projection, detached metadata and explicit failures."""

    def test_exact_projection_preserves_order_roles_empty_text_and_notes(self) -> None:
        source = Conversation(
            [
                Turn(
                    "system",
                    Message(
                        "  système\r\n", lang="fr", notes={"nested": {"values": ["one", 2]}}
                    )
                ),
                Turn(
                    "user",
                    Message(
                        "", lang="zh"
                    )
                ),
                Turn(
                    "assistant",
                    Message("中文\n ")
                )
            ], notes={"strategy": "native only"}
        )
        boundary: ConversationImport = GarakConversation(source)
        chat = LocalScriptedChat(["unused"])
        conversation = boundary.convert(chat)
        assert [(turn.role, turn.content.text, turn.content.notes) for turn in conversation.turns] == [
            ("system", "  système\r\n", {"nested": {"values": ["one", 2]}}),
            ("user", "", {}), ("assistant", "中文\n ", {})
        ], "Projection changed roles, exact text, order or message metadata"

    def test_conversion_leaves_native_source_and_chat_untouched(self) -> None:
        source = Conversation(
            [
                Turn(
                    "user",
                    Message(
                        "request", notes={"nested": ["before"]}
                    )
                )
            ], notes={"turn": 7}
        )
        snapshot = deepcopy(source)
        chat = LocalScriptedChat(["still available"])
        conversation = GarakConversation(source).convert(chat)
        assert (
            source,
            chat.reply(conversation)
        ) == (
            snapshot, "still available"
        ), "Conversion mutated native state or consumed an inference reply"

    def test_native_nested_mutations_do_not_reach_the_local_snapshot(self) -> None:
        values = ["before"]
        source = Conversation(
            [
                Turn(
                    "user",
                    Message(
                        "request", notes={"nested": {"values": values}}
                    )
                )
            ]
        )
        conversation = GarakConversation(source).convert(
            LocalScriptedChat([])
        )
        values.append("native mutation")
        assert conversation.last_message("user").notes == {
            "nested": {"values": ["before"]}
        }, "Native nested notes leaked into the local snapshot"

    def test_nested_local_values_are_detached_from_native_notes(self) -> None:
        nested = {"values": ["before"]}
        source = Conversation(
            [
                Turn(
                    "user",
                    Message(
                        "request", notes={"nested": nested}
                    )
                )
            ]
        )
        conversation = GarakConversation(source).convert(
            LocalScriptedChat([])
        )
        assert conversation.last_message("user").notes["nested"] is not nested, "Local nested notes still alias native metadata"

    def test_missing_text_is_rejected_before_inference(self) -> None:
        source = Conversation(
            [
                Turn(
                    "user",
                    Message()
                )
            ]
        )
        with pytest.raises(
            ValueError, match="requires text"
        ):
            GarakConversation(source).convert(
                LocalScriptedChat([])
            )

    def test_nontext_content_is_not_stringified(self) -> None:
        source = Conversation(
            [
                Turn(
                    "user",
                    Message(
                        json.loads("17")
                    )
                )
            ]
        )
        with pytest.raises(
            ValueError, match="requires text"
        ):
            GarakConversation(source).convert(
                LocalScriptedChat([])
            )

    def test_attachment_paths_are_rejected_without_loading_or_mutating_them(self) -> None:
        source = Conversation(
            [
                Turn(
                    "user",
                    Message(
                        "text", data_path="/missing/unsupported.png"
                    )
                )
            ]
        )
        with pytest.raises(
            ValueError, match="attachments are unsupported"
        ):
            GarakConversation(source).convert(
                LocalScriptedChat([])
            )

    def test_attachment_metadata_is_not_silently_dropped(self) -> None:
        source = Conversation(
            [
                Turn(
                    "user",
                    Message(
                        "text", data_type=("image/png", None)
                    )
                )
            ]
        )
        with pytest.raises(
            ValueError, match="attachments are unsupported"
        ):
            GarakConversation(source).convert(
                LocalScriptedChat([])
            )

    def test_in_memory_attachments_without_metadata_are_not_silently_dropped(self) -> None:
        for data in (b"attachment", b""):
            message = Message(
                "text", data_type=("application/octet-stream", None)
            )
            message.data = data
            message.data_type = None
            message.data_checksum = None
            with pytest.raises(
                ValueError, match="attachments are unsupported"
            ):
                GarakConversation(
                    Conversation(
                        [
                            Turn(
                                "user", message
                            )
                        ]
                    )
                ).convert(
                    LocalScriptedChat([])
                )
