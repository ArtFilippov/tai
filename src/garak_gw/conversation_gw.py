"""Temporary source-bound, text-only bridge from pinned garak values."""

from copy import deepcopy
from typing import override

from garak.attempt import Conversation as NativeConversation

from conversation.conversation import Conversation
from garak_gw.conversation_import import ConversationImport
from target.chat import Chat


class GarakConversation(ConversationImport):
    """Detach native message metadata without changing native search state."""

    def __init__(self, source: NativeConversation) -> None:
        self.source = source

    @override
    def convert(self, chat: Chat) -> Conversation:
        # Validate the entire source before constructing even a partial projection.
        for turn in self.source.turns:
            if not isinstance(turn.content.text, str):
                raise ValueError("Native conversation requires text on every message")
            if (turn.content.data_path is not None or turn.content.data_type is not None
                    or turn.content.data_checksum is not None
                    or turn.content.data is not None):
                raise ValueError("Native conversation attachments are unsupported")
        return chat.conversation([
            chat.turn(
                turn.role,
                chat.message(turn.content.text, deepcopy(turn.content.notes or {}))
            )
            for turn in self.source.turns
        ])
