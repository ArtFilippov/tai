"""Checked contract for source-bound native history projection."""

from typing import Protocol

from conversation.conversation import Conversation
from target.chat import Chat


class ConversationImport(Protocol):
    """Project a bound source through a participant's local value factories."""

    def convert(self, chat: Chat) -> Conversation:
        ...
