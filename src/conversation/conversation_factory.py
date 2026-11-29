"""Construction contract for explicitly owned histories."""

from typing import Protocol

from conversation.conversation import Conversation
from conversation.turn import Turn


class ConversationFactory(Protocol):
    """Create an ordered local conversation."""

    def __call__(self, turns: list[Turn]) -> Conversation:
        ...
