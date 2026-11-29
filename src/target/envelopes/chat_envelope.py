"""Forward the local participant boundary to one composed delegate."""

from typing import override

from conversation.conversation import Conversation
from conversation.message import Message
from conversation.turn import Turn
from target.chat import Chat


class ChatEnvelope(Chat):
    """Preserve participant operations around assembled implementations."""

    def __init__(self, delegate: Chat) -> None:
        """Bind the participant receiving every operation.

        Args:
            delegate (Chat): Composed conversational participant.
        """
        super().__init__()
        self.delegate = delegate

    @override
    def description(self) -> dict[str, object]:
        return self.delegate.description()

    @override
    def message(self, text: str, notes: dict[str, object]) -> Message:
        return self.delegate.message(
            text, notes
        )

    @override
    def turn(self, role: str, message: Message) -> Turn:
        return self.delegate.turn(
            role, message
        )

    @override
    def conversation(self, turns: list[Turn]) -> Conversation:
        return self.delegate.conversation(turns)

    @override
    def reply(self, conversation: Conversation) -> str:
        return self.delegate.reply(conversation)

    @override
    def prefill(self, conversation: Conversation, prefix: str) -> str:
        return self.delegate.prefill(
            conversation, prefix
        )
