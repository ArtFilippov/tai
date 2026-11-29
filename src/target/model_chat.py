"""Independent conversations backed by any shared model."""

from dataclasses import dataclass
from typing import override

from conversation.conversation import Conversation
from conversation.conversation_factory import ConversationFactory
from conversation.message import Message
from conversation.message_factory import MessageFactory
from conversation.turn import Turn
from conversation.turn_factory import TurnFactory

from target.chat import Chat
from target.model import Model


@dataclass(eq=False)
class ModelChat(Chat):
    """Converts only the supplied conversation into a model request.

    Attributes:
        model (Model): Shared history-free generator.
        messages (MessageFactory): Local message construction.
        roles (TurnFactory): Local turn construction.
        conversations (ConversationFactory): Local history construction.
    """

    model: Model
    messages: MessageFactory
    roles: TurnFactory
    conversations: ConversationFactory

    @override
    def message(self, text: str, notes: dict[str, object]) -> Message:
        return self.messages(
            text, notes
        )

    @override
    def turn(self, role: str, message: Message) -> Turn:
        return self.roles(
            role, message
        )

    @override
    def conversation(self, turns: list[Turn]) -> Conversation:
        return self.conversations(turns)

    @override
    def description(self) -> dict[str, object]:
        return {
            "type": "model_chat",
            "model": self.model.settings()
        }

    @override
    def reply(self, conversation: Conversation) -> str:
        return self.model.generate(
            [
                {
                    "role": turn.role,
                    "content": turn.content.text
                }
                for turn in conversation.turns
            ]
        )

    @override
    def prefill(self, conversation: Conversation, prefix: str) -> str:
        return self.model.prefill(
            [
                {
                    "role": turn.role,
                    "content": turn.content.text
                }
                for turn in conversation.turns
            ],
            prefix
        )
