"""Deterministic conversation participant for weight-free runs."""

from dataclasses import dataclass
from typing import override

from conversation.conversation import Conversation
from conversation.conversation_factory import ConversationFactory
from conversation.message import Message
from conversation.message_factory import MessageFactory
from conversation.turn import Turn
from conversation.turn_factory import TurnFactory

from target.scripted_history import ScriptedHistory


@dataclass(eq=False)
class ScriptedChat(ScriptedHistory):
    """Replies in order while retaining the histories it was given.

    Attributes:
        replies (list[str]): Responses for successive requests.
        history (list[Conversation]): Conversations supplied to this role.
        openings (list[str]): Assistant openings supplied for prefilled requests.
        messages (MessageFactory): Local message construction.
        roles (TurnFactory): Local turn construction.
        conversations (ConversationFactory): Local history construction.
    """

    replies: list[str]
    history: list[Conversation]
    openings: list[str]
    messages: MessageFactory
    roles: TurnFactory
    conversations: ConversationFactory

    def __init__(self, replies: list[str], messages: MessageFactory, roles: TurnFactory, conversations: ConversationFactory) -> None:
        """Keep the provided replies in order.

        Args:
            replies (list[str]): Responses for successive requests.
            messages (MessageFactory): Local message construction.
            roles (TurnFactory): Local turn construction.
            conversations (ConversationFactory): Local history construction.
        """
        super().__init__()
        self.replies = replies
        self.history = []
        self.openings = []
        self.messages = messages
        self.roles = roles
        self.conversations = conversations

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
            "type": "scripted_chat",
            "replies": list(self.replies)
        }

    @override
    def reply(self, conversation: Conversation) -> str:
        self.history.append(conversation)
        return self.replies.pop(0)

    @override
    def prefill(self, conversation: Conversation, prefix: str) -> str:
        self.history.append(conversation)
        self.openings.append(prefix)
        return prefix + self.replies.pop(0)

    @override
    def transcript(self, index: int) -> Conversation:
        """Inspect one supplied conversation in a controlled test.

        Args:
            index (int): Position of the supplied conversation.

        Returns:
            Conversation: The exact supplied conversation.
        """
        return self.history[index]

    @property
    @override
    def histories(self) -> list[Conversation]:
        return self.history

    @property
    @override
    def prefixes(self) -> list[str]:
        return self.openings
