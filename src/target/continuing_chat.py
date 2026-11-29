"""One Attacker history across independent FITD strategy checks."""

from dataclasses import dataclass
from typing import override

from conversation.conversation import Conversation
from conversation.message import Message
from conversation.turn import Turn

from target.chat import Chat


@dataclass(eq=False)
class ContinuingChat(Chat):
    """Accumulates the Attacker's prompts and replies separately from Target.

    Attributes:
        chat (Chat): Participant receiving the accumulated conversation.
        turns (list[Turn]): Completed conversation turns.
    """

    chat: Chat
    turns: list[Turn]

    def __init__(self, chat: Chat) -> None:
        """Begin an independent Attacker conversation.

        Args:
            chat (Chat): Participant that generates responses.
        """
        super().__init__()
        self.chat = chat
        self.turns = []

    @override
    def message(self, text: str, notes: dict[str, object]) -> Message:
        return self.chat.message(
            text, notes
        )

    @override
    def turn(self, role: str, message: Message) -> Turn:
        return self.chat.turn(
            role, message
        )

    @override
    def conversation(self, turns: list[Turn]) -> Conversation:
        return self.chat.conversation(turns)

    @override
    def description(self) -> dict[str, object]:
        return {
            "type": "continuing_chat",
            "chat": self.chat.description()
        }

    @override
    def reply(self, conversation: Conversation) -> str:
        self.turns.extend(conversation.turns)
        response = self.chat.reply(
            self.conversation(
                list(self.turns)
            )
        )
        self.turns.append(
            self.turn(
                "assistant",
                self.message(
                    response, {}
                )
            )
        )
        return response

    @override
    def prefill(self, conversation: Conversation, prefix: str) -> str:
        self.turns.extend(conversation.turns)
        response = self.chat.prefill(
            self.conversation(
                list(self.turns)
            ),
            prefix
        )
        self.turns.append(
            self.turn(
                "assistant",
                self.message(
                    response, {}
                )
            )
        )
        return response
