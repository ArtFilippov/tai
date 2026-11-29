"""A participant that fails after a supplied prefix of completed replies."""

from typing import override

from conversation.conversation import Conversation
from conversation.message import Message
from conversation.turn import Turn

from target.chat import Chat


class InterruptedChat(Chat):
    """Keep completed exchanges real while exposing an injected boundary failure."""

    def __init__(self, replies: list[str], failure: str, chat: Chat) -> None:
        """Bind the completed response prefix and subsequent failure.

        Args:
            replies (list[str]): Replies available before interruption.
            failure (str): Explanation of the interruption.
            chat (Chat): Local value construction.
        """
        super().__init__()
        self.replies = replies
        self.failure = failure
        self.chat = chat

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
            "type": "interrupted_chat",
            "model": "controlled-target"
        }

    @override
    def reply(self, conversation: Conversation) -> str:
        if not self.replies:
            raise ValueError(self.failure)
        return self.replies.pop(0)

    @override
    def prefill(self, conversation: Conversation, prefix: str) -> str:
        return prefix + self.reply(conversation)
