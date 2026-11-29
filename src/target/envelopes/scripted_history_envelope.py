"""Forward scripted participant operations and transcript inspection."""

from typing import override

from conversation.conversation import Conversation
from conversation.message import Message
from conversation.turn import Turn
from target.scripted_history import ScriptedHistory


class ScriptedHistoryEnvelope(ScriptedHistory):
    """Preserve the observable scripted history boundary around a delegate."""

    def __init__(self, delegate: ScriptedHistory) -> None:
        """Bind the scripted participant receiving every operation.

        Args:
            delegate (ScriptedHistory): Composed participant and transcript.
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

    @override
    def transcript(self, index: int) -> Conversation:
        return self.delegate.transcript(index)

    @property
    @override
    def histories(self) -> list[Conversation]:
        return self.delegate.histories

    @property
    @override
    def prefixes(self) -> list[str]:
        return self.delegate.prefixes
