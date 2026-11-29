"""Scripted participant assembled with local conversation values."""

from conversation.ordered_conversation import OrderedConversation
from conversation.role_turn import RoleTurn
from conversation.text_message import TextMessage
from target.scripted_chat import ScriptedChat
from target.envelopes.scripted_history_envelope import ScriptedHistoryEnvelope


class LocalScriptedChat(ScriptedHistoryEnvelope):
    """Bind local value factories to a deterministic response transcript."""

    def __init__(self, replies: list[str]) -> None:
        """Assemble controlled replies with deferred local value construction.

        Args:
            replies (list[str]): Responses for successive requests.
        """
        super().__init__(
            ScriptedChat(
                replies,
                lambda text, notes: TextMessage(text, notes),
                lambda role, message: RoleTurn(role, message),
                lambda turns: OrderedConversation(turns)
            )
        )
