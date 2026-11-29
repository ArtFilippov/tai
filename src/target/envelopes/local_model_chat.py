"""Model-backed participant assembled with local conversation values."""

from conversation.ordered_conversation import OrderedConversation
from conversation.role_turn import RoleTurn
from conversation.text_message import TextMessage
from target.model import Model
from target.model_chat import ModelChat
from target.envelopes.chat_envelope import ChatEnvelope


class LocalModelChat(ChatEnvelope):
    """Bind the local value factories to a shared history-free model."""

    def __init__(self, model: Model) -> None:
        """Assemble a model-backed participant with deferred value factories.

        Args:
            model (Model): Shared history-free model.
        """
        super().__init__(
            ModelChat(
                model,
                lambda text, notes: TextMessage(text, notes),
                lambda role, message: RoleTurn(role, message),
                lambda turns: OrderedConversation(turns)
            )
        )
