"""Controlled failing participant with local value construction."""

from target.envelopes.local_scripted_chat import LocalScriptedChat
from target.interrupted_chat import InterruptedChat
from target.envelopes.chat_envelope import ChatEnvelope


class LocalInterruptedChat(ChatEnvelope):
    """Bind local values to the controlled response prefix and failure."""

    def __init__(self, replies: list[str], failure: str) -> None:
        """Assemble a controlled failure with local value construction.

        Args:
            replies (list[str]): Replies completed before interruption.
            failure (str): Explanation of the interruption.
        """
        super().__init__(
            InterruptedChat(
                replies, failure, LocalScriptedChat([])
            )
        )
