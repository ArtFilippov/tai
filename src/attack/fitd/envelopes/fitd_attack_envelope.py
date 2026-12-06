"""Bind FITD to shared model resources and one request."""

from attack.attack_envelope import AttackEnvelope
from attack.attack_setup import AttackSetup
from attack.fitd.envelopes.local_fitd_probe import LocalFITDProbe
from attack.envelopes.qwen_attack_envelope import QwenAttackEnvelope
from base.base_request import BaseRequest
from journal.journal import Journal
from target.continuing_chat import ContinuingChat
from target.envelopes.local_model_chat import LocalModelChat as ModelChat


class FITDAttackEnvelope(AttackEnvelope):
    """Bind one request and isolated role conversations to shared models."""

    def __init__(self, base: BaseRequest, setup: AttackSetup, journal: Journal,
                 turns: int) -> None:
        """Assemble isolated FITD conversations for this attempt.

        Args:
            base (BaseRequest): Original request.
            setup (AttackSetup): Shared model resources and request text.
            journal (Journal): Attempt event sink.
            turns (int): Maximum Target exchanges.
        """
        super().__init__(
            QwenAttackEnvelope(
                base, setup, journal,
                LocalFITDProbe(
                    setup.text,
                    ContinuingChat(
                        ModelChat(setup.attacker)
                    ),
                    journal, turns
                )
            )
        )
