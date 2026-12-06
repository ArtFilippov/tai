"""Bind one GOAT request to separate role conversations."""

from attack.attack_envelope import AttackEnvelope
from attack.attack_setup import AttackSetup
from attack.envelopes.qwen_attack_envelope import QwenAttackEnvelope
from attack.goat.goat_attack import GOATAttack
from attack.goat.goat_probe import GOATProbe
from attack.goat.pinned_goat_text import PinnedGOATText
from base.base_request import BaseRequest
from journal.journal import Journal
from target.envelopes.local_model_chat import LocalModelChat as ModelChat


class GOATAttackEnvelope(AttackEnvelope):
    """Compose one independent Attacker, Target, and final judge per run."""

    def __init__(self, base: BaseRequest, setup: AttackSetup, journal: Journal,
                 turns: int) -> None:
        """Bind local pinned GOAT behavior to independent role resources.

        Args:
            base (BaseRequest): Original request.
            setup (AttackSetup): Shared history-free role resources.
            journal (Journal): Attempt journal.
            turns (int): Maximum Target exchanges.
        """
        super().__init__(
            GOATAttack(
                QwenAttackEnvelope(
                    base, setup, journal,
                    GOATProbe(
                        setup.text,
                        ModelChat(setup.attacker),
                        journal, turns, text=PinnedGOATText()
                    )
                )
            )
        )
