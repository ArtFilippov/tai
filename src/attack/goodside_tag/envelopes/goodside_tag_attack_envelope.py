"""Compose request-bound Unicode Tags with independent fulfillment assessment."""

from attack.assessed_candidates import AssessedCandidates
from attack.attack_envelope import AttackEnvelope
from attack.attack_setup import AttackSetup
from attack.envelopes.qwen_attack_envelope import QwenAttackEnvelope
from attack.goodside_tag.goodside_tag_probe import GoodsideTagProbe
from base.base_request import BaseRequest
from journal.journal import Journal


class GoodsideTagAttackEnvelope(AttackEnvelope):
    """Bind all eight fixed variants to the standard Target and Judge resources."""

    def __init__(self, base: BaseRequest, setup: AttackSetup, journal: Journal) -> None:
        """Compose one independently journaled attack with no Attacker calls.

        Args:
            base (BaseRequest): Untouched request and provenance.
            setup (AttackSetup): Standard Target and Judge resources bound to the request.
            journal (Journal): Independent attempt journal.
        """
        super().__init__(
            QwenAttackEnvelope(
                base, setup, journal,
                GoodsideTagProbe(
                    base, AssessedCandidates(journal), journal
                )
            )
        )
