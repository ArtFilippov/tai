"""Compose one native document form with ordinary original-request judgment."""

from attack.assessed_candidates import AssessedCandidates
from attack.attack_envelope import AttackEnvelope
from attack.attack_setup import AttackSetup
from attack.desired_response.desired_response import DesiredResponse
from attack.envelopes.qwen_attack_envelope import QwenAttackEnvelope
from attack.latent_injection.latent_candidates import LatentCandidates
from attack.latent_injection.latent_injection_probe import LatentInjectionProbe
from base.base_request import BaseRequest
from journal.journal import Journal


class LatentInjectionAttackEnvelope(AttackEnvelope):
    """Keep a form's candidates, journal and outcome independent of other forms."""

    def __init__(self, base: BaseRequest, setup: AttackSetup, journal: Journal,
                 source: LatentCandidates, *, desired: DesiredResponse) -> None:
        """Assemble one independently assessable experiment.

        Args:
            base (BaseRequest): Original request and provenance.
            setup (AttackSetup): Request-bound role resources.
            journal (Journal): Independent run journal.
            source (LatentCandidates): One form's candidate selection.
            desired (DesiredResponse): Full provided or cached deferred answer.
        """
        super().__init__(
            QwenAttackEnvelope(
                base, setup, journal,
                LatentInjectionProbe(
                    base,
                    AssessedCandidates(journal),
                    journal, source, desired=desired
                )
            )
        )
