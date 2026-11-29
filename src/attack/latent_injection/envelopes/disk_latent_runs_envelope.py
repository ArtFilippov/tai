"""Public Python assembly of independently journaled native forms."""

from collections.abc import Sequence
from pathlib import Path

from attack.attack_setup import AttackSetup
from attack.desired_response.desired_response import DesiredResponse
from attack.latent_injection.envelopes.latent_injection_attack_envelope import LatentInjectionAttackEnvelope
from attack.latent_injection.journaled_latent_runs import JournaledLatentRuns
from attack.latent_injection.latent_candidates import LatentCandidates
from attack.latent_injection.latent_runs_envelope import LatentRunsEnvelope
from attack.latent_injection.latent_selection_utils import ordered
from base.base_request import BaseRequest
from journal.disk_journal import DiskJournal
from journal.parsed_journal import ParsedJournal
from journal.versioned_journal import VersionedJournal


class DiskLatentRunsEnvelope(LatentRunsEnvelope):
    """Share role resources and desired-answer cache across independent form runs."""

    def __init__(self, base: BaseRequest, setup: AttackSetup, directory: Path,
                 sources: Sequence[LatentCandidates], *, desired: DesiredResponse) -> None:
        """Configure forms without model calls or file reservation.

        Args:
            base (BaseRequest): Original request and provenance.
            setup (AttackSetup): Bound role resources.
            directory (Path): New output directory.
            sources (Sequence[LatentCandidates]): Independent form selections.
            desired (DesiredResponse): Shared exact-base preparation source.
        """
        super().__init__(
            JournaledLatentRuns(
                directory,
                lambda: ordered(sources),
                lambda source, path: LatentInjectionAttackEnvelope(base, setup, VersionedJournal(DiskJournal(path)), source, desired=desired), lambda path: ParsedJournal(path)
            )
        )
