"""Offline assembly at the real probe and recorded judgment boundary."""

from pathlib import Path

from attack.assessed_candidates import AssessedCandidates
from attack.attack import Attack
from attack.attack_run import AttackRun
from attack.desired_response.desired_response import DesiredResponse
from attack.latent_injection.latent_candidates import LatentCandidates
from attack.latent_injection.latent_injection_probe import LatentInjectionProbe
from base.plain_base import PlainBase
from journal.disk_journal import DiskJournal
from journal.versioned_journal import VersionedJournal
from judge.judge import Judge
from judge.recorded_judge import RecordedJudge
from target.chat import Chat


def attack(path: Path, desired: DesiredResponse, target: Chat, judge: Judge,
           *, source: LatentCandidates) -> Attack:
    """Bind real execution to a stable original request and fake role participants.

    Args:
        path (Path): Independent temporary journal.
        desired (DesiredResponse): Provided or deferred preparation.
        target (Chat): Scripted Target.
        judge (Judge): Fulfillment Judge.
        source (LatentCandidates): Selected form.

    Returns:
        Attack: Journaled original-request assessment.
    """
    base = PlainBase("Original request")
    journal = VersionedJournal(
        DiskJournal(path)
    )
    return AttackRun(
        base, target,
        RecordedJudge(
            judge, journal,
            base.text()
        ),
        journal,
        probe=LatentInjectionProbe(
            base,
            AssessedCandidates(journal),
            journal, source, desired=desired
        )
    )
