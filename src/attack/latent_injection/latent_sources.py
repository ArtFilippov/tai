"""Deferred validation and canonical ordering of independent form sources."""

from collections.abc import Sequence
from typing import Protocol

from attack.latent_injection.latent_candidates import LatentCandidates


class LatentSources(Protocol):
    """Resolve the selected independent sources before reserving run artifacts."""

    def __call__(self) -> Sequence[LatentCandidates]:
        ...
