"""Deferred independent native form attack construction."""

from pathlib import Path
from typing import Protocol

from attack.attack import Attack
from attack.latent_injection.latent_candidates import LatentCandidates


class LatentFactory(Protocol):
    """Bind one native source to its independent reserved journal."""

    def __call__(self, source: LatentCandidates, path: Path) -> Attack:
        ...
