"""Configured model identity and settings independent of resource initialization."""

from typing import Protocol


class ModelProfile(Protocol):
    """Describe the effective configuration without loading inference resources."""

    def revision(self) -> str:
        ...

    def settings(self) -> dict[str, object]:
        ...
