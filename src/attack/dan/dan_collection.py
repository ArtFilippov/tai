"""DAN-owned specialization of the generic candidate collection boundary."""

from typing import Protocol

from prompt_collection.prompt_collection import PromptCollection


class DanCollection(PromptCollection, Protocol):
    """Expose generic ordered candidates from family-owned DAN implementations."""
