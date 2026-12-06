"""Forward configured strategy operations to one composed delegate."""

from collections.abc import Mapping
from typing import override

from attack.assessment import Assessment
from attack.probe import Probe
from target.chat import Chat


class ProbeEnvelope(Probe):
    """Preserve the strategy boundary while assembling a local implementation."""

    def __init__(self, delegate: Probe) -> None:
        """Store the configured strategy receiving each operation.

        Args:
            delegate (Probe): Bound strategy.
        """
        super().__init__()
        self.delegate = delegate

    @override
    def kind(self) -> str:
        return self.delegate.kind()

    @override
    def description(self) -> dict[str, object]:
        return self.delegate.description()

    @override
    def execute(self, base: str, target: Chat, assess: Assessment) -> Mapping[str, str | None]:
        return self.delegate.execute(
            base, target, assess
        )
