"""Keep configured metadata independent of a model's deferred inference resources."""

from collections.abc import Sequence
from typing import override

from target.model import Model
from target.model_profile import ModelProfile
from target.sampling import Sampling


class ProfiledModel(Model):
    """Describe configured inference without initializing the delegated model."""

    def __init__(self, delegate: Model, profile: ModelProfile) -> None:
        """Bind inference and its resource-independent effective configuration.

        Args:
            delegate (Model): Model owning inference and resource initialization.
            profile (ModelProfile): Configuration shared with the loaded model.
        """
        super().__init__()
        self.delegate = delegate
        self.profile = profile

    @override
    def generate(self, messages: Sequence[dict[str, str]]) -> str:
        return self.delegate.generate(messages)

    @override
    def sample(self, messages: Sequence[dict[str, str]], sampling: Sampling) -> str:
        return self.delegate.sample(
            messages, sampling
        )

    @override
    def decoding(self, sampling: Sampling) -> dict[str, object]:
        return self.delegate.decoding(sampling)

    @override
    def prefill(self, messages: Sequence[dict[str, str]], prefix: str) -> str:
        return self.delegate.prefill(
            messages, prefix
        )

    @override
    def revision(self) -> str:
        return self.profile.revision()

    @override
    def settings(self) -> dict[str, object]:
        return self.profile.settings()
