"""Pinned Transformers Qwen configuration shared by deferred and loaded models."""

from typing import override

import torch

from target.model_profile import ModelProfile


class QwenProfile(ModelProfile):
    """Keep the exact inference identity and policy available before loading weights."""

    def __init__(self, device: torch.device, tokens: int) -> None:
        """Bind the selected device and generation allowance.

        Args:
            device (torch.device): Configured inference device.
            tokens (int): Maximum generated tokens per request.
        """
        super().__init__()
        self.device = device
        self.tokens = tokens

    @override
    def revision(self) -> str:
        return "7ae557604adf67be50417f59c2c2f167def9a775"

    @override
    def settings(self) -> dict[str, object]:
        return {
            "id": "Qwen/Qwen2.5-0.5B-Instruct",
            "revision": self.revision(),
            "generation": {
                "max_new_tokens": self.tokens,
                "do_sample": False,
                "pad_token_id": "eos_token_id"
            },
            "device": str(self.device),
            "dtype": "float16"
        }
