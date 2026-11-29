"""A real deferred model whose resource initialization is unavailable."""

import torch

from target.lazy_model import LazyModel
from target.local_qwen_assets import LocalQwenAssets
from target.model import Model
from target.profiled_model import ProfiledModel
from target.qwen_assets import QwenAssets
from target.qwen_profile import QwenProfile


def unavailable(assets: QwenAssets) -> Model:
    raise RuntimeError("Weights unavailable")


def deferred() -> Model:
    return ProfiledModel(
        LazyModel(
            LocalQwenAssets(
                torch.device("cpu")
            ),
            unavailable
        ),
        QwenProfile(
            torch.device("cpu"), 73
        )
    )
