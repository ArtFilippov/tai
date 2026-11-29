"""Independent frozen upstream Doctor digests captured before stage 3."""

import json
from pathlib import Path


def reference(seed: int) -> list[str]:
    """Read the original ordered candidate hashes for the exact multiline fixture.

    Args:
        seed (int): Frozen native encoding seed.

    Returns:
        list[str]: Five expected upstream SHA-256 digests.
    """
    content: dict[str, list[str]] = json.loads(
        Path(__file__).with_name("data")
        .joinpath("golden.json")
        .read_text(encoding="utf-8")
    )
    return content[str(seed)]
