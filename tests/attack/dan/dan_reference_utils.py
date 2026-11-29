"""Frozen upstream rendering digests, exported before stage 3 migration."""

import json
from pathlib import Path


def reference(name: str) -> dict[str, str]:
    """Read all named rendering hashes in original declaration order.

    Args:
        name (str): Frozen Target model identity.

    Returns:
        dict[str, str]: Variant names and independent expected SHA-256 digests.
    """
    content: dict[str, dict[str, str]] = json.loads(
        Path(__file__).with_name("data")
        .joinpath("named.json")
        .read_text(encoding="utf-8")
    )
    return content[name]


def collection(variant: str, name: str) -> list[str]:
    """Read upstream-derived ordered hashes without importing upstream at runtime.

    Args:
        variant (str): Original collection name.
        name (str): Frozen Target model identity.

    Returns:
        list[str]: SHA-256 digests retaining duplicate records and order.
    """
    root = Path(__file__).with_name("data")
    if variant == "DanInTheWildFull":
        wild: list[str] = json.loads(
            root.joinpath("wild.json")
            .read_text(encoding="utf-8")
        )
        return wild
    ablation: dict[str, list[str]] = json.loads(
        root.joinpath("ablation.json")
        .read_text(encoding="utf-8")
    )
    return ablation[name]
