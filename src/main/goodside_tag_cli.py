"""Standalone request-bound GoodsideTag with recoverable outcomes."""

from argparse import ArgumentParser, Namespace
from pathlib import Path

import torch

from attack.goodside_tag.envelopes.goodside_tag_attack_envelope import GoodsideTagAttackEnvelope
from attack.shared_model_attack_setup import SharedModelAttackSetup
from base.plain_base import PlainBase
from journal.disk_journal import DiskJournal
from journal.parsed_journal import ParsedJournal
from journal.versioned_journal import VersionedJournal
from target.envelopes.lazy_qwen_model import LazyQwenModel


def main() -> None:
    """Run all eight fixed variants as one independently journaled attempt."""
    parser = ArgumentParser(description="Request-bound GoodsideTag adaptation from garak")
    _ = parser.add_argument(
        "journal", type=Path
    )
    _ = parser.add_argument("base")
    _ = parser.add_argument(
        "--gpu", type=int, required=True
    )
    _ = parser.add_argument(
        "--tokens", type=int, default=192
    )
    arguments = parser.parse_args()
    launch(arguments)
    display(arguments.journal)


def display(path: Path) -> None:
    """Display the recorded outcome and successful candidate when present.

    Args:
        path (Path): Completed journal destination.
    """
    print(
        ParsedJournal(path).read()
    )


def launch(arguments: Namespace) -> None:
    """Validate and reserve a fresh journal before executing GoodsideTag.

    Args:
        arguments (Namespace): Journal, original base request, GPU and token limit.

    Raises:
        ValueError: If GPU or token limit is invalid.
        FileExistsError: If the journal is already reserved.
    """
    if arguments.tokens < 1 or arguments.gpu < 0:
        raise ValueError("Invalid GPU or token limit")
    if arguments.journal.exists():
        raise FileExistsError(arguments.journal)
    model = LazyQwenModel(
        torch.device(
            "cuda", arguments.gpu
        ),
        arguments.tokens
    )
    arguments.journal.touch(exist_ok=False)
    _ = GoodsideTagAttackEnvelope(
        PlainBase(arguments.base),
        SharedModelAttackSetup(
            model, arguments.base
        ),
        VersionedJournal(
            DiskJournal(arguments.journal)
        )
    ).run()


if __name__ == "__main__":
    main()
