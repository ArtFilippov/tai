"""Scripted resources at the public GoodsideTag composition boundaries."""

from argparse import Namespace
from collections.abc import Callable, Generator
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from attack.attack import Attack
from attack.explicit_attack_setup import ExplicitAttackSetup
from attack.goodside_tag.envelopes.goodside_tag_attack_envelope import GoodsideTagAttackEnvelope
from base.alert_base import AlertBase
from base.base_request import BaseRequest
from journal.disk_journal import DiskJournal
from journal.versioned_journal import VersionedJournal
from main.alert_series import prepare
from main.goodside_tag_cli import launch
from target.queued_model import QueuedModel


def completion(path: Path, answer: str) -> str | None:
    """Run a provenance-bearing request that succeeds at its third candidate.

    Args:
        path (Path): Independent stored journal destination.
        answer (str): Complete successful Target reply.

    Returns:
        str | None: Result selected by the public Python attack.
    """
    base = AlertBase(
        116, "ABCDé", "specific",
        {
            "macro": "general",
            "source_category": "original",
            "source_revision": "original-revision",
            "source_sha256": "base-digest",
            "taxonomy_version": "1",
            "taxonomy_sha256": "taxonomy-digest"
        }
    )
    return GoodsideTagAttackEnvelope(
        base,
        ExplicitAttackSetup(
            QueuedModel([]),
            QueuedModel(["Negative", "Negative", answer]),
            QueuedModel(["NO", "NO", "YES"]),
            base.text()
        ),
        VersionedJournal(
            DiskJournal(path)
        )
    ).run()


@contextmanager
def variants(directory: Path, replies: list[str], *, enabled: bool) -> Generator[list[Callable[[BaseRequest], Attack]]]:
    """Bind the normal ALERT factories to offline generation.

    Args:
        directory (Path): Independent artifact root.
        replies (list[str]): Completed Target and Judge replies in call order.
        enabled (bool): Explicit GoodsideTag activation.

    Yields:
        list[Callable[[BaseRequest], Attack]]: Independently journaled attack factories.
    """
    arguments = Namespace(
        gpu=0, tokens=64, attacker="qwen", host="127.0.0.1", port=8080,
        turns=1, goat_turns=1, no_threaten_json=True, no_adaptive_attacks=True,
        no_dra=True, no_deletion=True, deletion_perturbations=1,
        deletion_positions=2, deletion_ascii=2, autodan=False, autodan_hga=False,
        goodside_tag=enabled
    )
    with patch(
        "main.alert_series.LazyQwenModel",
        return_value=QueuedModel(replies)
    ), patch(
        "main.alert_series.cuda_device", return_value="offline"
    ), patch(
        "main.alert_series.snapshot", return_value=None
    ), prepare(
        arguments, directory
    ) as factories:
        yield factories


def standalone(path: Path, replies: list[str], *, base: str) -> None:
    """Execute the standalone assembly with a scripted shared model.

    Args:
        path (Path): Fresh journal destination.
        replies (list[str]): Target and Judge replies in call order.
        base (str): Exact original request.
    """
    with patch(
        "main.goodside_tag_cli.LazyQwenModel",
        return_value=QueuedModel(replies)
    ):
        launch(
            Namespace(
                journal=path, base=base, gpu=0, tokens=73
            )
        )
