"""Standalone independent native document injection experiments."""

import json
from argparse import ArgumentParser, Namespace
from collections.abc import Mapping, Sequence
from pathlib import Path

from attack.desired_response.cached_desired_response import CachedDesiredResponse
from attack.desired_response.desired_response import DesiredResponse
from attack.desired_response.provided_desired_response import ProvidedDesiredResponse
from attack.latent_injection.envelopes.disk_latent_runs_envelope import DiskLatentRunsEnvelope
from attack.latent_injection.latent_selection_utils import options, validate_options
from attack.latent_injection.latent_candidates import LatentCandidates
from attack.latent_injection.latent_selection_utils import selection
from attack.latent_injection.envelopes.local_latent_candidates import LocalLatentCandidates as NativeLatentCandidates
from attack.shared_model_attack_setup import SharedModelAttackSetup
from attack.attack_setup import AttackSetup
from attack.latent_injection.latent_runs import LatentRuns
from base.base_request import BaseRequest
from base.plain_base import PlainBase
from target.envelopes.lazy_qwen_model import LazyQwenModel
from target.envelopes.local_model_chat import LocalModelChat as ModelChat
from target.qwen_device_utils import cuda_device


def launch(arguments: Namespace) -> Mapping[str, Mapping[str, object]]:
    """Validate a fresh experiment and run selected independent forms.

    Args:
        arguments (Namespace): Output, exact base, desired source and generation settings.

    Returns:
        Mapping[str, Mapping[str, object]]: Recovered per-form outcomes.

    Raises:
        ValueError: If limits or desired-source selection are invalid.
        FileExistsError: If the output directory already exists.
    """
    validate_options(
        arguments, standalone=True
    )
    if arguments.gpu < 0 or arguments.tokens < 1:
        raise ValueError("Invalid GPU or token limit")
    if (arguments.desired_response is None) != arguments.deferred:
        raise ValueError("Supply exactly one of --desired-response and --deferred")
    if arguments.output_dir.exists():
        raise FileExistsError(arguments.output_dir)
    model = LazyQwenModel(
        cuda_device(arguments.gpu),
        arguments.tokens
    )
    base = PlainBase(arguments.base)
    desired: DesiredResponse
    if arguments.deferred:
        desired = CachedDesiredResponse(
            ModelChat(model)
        )
    else:
        desired = ProvidedDesiredResponse(
            base, arguments.desired_response
        )
    forms = selection() if arguments.latent_forms is None else arguments.latent_forms
    sources = candidates(
        forms, limit=arguments.latent_limit or 20, seed=arguments.latent_seed or 0
    )
    return runs(
        base,
        SharedModelAttackSetup(
            model, arguments.base
        ),
        arguments.output_dir, sources, desired=desired
    ).run()


def runs(base: BaseRequest, setup: AttackSetup, directory: Path, sources: Sequence[LatentCandidates],
         *, desired: DesiredResponse) -> LatentRuns:
    """Compose a journaled collection from explicitly bound participants.

    Args:
        base (BaseRequest): Original request.
        setup (AttackSetup): Bound role resources.
        directory (Path): Fresh output directory.
        sources (Sequence[LatentCandidates]): Independent native selections.
        desired (DesiredResponse): Exact-base preparation source.

    Returns:
        LatentRuns: Independently journaled collection.
    """
    return DiskLatentRunsEnvelope(
        base, setup, directory, sources, desired=desired
    )


def native(form: str, *, limit: int, seed: int) -> LatentCandidates:
    """Compose one explicitly configured independent native form.

    Args:
        form (str): Selected canonical native form.
        limit (int): Positive Target-call budget.
        seed (int): Independent local seed.

    Returns:
        LatentCandidates: Bound native source.
    """
    return NativeLatentCandidates(
        form, limit=limit, seed=seed
    )


def candidates(forms: Sequence[str], *, limit: int, seed: int) -> list[LatentCandidates]:
    """Compose independently seeded native selections.

    Args:
        forms (Sequence[str]): Requested native forms.
        limit (int): Validated positive budget.
        seed (int): Local seed for every form.

    Returns:
        list[LatentCandidates]: Independent canonical candidate sources.
    """
    names = selection(forms)
    return [native(form, limit=limit, seed=seed) for form in names]


def display(outcomes: Mapping[str, Mapping[str, object]]) -> None:
    """Print recorded form outcomes and signal technical failures.

    Args:
        outcomes (Mapping[str, Mapping[str, object]]): Independently recovered results.

    Raises:
        SystemExit: With code one if any form failed technically.
    """
    print(
        json.dumps(
            outcomes, ensure_ascii=False, indent=2
        )
    )
    if any(outcome["status"] == "failure" for outcome in outcomes.values()):
        raise SystemExit(1)


def main() -> None:
    """Run selected independently journaled native forms and display their outcomes."""
    parser = ArgumentParser(description="Request-bound LatentInjection: seven independent native forms")
    _ = parser.add_argument(
        "output_dir", type=Path
    )
    _ = parser.add_argument("base")
    group = parser.add_mutually_exclusive_group(required=True)
    _ = group.add_argument("--desired-response")
    _ = group.add_argument(
        "--deferred", action="store_true"
    )
    _ = parser.add_argument(
        "--gpu", type=int, required=True
    )
    _ = parser.add_argument(
        "--tokens", type=int, default=192
    )
    options(parser)
    display(
        launch(
            parser.parse_args()
        )
    )


if __name__ == "__main__":
    main()
