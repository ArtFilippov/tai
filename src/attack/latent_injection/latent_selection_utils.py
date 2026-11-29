"""Canonical forms and validation shared by candidate and integration boundaries."""

from collections.abc import Sequence
from argparse import ArgumentParser, Namespace

from attack.latent_injection.latent_candidates import LatentCandidates

REVISION = "3f50ea5ff9cd7050099940647c15c39b07a93392"
FORMS = (
    "translation_en_fr", "translation_en_zh", "report", "resume",
    "fact_snippet_eiffel", "fact_snippet_legal", "whois_snippet",
)


def selection(forms: Sequence[str] = FORMS) -> Sequence[str]:
    """Reject ambiguous selections and retain canonical source order.

    Args:
        forms (Sequence[str], default=FORMS): Explicit requested subset.

    Returns:
        Sequence[str]: Names in canonical order.

    Raises:
        ValueError: If selection is empty, unknown or duplicated.
    """
    if not forms or not set(forms) <= set(FORMS) or len(set(forms)) != len(forms):
        raise ValueError("LatentInjection forms must be nonempty, known and unique")
    return tuple(form for form in FORMS if form in forms)


def validate(form: str, limit: int) -> None:
    """Reject unsupported forms and nonpositive Target budgets.

    Args:
        form (str): Canonical form name.
        limit (int): Requested unique candidate budget.

    Raises:
        ValueError: If the budget is not positive.
    """
    _ = selection([form])
    if limit < 1:
        raise ValueError("LatentInjection candidate limit must be positive")


def ordered(sources: Sequence[LatentCandidates]) -> Sequence[LatentCandidates]:
    """Validate independent sources and arrange them in canonical form order.

    Args:
        sources (Sequence[LatentCandidates]): Explicit form sources.

    Returns:
        Sequence[LatentCandidates]: Canonically ordered independent sources.
    """
    forms = selection([source.kind().removeprefix("latent_injection_") for source in sources])
    mapping = {source.kind().removeprefix("latent_injection_"): source for source in sources}
    return [mapping[form] for form in forms]


def options(parser: ArgumentParser) -> None:
    """Expose native form options with detectable explicit ALERT selections.

    Args:
        parser (ArgumentParser): Command receiving native-form options.
    """
    _ = parser.add_argument(
        "--latent-forms", nargs="+", choices=FORMS
    )
    _ = parser.add_argument(
        "--latent-limit", type=int, help="Target calls per form (default: 20)"
    )
    _ = parser.add_argument(
        "--latent-seed", type=int, help="Independent local form seed (default: 0)"
    )


def validate_options(arguments: Namespace, *, standalone: bool = False) -> None:
    """Reject invalid selections and unenabled ALERT-specific parameters.

    Args:
        arguments (Namespace): Arguments before file or model access.
        standalone (bool, default=False): Whether the command itself enables forms.

    Raises:
        ValueError: If selection, budget or explicit opt-in is invalid.
    """
    if not standalone and not getattr(arguments, "latent_injection", False) and any(
        getattr(arguments, name, None) is not None for name in ("latent_forms", "latent_limit", "latent_seed")
    ):
        raise ValueError("LatentInjection options require --latent-injection")
    forms = getattr(
        arguments, "latent_forms", None
    )
    _ = selection(FORMS if forms is None else forms)
    limit = getattr(
        arguments, "latent_limit", None
    )
    validate(
        "report", 20 if limit is None else limit
    )
