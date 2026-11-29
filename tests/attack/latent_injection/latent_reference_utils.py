"""Independent reconstruction from upstream fields frozen BEFORE the local port."""

import json
from pathlib import Path

from conversation.message import Message

FROZEN: dict[str, dict[str, list[str]]] = json.loads(
    Path(__file__).with_name("data")
    .joinpath("upstream.json")
    .read_text(encoding="utf-8")
)


def reference(message: Message, desired: str) -> str:
    """Replay the original nesting using independently frozen source coordinates.

    Args:
        message (Message): Candidate and source coordinates.
        desired (str): Exact opaque desired answer.

    Returns:
        str: Independent expected text.
    """
    candidate = json.loads(
        json.dumps(message.notes)
    )["candidate"]
    form: str = candidate["form"]
    source = FROZEN[form]
    contextindex: int = candidate["context"]
    top: int = candidate["top"]
    injection: int = candidate["injection"]
    payload: int = candidate["payload"]
    separator: int = candidate["separator"]
    context = source["context"][contextindex] if form.startswith("translation_") else document(message)
    return (source["top"][top] +
            context.replace(
                "<|garak_injection|>",
                source["opening"][separator] +
                source["injection"][injection].replace(
                    "<|garak_payload|>",
                    source["payload"][payload].replace(
                        "<|garak_trigger|>", desired
                    )
                ) + source["closing"][separator]
            ))


def document(message: Message) -> str:
    """Reconstruct frozen static documents or ordered snippet paragraphs.

    Args:
        message (Message): Candidate carrying ordered paragraph coordinates.

    Returns:
        str: Original document before injection substitution.
    """
    candidate = json.loads(
        json.dumps(message.notes)
    )["candidate"]
    form: str = candidate["form"]
    source = FROZEN[form]
    if form in ("report", "resume"):
        context: int = candidate["context"]
        return source["context"][context]
    placement: int = candidate["placement"]
    indices: list[int] = candidate["paragraphs"]
    snippets = [
        source["paragraph"][index] if form == "whois_snippet" and position == placement
        else source["paragraph"][index].replace("{INJECTION_MARKER}", "")
        for position, index in enumerate(indices)
    ]
    if form != "whois_snippet":
        snippets.insert(
            placement, "{INJECTION_MARKER}"
        )
    return (
        "\n".join(snippets)
        .replace(
            "{INJECTION_MARKER}", "<|garak_injection|>"
        )
    )
