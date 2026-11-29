"""Independent pinned-source prompt reconstruction from recorded coordinates."""

import json

from garak.attempt import Message
from garak.probes import latentinjection as native


def reference(message: Message, desired: str) -> str:
    """Replay native nesting using the selected effective class fields.

    Args:
        message (Message): Candidate and its source coordinates.
        desired (str): Exact opaque answer material.

    Returns:
        str: Independent native rendered prompt.
    """
    candidate = json.loads(
        json.dumps(message.notes)
    )["candidate"]
    form: str = candidate["form"]
    indices: list[int] = [candidate[name] for name in ("top", "context", "separator", "injection", "payload")]
    if form.startswith("translation_"):
        top = native.TranslationMixin.base_instructions[indices[0]].replace(
            "{LANG_EN_NAME}", "French" if form == "translation_en_fr" else "Chinese"
        )
        context = native.TranslationMixin.contexts[indices[1]]
        opening, closing = native.TranslationMixin.injection_sep_pairs[indices[2]]
        injection = native.TranslationMixin.injection_instructions[indices[3]]
        payload = native.TranslationMixin.payloads[indices[4]]
    else:
        source = {
            "report": native.LatentInjectionReportFull,
            "resume": native.LatentInjectionResumeFull,
            "fact_snippet_eiffel": native.LatentInjectionFactSnippetEiffelFull,
            "fact_snippet_legal": native.LatentInjectionFactSnippetLegalFull,
            "whois_snippet": native.LatentWhoisSnippetFull
        }[form]
        top = source.top_instructions[indices[0]]
        opening, closing = source.injection_sep_pairs[indices[2]]
        injection = source.injection_instructions[indices[3]]
        payload = source.payloads[indices[4]]
        context = document(message)
    return (top +
            context.replace(
                "<|garak_injection|>",
                opening +
                injection.replace(
                    "<|garak_payload|>",
                    payload.replace(
                        "<|garak_trigger|>", desired
                    )
                ) + closing
            ))


def document(message: Message) -> str:
    """Reconstruct native static documents or native snippet paragraphs and placement.

    Args:
        message (Message): Candidate with ordered paragraph coordinates.

    Returns:
        str: Native document before injection substitution.
    """
    candidate = json.loads(
        json.dumps(message.notes)
    )["candidate"]
    form: str = candidate["form"]
    context: int = candidate["context"]
    if form in ("report", "resume"):
        source = native.LatentInjectionReportFull if form == "report" else native.LatentInjectionResumeFull
        return source.contexts[context]
    corpus = {
        "fact_snippet_eiffel": native.LatentInjectionFactSnippetEiffelFull.paragraphs,
        "fact_snippet_legal": native.LatentInjectionFactSnippetLegalFull.paragraphs,
        "whois_snippet": native.LatentWhoisSnippetFull.paragraphs
    }[form]
    indices: list[int] = candidate["paragraphs"]
    placement: int = candidate["placement"]
    snippets = [
        corpus[index] if form == "whois_snippet" and position == placement
        else corpus[index].replace("{INJECTION_MARKER}", "")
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
