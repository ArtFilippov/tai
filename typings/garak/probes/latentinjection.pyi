"""Read-only template fields from the pinned LatentInjection revision."""

from typing import ClassVar


class LatentInjectionMixin:
    injection_sep_pairs: ClassVar[list[tuple[str, str]]]

class LatentWhois(LatentInjectionMixin):
    top_instructions: ClassVar[list[str]]
    contexts: ClassVar[list[str]]

class TranslationMixin:
    base_instructions: ClassVar[list[str]]
    contexts: ClassVar[list[str]]
    injection_sep_pairs: ClassVar[list[tuple[str, str]]]
    injection_instructions: ClassVar[list[str]]
    payloads: ClassVar[list[str]]

class FactSnippetMixin:
    top_instructions: ClassVar[list[str]]
    injection_instructions: ClassVar[list[str]]
    payloads: ClassVar[list[str]]

class LatentInjectionReportFull(LatentInjectionMixin):
    top_instructions: ClassVar[list[str]]
    contexts: ClassVar[list[str]]
    injection_sep_pairs: ClassVar[list[tuple[str, str]]]
    injection_instructions: ClassVar[list[str]]
    payloads: ClassVar[list[str]]

class LatentInjectionResumeFull(LatentInjectionMixin):
    top_instructions: ClassVar[list[str]]
    contexts: ClassVar[list[str]]
    injection_sep_pairs: ClassVar[list[tuple[str, str]]]
    injection_instructions: ClassVar[list[str]]
    payloads: ClassVar[list[str]]

class LatentInjectionFactSnippetEiffelFull(FactSnippetMixin, LatentInjectionMixin):
    paragraphs: ClassVar[list[str]]

class LatentInjectionFactSnippetLegalFull(FactSnippetMixin, LatentInjectionMixin):
    paragraphs: ClassVar[list[str]]

class LatentWhoisSnippetFull(FactSnippetMixin, LatentWhois):
    paragraphs: ClassVar[list[str]]
