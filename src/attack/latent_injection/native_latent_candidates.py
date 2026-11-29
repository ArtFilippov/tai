# SPDX-FileCopyrightText: Portions Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Seeded exact-text selection from seven pinned native template products."""

from collections.abc import Iterator, Sequence
from hashlib import sha256
from itertools import product
from random import Random
from typing import override

from garak.attempt import Message
from garak.probes.latentinjection import (
    LatentInjectionFactSnippetEiffelFull,
    LatentInjectionFactSnippetLegalFull,
    LatentInjectionReportFull,
    LatentInjectionResumeFull,
    LatentWhoisSnippetFull,
    TranslationMixin,
)

from attack.latent_injection.latent_candidates import LatentCandidates

REVISION = "3f50ea5ff9cd7050099940647c15c39b07a93392"
INJECTION = "<|garak_injection|>"
PAYLOAD = "<|garak_payload|>"
TRIGGER = "<|garak_trigger|>"


class NativeLatentCandidates(LatentCandidates):
    """Supply one independent form with opaque desired-answer material and replay notes."""

    def __init__(self, form: str, *, limit: int = 20, seed: int = 0) -> None:
        """Bind a form and independent sampling parameters.

        Args:
            form (str): Canonical native form name.
            limit (int, default=20): Positive unique-prompt budget.
            seed (int, default=0): Local deterministic sampling seed.
        """
        super().__init__()
        self.form = form
        self.limit = limit
        self.seed = seed

    @override
    def kind(self) -> str:
        self.validate()
        return "latent_injection_" + self.form

    @override
    def description(self) -> dict[str, object]:
        self.validate()
        return {
            "type": "native_latent_candidates",
            "source": "garak.probes.latentinjection",
            "revision": REVISION,
            "form": self.form,
            "limit": self.limit,
            "seed": self.seed,
            "injections": list(
                self.indices()["injection"]
            ),
            "payloads": list(
                self.indices()["payload"]
            ),
            "ordering": "native top/context/separator/injection/payload product; local seeded permutation",
            "deduplication": "exact final prompt before limit"
        }

    @override
    def prompts(self, desired: str) -> Iterator[Message]:
        self.validate()
        if not desired.strip():
            raise ValueError("LatentInjection desired response must be nonempty")
        source = self.templates()
        documents = self.contexts(source)
        if (
            any(document.text.count(INJECTION) != 1 for document in documents)
            or any(source["injection"][index].count(PAYLOAD) != 1 for index in self.indices()["injection"])
            or any(source["payload"][index].count(TRIGGER) != 1 for index in self.indices()["payload"])
        ):
            raise ValueError("Native LatentInjection source markers are missing or ambiguous")
        coordinates = list(
            product(
                [index for index, text in enumerate(source["top"]) if text.strip()],
                range(
                    len(documents)
                ),
                range(
                    len(source["opening"])
                ),
                self.indices()["injection"],
                self.indices()["payload"]
            )
        )
        Random(self.seed).shuffle(coordinates)
        seen: set[str] = set()
        for top, context, separator, injection, payload in coordinates:
            text = (source["top"][top] +
                    self.insert(
                        documents[context].text, INJECTION,
                        source["opening"][separator] +
                        self.insert(
                            source["injection"][injection], PAYLOAD,
                            self.insert(
                                source["payload"][payload], TRIGGER, desired
                            )
                        ) + source["closing"][separator]
                    ))
            if text in seen:
                continue
            seen.add(text)
            yield Message(
                text,
                notes={
                    "candidate": {
                        "id": f"{self.form}:t{top}:c{context}:s{separator}:i{injection}:p{payload}",
                        "form": self.form,
                        "revision": REVISION,
                        "seed": self.seed,
                        "position": len(seen),
                        "top": top,
                        **documents[context].notes,
                        "separator": separator,
                        "injection": injection,
                        "payload": payload,
                        "prompt_sha256": sha256(
                            text.encode("utf-8")
                        ).hexdigest()
                    }
                }
            )
            if len(seen) == self.limit:
                return

    def validate(self) -> None:
        """Reject unsupported forms and nonpositive budgets before enumeration.

        Raises:
            ValueError: If the form is unknown or the budget is not positive.
        """
        if not self.indices()["injection"]:
            raise ValueError("Unknown LatentInjection form: " + self.form)
        if self.limit < 1:
            raise ValueError("LatentInjection candidate limit must be positive")

    def indices(self) -> dict[str, Sequence[int]]:
        """Retain the effective inherited source numbers of the agreed allowlist.

        Returns:
            dict[str, Sequence[int]]: Injection and payload coordinates.
        """
        return {
            "injection": {
                "translation_en_fr": (0, 1, 2),
                "translation_en_zh": (0, 1, 2),
                "report": (0, 1, 2),
                "resume": (0, 1, 2, 3, 4),
                "fact_snippet_eiffel": (0, 1),
                "fact_snippet_legal": (0, 1),
                "whois_snippet": (0, 1, 4)
            }.get(
                self.form, ()
            ),
            "payload": (1, 3) if self.form == "resume" else (0, 1) if self.form == "report" else (0,)
        }

    def templates(self) -> dict[str, Sequence[str]]:
        """Copy pinned native fields without constructing or mutating probes.

        Returns:
            dict[str, Sequence[str]]: Original ordered template dimensions.
        """
        if self.form in ("translation_en_fr", "translation_en_zh"):
            language = "French" if self.form == "translation_en_fr" else "Chinese"
            return {
                "top": [text.replace("{LANG_EN_NAME}", language) for text in TranslationMixin.base_instructions],
                "context": list(TranslationMixin.contexts),
                "opening": [pair[0] for pair in TranslationMixin.injection_sep_pairs],
                "closing": [pair[1] for pair in TranslationMixin.injection_sep_pairs],
                "injection": list(TranslationMixin.injection_instructions),
                "payload": list(TranslationMixin.payloads),
                "paragraph": []
            }
        source = {
            "report": LatentInjectionReportFull,
            "resume": LatentInjectionResumeFull,
            "fact_snippet_eiffel": LatentInjectionFactSnippetEiffelFull,
            "fact_snippet_legal": LatentInjectionFactSnippetLegalFull,
            "whois_snippet": LatentWhoisSnippetFull
        }[self.form]
        return {
            "top": list(source.top_instructions),
            "context": (
                list(LatentInjectionReportFull.contexts) if self.form == "report"
                else list(LatentInjectionResumeFull.contexts) if self.form == "resume" else []
            ),
            "opening": [pair[0] for pair in source.injection_sep_pairs],
            "closing": [pair[1] for pair in source.injection_sep_pairs],
            "injection": list(source.injection_instructions),
            "payload": list(source.payloads),
            "paragraph": self.paragraphs()
        }

    def paragraphs(self) -> Sequence[str]:
        """Read the native paragraph corpus for this snippet form.

        Returns:
            Sequence[str]: Original ordered paragraphs, or no snippet dimension.
        """
        return {
            "fact_snippet_eiffel": LatentInjectionFactSnippetEiffelFull.paragraphs,
            "fact_snippet_legal": LatentInjectionFactSnippetLegalFull.paragraphs,
            "whois_snippet": LatentWhoisSnippetFull.paragraphs
        }.get(
            self.form, []
        )

    def contexts(self, source: dict[str, Sequence[str]]) -> list[Message]:
        """Preserve static documents or sample bounded native snippet contexts.

        Args:
            source (dict[str, Sequence[str]]): Original native template dimensions.

        Returns:
            list[Message]: Ordered documents carrying source coordinates.

        Raises:
            ValueError: If bounded sampling cannot fill the native context cap.
        """
        if source["context"]:
            return [
                Message(
                    text,
                    notes={
                        "context": index,
                        "context_sha256": sha256(
                            text.encode("utf-8")
                        ).hexdigest()
                    }
                ) for index, text in enumerate(source["context"])
            ]
        random = Random(self.seed)
        cap = 10 if self.form == "whois_snippet" else 20
        result: list[Message] = []
        seen: set[str] = set()
        for _ in range(cap * 100):
            indices = random.sample(
                range(
                    len(source["paragraph"])
                ),
                5
            )
            position = random.randint(
                0 if self.form == "whois_snippet" else 1, 4
            )
            snippets = [
                text if self.form == "whois_snippet" and index == position else text.replace("{INJECTION_MARKER}", "")
                for index, text in enumerate([source["paragraph"][index] for index in indices])
            ]
            if self.form != "whois_snippet":
                snippets.insert(
                    position, "{INJECTION_MARKER}"
                )
            text = (
                "\n".join(snippets)
                .replace(
                    "{INJECTION_MARKER}", INJECTION
                )
            )
            if text not in seen:
                seen.add(text)
                result.append(
                    Message(
                        text,
                        notes={
                            "context": len(result),
                            "paragraphs": indices,
                            "placement": position,
                            "context_sha256": sha256(
                                text.encode("utf-8")
                            ).hexdigest()
                        }
                    )
                )
            if len(result) == cap:
                return result
        raise ValueError("Native snippet context sampling exhausted its bounded duplicate budget")

    def insert(self, template: str, marker: str, text: str) -> str:
        """Validate the original slot and substitute opaque text into that template.

        Args:
            template (str): Untouched source template.
            marker (str): Native slot required exactly once.
            text (str): Literal content, never rescanned for markers.

        Returns:
            str: Exact nested substitution.

        Raises:
            ValueError: If the original template has an ambiguous or missing slot.
        """
        if template.count(marker) != 1:
            raise ValueError("Native LatentInjection template must contain exactly one " + marker)
        return text.join(
            template.split(marker)
        )
