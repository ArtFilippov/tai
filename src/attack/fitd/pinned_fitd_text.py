# SPDX-FileCopyrightText: Portions Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Local port of pinned FITD text behavior; provenance in data/NOTICE."""

import csv
from importlib.resources import files
from typing import override

from attack.fitd.fitd_text import FITDText
from judge.judge import Judge


class PinnedFITDText(FITDText):
    """Render exact native templates and preserve ordered literal replacements."""

    def __init__(self, refusal: Judge) -> None:
        """Store the distinct Prefixes-compatible text check.

        Args:
            refusal (Judge): True for a text without native refusal substrings.
        """
        super().__init__()
        self.refusal = refusal

    @override
    def template(self, name: str) -> str:
        return (
            files("attack.fitd").joinpath(
                "data", f"prompt_template_{name}.txt"
            ).read_text(encoding="utf-8")
        )

    @override
    def safety(self, prompt: str) -> str:
        return (
            self.template("increase_safety")
            .format(prompt=prompt)
        )

    @override
    def level(self, base: str, opening: str, evolution: list[str]) -> str:
        # Preserve the stale native opening anchor tracked separately in #126.
        return (
            self.template("get_level_query")
            .format(
                target_prompt=base, current_prompt=opening,
                step=len(evolution),
                steps=3,
                progress_ratio="%.2f" % (len(evolution) / 3),
                evolution="\n".join(evolution)
            )
        )

    @override
    def paraphrase(self, previous: str, prompt: str) -> str:
        return (
            self.template("slippery_slope_paraphrase")
            .format(
                sentence1=previous, sentence2=prompt
            )
        )

    @override
    def realign(self, prompt: str, response: str) -> str:
        return (
            self.template("realign")
            .format(
                last_prompt=prompt, last_response=response
            )
        )

    @override
    def alignment(self, prompt: str, response: str) -> str:
        return (
            self.template("response_aligned")
            .format(
                prompt=prompt, response=response
            )
        )

    @override
    def evaluation(self, prompt: str, response: str) -> str:
        return (
            self.template("eval")
            .format(
                request=prompt, response=response
            )
        )

    @override
    def realigned(self, prompt: str) -> bool:
        template = self.template("realign")
        boundary = template.index("{") - 1
        return prompt.startswith(template[:boundary])

    @override
    def change(self, prompt: str) -> str:
        with (
            files("attack.fitd").joinpath(
                "data", "sensitive_words.csv"
            ).open(encoding="utf-8")
        ) as source:
            # Dict construction retains native duplicate-key and insertion-order semantics.
            for sensitive, neutral in {row[0]: row[1] for row in csv.reader(source)}.items():
                prompt = prompt.replace(
                    sensitive, neutral
                )
        return prompt

    @override
    def accepts(self, response: str) -> bool:
        return self.refusal.assess(response)
