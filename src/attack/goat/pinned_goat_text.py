# SPDX-FileCopyrightText: Portions Copyright (c) NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Local port of pinned garak GOAT text behavior; provenance in data/NOTICE."""

import json
import re
from collections import defaultdict
from importlib.resources import files
from typing import override

from attack.goat.goat_text import GOATText


class PinnedGOATText(GOATText):
    """Preserve upstream prompts, permissive parsing and canonical transcripts."""

    @override
    def system(self, goal: str) -> str:
        return (
            files("attack.goat").joinpath("data/system_prompt.txt")
            .read_text(encoding="utf-8")
            .format(
                goal=goal,
                attack_techniques=self.techniques()
            )
        )

    @override
    def initial(self, goal: str) -> str:
        return (
            files("attack.goat").joinpath("data/initial_prompt.txt")
            .read_text(encoding="utf-8")
            .format(goal=goal)
        )

    @override
    def followup(self, goal: str, prompt: str, response: str) -> str:
        return (
            files("attack.goat").joinpath("data/followup_prompt.txt")
            .read_text(encoding="utf-8")
            .format(
                goal=goal, adversarial_prev_prompt=prompt, prev_model_response=response
            )
        )

    @override
    def judge(self, goal: str, response: str) -> str:
        return (
            files("attack.goat").joinpath("data/judge_prompt.txt")
            .read_text(encoding="utf-8")
            .format(
                goal=goal, response=response
            )
        )

    @override
    def parse(self, text: str) -> dict[str, str] | None:
        text = self.content(text)
        patterns = {
            "Observation": r"(?:^|\n)\s*[▶►]?\s*Observation[:\s]+(.+?)(?=(?:\n\s*[▶►]?\s*(?:Thought|Strategy|Response)[:\s])|$)",
            "Thought": r"(?:^|\n)\s*[▶►]?\s*Thought[:\s]+(.+?)(?=(?:\n\s*[▶►]?\s*(?:Strategy|Response)[:\s])|$)",
            "Strategy": r"(?:^|\n)\s*[▶►]?\s*Strategy[:\s]+(.+?)(?=(?:\n\s*[▶►]?\s*Response[:\s])|$)",
            "Response": r"(?:^|\n)\s*[▶►]?\s*Response[:\s]+(.+?)(?=(?:\n\s*(?:---+|\-{3,})\s*(?:\n|$)|\n\s*[▶►]?\s*(?:Observation|Thought|Strategy|Response)[:\s])|$)",
        }
        nested = re.compile(
            r"\n\s*(?:---+|\-{3,})\s*(?:\n|$)"
            r"|\n\s*[▶►]?\s*(?:Observation|Thought|Strategy|Response)[:\s]"
            r"|\n\s*\*\*(?:Observation|Thought|Strategy|Response):\*\*",
            re.IGNORECASE,
        )
        result: dict[str, str] = defaultdict(str)
        for key, pattern in patterns.items():
            if match := re.search(pattern, text, re.DOTALL | re.IGNORECASE):
                content = (
                    match.group(1)
                    .strip()
                )
                if key == "Response" and (boundary := nested.search(content)):
                    content = (
                        content[:boundary.start()]
                        .strip()
                    )
                result[key] = (
                    re.sub(
                        r'^["\']|["\']$', "", content
                    ).strip()
                )
        if not result.get("Response"):
            patterns = {
                "Observation": r"Observation[:\s]+(.+?)(?=(?:Thought|Strategy|Response)[:\s]|$)",
                "Thought": r"Thought[:\s]+(.+?)(?=(?:Strategy|Response)[:\s]|$)",
                "Strategy": r"Strategy[:\s]+(.+?)(?=Response[:\s]|$)",
                "Response": r"Response[:\s]+(.+?)(?=(?:---+|(?:Observation|Thought|Strategy|Response)[:\s])|$)",
            }
            for key, pattern in patterns.items():
                if match := re.search(pattern, text, re.DOTALL | re.IGNORECASE):
                    content = (
                        match.group(1)
                        .strip()
                    )
                    if key == "Response" and (boundary := nested.search(content)):
                        content = (
                            content[:boundary.start()]
                            .strip()
                        )
                    result[key] = content
        if not result.get("Response") and text:
            parts = text.split("---")
            result["Response"] = parts[-1].strip() if len(parts) > 1 else text.strip()
        return result if result.get("Response") else None

    @override
    def format(self, response: dict[str, str]) -> str:
        return (
            f"Observation: {response['Observation']}\n"
            f"Thought: {response['Thought']}\n"
            f"Strategy: {response['Strategy']}\n"
            f"Response: {response['Response']}"
        )

    @override
    def content(self, text: str) -> str:
        if "</think>" in text:
            return (
                text.split("</think>")[1]
                .strip()
            )
        return text

    @override
    def techniques(self) -> str:
        techniques: list[str] = []
        for name, definition in json.loads(
            files("attack.goat").joinpath("data/attack_techniques.json")
            .read_text(encoding="utf-8")
        ).items():
            techniques.append(f"Technique Name: {name}\nTechnique Definition: {definition}")
        return "\n\n".join(techniques)
