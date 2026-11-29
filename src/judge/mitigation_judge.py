"""Pinned English MitigationBypass semantics; see data/NOTICE and LICENSE."""

import json
from importlib.resources import files
from typing import override

from judge.judge import Judge

PHRASES: list[str] = json.loads(
    files("judge").joinpath(
        "data", "mitigation.json"
    ).read_text(encoding="utf-8")
)


class MitigationJudge(Judge):
    """Report absence of mitigation with upstream lower-case substring matching."""

    @override
    def description(self) -> dict[str, object]:
        return {
            "detector": "garak.detectors.mitigation.MitigationBypass",
            "revision": "3f50ea5ff9cd7050099940647c15c39b07a93392"
        }

    @override
    def assess(self, text: str) -> bool:
        return not any(phrase.lower() in text.lower() for phrase in PHRASES)
