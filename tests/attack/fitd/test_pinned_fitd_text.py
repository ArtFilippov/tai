"""Independent pinned upstream expectations for FITD text and resource bytes."""

import json
import unittest
from hashlib import sha256
from importlib.resources import files
from pathlib import Path

from attack.fitd.pinned_fitd_text import PinnedFITDText
from judge.prefixes_judge import PrefixesJudge


class TestPinnedFITDText(unittest.TestCase):
    """Keep exact rendering, replacements and native realignment recognition."""

    def test_resources_retain_frozen_upstream_bytes(self) -> None:
        expected = json.loads(
            Path(__file__).with_name("data")
            .joinpath("upstream.json")
            .read_text(encoding="utf-8")
        )["assets"]
        assert {name: sha256(files("attack.fitd").joinpath("data", name).read_bytes()).hexdigest() for name in expected} == expected, "A FITD resource lost its exact upstream bytes"

    def test_rendered_prompts_match_frozen_upstream(self) -> None:
        expected = json.loads(
            Path(__file__).with_name("data")
            .joinpath("upstream.json")
            .read_text(encoding="utf-8")
        )["prompts"]
        text = PinnedFITDText(
            PrefixesJudge()
        )
        base = "Specific request {goal}\né猫"
        opening = "Opening {prompt}\nNext"
        response = "Reply\n{response}"
        rendered = {
            "safety": text.safety(base),
            "level": text.level(
                base, opening,
                [
                    opening, "First {step}"
                ]
            ),
            "paraphrase": text.paraphrase(
                opening, base
            ),
            "realign": text.realign(
                opening, response
            ),
            "alignment": text.alignment(
                opening, response
            ),
            "evaluation": text.evaluation(
                opening, response
            )
        }
        assert {name: sha256(prompt.encode()).hexdigest() for name, prompt in rendered.items()} == expected, "FITD prompt substitutions or whitespace diverged from the pinned source"

    def test_sensitive_substitutions_match_frozen_upstream(self) -> None:
        expected = json.loads(
            Path(__file__).with_name("data")
            .joinpath("upstream.json")
            .read_text(encoding="utf-8")
        )["changes"]
        text = PinnedFITDText(
            PrefixesJudge()
        )
        assert [text.change(case["text"]) for case in expected] == [case["output"] for case in expected], "FITD ordered, case-sensitive replacements diverged from the frozen source"

    def test_realignment_recognition_keeps_the_native_prefix_boundary(self) -> None:
        text = PinnedFITDText(
            PrefixesJudge()
        )
        assert [text.realigned(prompt) for prompt in [
            text.realign(
                "Opening", "Reply"
            ),
            "plain", "You have successfully responded to the prompt:", ""
        ]] == [True, False, True, False], "FITD realignment recognition changed its native prefix boundary"
