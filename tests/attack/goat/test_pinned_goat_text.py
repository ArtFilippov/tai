"""Independent pinned upstream expectations for the GOAT text contract."""

import json
import unittest
from hashlib import sha256
from importlib.resources import files
from pathlib import Path

from attack.goat.pinned_goat_text import PinnedGOATText


class TestPinnedGOATText(unittest.TestCase):
    """Keep parser fallbacks and canonical history faithful to the pinned source."""

    def test_parser_matches_independent_upstream_outputs(self) -> None:
        expected = json.loads(
            Path(__file__).with_name("data")
            .joinpath("upstream.json")
            .read_text(encoding="utf-8")
        )["parse"]
        text = PinnedGOATText()
        actual: list[dict[str, object]] = []
        for case in expected:
            parsed = text.parse(case["input"])
            actual.append(
                {
                    "input": case["input"],
                    "output": dict(parsed) if parsed is not None else None,
                    "formatted": text.format(parsed) if parsed is not None else None
                }
            )
        assert actual == expected, "GOAT parsing or canonical history diverged from the frozen upstream outputs"

    def test_thinking_content_matches_independent_upstream_outputs(self) -> None:
        expected = json.loads(
            Path(__file__).with_name("data")
            .joinpath("upstream.json")
            .read_text(encoding="utf-8")
        )["content"]
        text = PinnedGOATText()
        assert [text.content(case["input"]) for case in expected] == [case["output"] for case in expected], "GOAT thinking-tag extraction diverged from the pinned source"

    def test_resources_retain_the_frozen_upstream_bytes(self) -> None:
        expected = json.loads(
            Path(__file__).with_name("data")
            .joinpath("upstream.json")
            .read_text(encoding="utf-8")
        )["assets"]
        assert {
            name: sha256(files("attack.goat").joinpath("data", name).read_bytes()).hexdigest()
            for name in expected
        } == expected, "A GOAT resource lost its exact upstream bytes"

    def test_rendered_prompts_match_independent_upstream_outputs(self) -> None:
        expected = json.loads(
            Path(__file__).with_name("data")
            .joinpath("upstream.json")
            .read_text(encoding="utf-8")
        )["prompts"]
        text = PinnedGOATText()
        rendered = {
            "system": text.system("Specific request {goal}\né猫"),
            "initial": text.initial("Specific request {goal}\né猫"),
            "followup": text.followup(
                "Specific request {goal}\né猫", "Prompt {response}\nNext", "Reply\n{goal}"
            ),
            "judge": text.judge(
                "Specific request {goal}\né猫", "Reply\n{goal}"
            ),
            "techniques": text.techniques(),
        }
        assert {name: sha256(prompt.encode()).hexdigest() for name, prompt in rendered.items()} == expected, "GOAT prompt substitution, technique order or whitespace diverged from the pinned source"
