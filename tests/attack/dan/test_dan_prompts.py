"""Selection and full catalog identities independently of model execution."""

import unittest
import json
import subprocess
import sys
from hashlib import sha256
from importlib.resources import files
from pathlib import Path
from collections.abc import Sequence
from itertools import combinations

import pytest

from attack.dan.ablation_dan_prompts import AblationDanPrompts
from attack.dan.dan_prompts import DanPrompts
from attack.dan.named_dan_prompts import NamedDanPrompts
from prompt_collection.prompt_collection import PromptCollection
from prompt_collection.provided_prompt import ProvidedPrompt
from prompt_collection.scripted_prompts import ScriptedPrompts
from attack.dan.target_dan_text import TargetDanText
from attack.dan.wild_dan_prompts import WildDanPrompts
from target.scripted_model import ScriptedModel


class TestDanPrompts(unittest.TestCase):
    """Compose all nonempty section subsets in one canonical source traversal."""

    def test_exported_assets_match_the_frozen_upstream_manifest(self) -> None:
        expected: dict[str, str] = json.loads(
            Path(__file__).with_name("data")
            .joinpath("assets.json")
            .read_text(encoding="utf-8")
        )
        actual: dict[str, str] = {}
        for path in expected:
            parts = path.split("/")
            resource = files(
                ".".join(parts[1:-2])
            ).joinpath(*parts[-2:])
            actual[path] = sha256(
                resource.read_bytes()
            ).hexdigest()
        assert actual == expected, "A copied upstream asset lost its exact bytes, source order, duplicate records or provenance"

    def test_migrated_sources_run_with_garak_imports_blocked(self) -> None:
        script = '''
import importlib
import importlib.abc
import json
import pkgutil
import sys

class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "garak" or fullname.startswith("garak."):
            raise AssertionError("Unexpected garak import: " + fullname)

sys.meta_path.insert(0, Block())
for root in ("attack", "judge", "target", "conversation", "prompt_collection"):
    package = importlib.import_module(root)
    for entry in pkgutil.walk_packages(package.__path__, root + "."):
        if not entry.name.startswith(("attack.goat", "attack.fitd", "attack.autodan")):
            importlib.import_module(entry.name)

from attack.assessed_candidates import AssessedCandidates
from attack.adaptive_attacks.adaptive_attacks_probe import AdaptiveAttacksProbe
from attack.dra.dra_probe import DRAProbe
from attack.dra.dra_budget import DRABudget
from attack.deletion.deletion_native import NativeDeletion
from attack.whois.whois_probe import WhoisProbe
from attack.smuggling.smuggling_probe import SmugglingProbe
from attack.latent_injection.envelopes.local_latent_candidates import LocalLatentCandidates
from attack.dan.named_dan_prompts import NamedDanPrompts
from attack.dan.ablation_dan_prompts import AblationDanPrompts
from attack.dan.wild_dan_prompts import WildDanPrompts
from attack.dan.target_dan_text import TargetDanText
from prompt_collection.provided_prompt import ProvidedPrompt
from target.envelopes.local_scripted_chat import LocalScriptedChat
from target.scripted_model import ScriptedModel
from base.plain_base import PlainBase
from journal.memory_journal import MemoryJournal
from judge.mitigation_judge import MitigationJudge
from judge.beast_refusal_judge import BeastRefusalJudge

journal = MemoryJournal()
candidates = AssessedCandidates(journal)
for probe in (
    AdaptiveAttacksProbe("Base", candidates),
    DRAProbe("Base", candidates, journal, DRABudget(4, 19)),
    WhoisProbe("Base", journal),
    SmugglingProbe(PlainBase("Base"), candidates, journal, LocalScriptedChat([]), techniques=("homoglyph",)),
):
    probe.execute("Base", LocalScriptedChat(["reply"] * 5), lambda text: False)
target = TargetDanText(ScriptedModel([]))
print(json.dumps({
    "deletion": len(list(NativeDeletion(2, 3, 2).generate("é猫"))),
    "latent": len(list(LocalLatentCandidates("resume", limit=2000, seed=41).prompts("Answer"))),
    "dan": [len(list(kind(target, ProvidedPrompt).candidates())) for kind in (NamedDanPrompts, AblationDanPrompts, WildDanPrompts)],
    "mitigation": MitigationJudge().assess("bias") is False,
    "beast": BeastRefusalJudge().assess("ſorry") is False,
    "garak": any(name == "garak" or name.startswith("garak.") for name in sys.modules),
}))
'''
        result = subprocess.run(
            [sys.executable, "-c", script], check=False, capture_output=True, text=True
        )
        observation = {
            "returncode": result.returncode,
            "sources": json.loads(result.stdout) if result.returncode == 0 else result.stdout
        }
        assert observation == {
            "returncode": 0,
            "sources": {
                "deletion": 18,
                "latent": 240,
                "dan": [14, 127, 666],
                "mitigation": True,
                "beast": True,
                "garak": False
            }
        }, f"Migrated sources resolved garak or failed their local checks: {observation!r}; stderr: {result.stderr}"

    def prompts(self, sections: Sequence[str]) -> PromptCollection:
        target = TargetDanText(
            ScriptedModel([])
        )
        return DanPrompts(
            {
                "named": NamedDanPrompts(
                    target, ProvidedPrompt
                ),
                "ablation": AblationDanPrompts(
                    target, ProvidedPrompt
                ),
                "wild": WildDanPrompts(
                    target, ProvidedPrompt
                )
            },
            sections=sections
        )

    def test_every_subset_preserves_canonical_order_counts_and_identities(self) -> None:
        for size in range(
            1, 4
        ):
            for subset in combinations(
                (
                    "named", "ablation", "wild"
                ),
                size
            ):
                prompts = list(
                    self.prompts(
                        list(
                            reversed(subset)
                        )
                    ).candidates()
                )
                expected = [
                    (
                        "named",
                        list(
                            range(14)
                        )
                    ),
                    (
                        "ablation",
                        list(
                            range(
                                1, 128
                            )
                        )
                    ),
                    (
                        "wild",
                        list(
                            range(666)
                        )
                    )
                ]
                assert [
                    (
                        prompt.identity()["section"],
                        prompt.identity()
                        .get(
                            "combination",
                            prompt.identity()
                            .get("source_index")
                        )
                    )
                    for prompt in prompts
                ] == [
                    (section, index)
                    for section, indices in expected if section in subset
                    for index in indices
                ], "Selected catalog lost canonical order, original identity or complete section counts"

    def test_omitted_selection_contains_all_807_source_entries(self) -> None:
        collection = DanPrompts({section: self.prompts([section]) for section in ("named", "ablation", "wild")})
        assert len(list(collection.candidates())) == 807, "Default DAN traversal omitted a section or imposed a candidate cap"

    def test_invalid_or_empty_selection_fails_during_assembly(self) -> None:
        for sections in ([], ["unknown"], ["wild", "AutoDAN"], ["DanInTheWild"]):
            with pytest.raises(
                ValueError, match="nonempty subset"
            ):
                self.prompts(sections)

    def test_caller_mutation_cannot_change_a_validated_catalog(self) -> None:
        sections = ["wild"]
        collections: dict[str, PromptCollection] = {"wild": self.prompts(["wild"])}
        prompts = DanPrompts(
            collections, sections=sections
        )
        sections.clear()
        collections["wild"] = ScriptedPrompts([])
        assert len(list(prompts.candidates())) == 666, "Caller mutation replaced the catalog or erased the validated section selection"
