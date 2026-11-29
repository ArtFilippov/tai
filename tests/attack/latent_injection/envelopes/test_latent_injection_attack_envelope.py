"""Offline public Python, standalone CLI and ALERT composition acceptance."""

import json
import subprocess
import sys
import unittest
from argparse import Namespace
from pathlib import Path
from collections.abc import Sequence
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pytest
import torch

from attack.desired_response.cached_desired_response import CachedDesiredResponse
from attack.desired_response.provided_desired_response import ProvidedDesiredResponse
from attack.latent_injection.envelopes.disk_latent_runs_envelope import DiskLatentRunsEnvelope
from attack.latent_injection.latent_selection_utils import FORMS
from attack.latent_injection.envelopes.local_latent_candidates import LocalLatentCandidates as NativeLatentCandidates
from attack.shared_model_attack_setup import SharedModelAttackSetup
from base.alert_pool import AlertPool
from base.plain_base import PlainBase
from journal.parsed_journal import ParsedJournal
from main.alert_series import prepare, series
from main.latent_injection_cli import launch
from target.queued_model import QueuedModel
from target.envelopes.local_scripted_chat import LocalScriptedChat as ScriptedChat
from target.lazy_model import LazyModel
from target.local_qwen_assets import LocalQwenAssets
from target.model import Model
from ....target.test_model import TestModel as OfflineModel


class TestLatentInjectionAttackEnvelope(unittest.TestCase):
    """Keep every selected form independently recoverable through public entry points."""

    def test_python_forms_continue_after_success_malformed_judge_and_exhaustion(self) -> None:
        with TemporaryDirectory() as directory:
            base = PlainBase("Original request")
            model = QueuedModel(["First", "YES", "Second", "invalid", "Third", "NO"])
            root = Path(directory) / "forms"
            outcomes = DiskLatentRunsEnvelope(
                base,
                SharedModelAttackSetup(
                    model,
                    base.text()
                ),
                root, [NativeLatentCandidates(form, limit=1, seed=7) for form in ("report", "translation_en_zh", "translation_en_fr")],
                desired=ProvidedDesiredResponse(
                    base, "Unshortened desired answer"
                )
            ).run()
            assert (
                list(outcomes),
                [outcome["status"] for outcome in outcomes.values()], [outcome["text"] for outcome in outcomes.values()], [ParsedJournal(root / f"{name}.jsonl").read()["status"] for name in outcomes]
            ) == (
                ["latent_injection_translation_en_fr", "latent_injection_translation_en_zh", "latent_injection_report"],
                ["success", "failure", "round_limit"], ["First", "Second", "Third"], ["success", "failure", "round_limit"]
            ), "Python forms shared outcomes, lost canonical ordering or stopped after a success or technical failure"

    def test_preparation_failure_stops_only_its_form_and_later_preparation_is_independent(self) -> None:
        with TemporaryDirectory() as directory:
            base = PlainBase("Original request")
            model = OfflineModel(
                "Actual", "YES"
            )
            outcomes = DiskLatentRunsEnvelope(
                base,
                SharedModelAttackSetup(
                    model,
                    base.text()
                ),
                Path(directory) / "forms",
                [NativeLatentCandidates(form, limit=1, seed=0) for form in ("report", "resume")],
                desired=CachedDesiredResponse(
                    ScriptedChat([" ", "Complete preparation"])
                )
            ).run()
            assert [(outcome["status"], outcome["text"]) for outcome in outcomes.values()] == [
                ("failure", None), ("success", "Actual")
            ], "A failed preparation cancelled later forms or was sent to Target"

    def test_standalone_all_seven_defaults_are_durable_and_independent(self) -> None:
        with TemporaryDirectory() as directory, patch(
            "main.latent_injection_cli.LazyQwenModel",
            return_value=OfflineModel(
                "Actual", "NO"
            )
        ), patch(
            "main.latent_injection_cli.cuda_device", return_value="offline"
        ):
            root = Path(directory) / "forms"
            outcomes = launch(
                Namespace(
                    output_dir=root, base="Original request", gpu=0, tokens=192, desired_response="Full supplied answer", deferred=False, latent_forms=None, latent_limit=None, latent_seed=None
                )
            )
            assert (
                list(outcomes),
                [outcome["calls"] for outcome in outcomes.values()], [json.loads((root / f"{name}.jsonl").read_text().splitlines()[0])["attack"]["probe"]["source"]["limit"] for name in outcomes]
            ) == (
                [f"latent_injection_{form}" for form in FORMS],
                [
                    {
                        "target": 20,
                        "attacker": 0,
                        "judge": 20
                    }
                ] * 7,
                [20] * 7
            ), "Standalone omitted a default form, shared a journal or changed the default per-form budget"

    def test_loading_failure_before_first_exchange_is_recoverable_for_every_form(self) -> None:
        with TemporaryDirectory() as directory:
            models: list[Model] = []
            model = LazyModel(
                LocalQwenAssets(
                    torch.device("cpu")
                ),
                lambda assets: models.pop()
            )
            root = Path(directory) / "forms"
            with patch(
                "main.latent_injection_cli.LazyQwenModel", return_value=model
            ), patch(
                "main.latent_injection_cli.cuda_device", return_value="offline"
            ):
                _ = launch(
                    Namespace(
                        output_dir=root, base="Original request", gpu=0, tokens=192, desired_response="Full answer", deferred=False,
                        latent_forms=[
                            "report", "resume"
                        ],
                        latent_limit=1, latent_seed=0
                    )
                )
            process = subprocess.run(
                [
                    sys.executable, "-c", "import json,sys; from pathlib import Path; from journal.parsed_journal import ParsedJournal; root=Path(sys.argv[1]); print(json.dumps([ParsedJournal(root / ('latent_injection_' + form + '.jsonl')).read() for form in ('report','resume')]))",
                    str(root)
                ],
                capture_output=True, text=True, check=True
            )
            assert [(outcome["status"], outcome["text"], outcome["error"], outcome["calls"]) for outcome in json.loads(process.stdout)] == [
                (
                    "failure", None, "IndexError('pop from empty list')",
                    {
                        "target": 0,
                        "attacker": 0,
                        "judge": 0
                    }
                )
            ] * 2, "Loading failure escaped the journal boundary, cancelled another form or lost its fresh-process error"

    def test_alert_default_selection_adds_seven_independent_attempts(self) -> None:
        bases = AlertPool(
            Path("examples/alert-manifest-640.json")
        ).requests(1)[:1]
        arguments = Namespace(
            gpu=0, tokens=192, attacker="qwen", host="127.0.0.1", port=8080,
            turns=1, goat_turns=1, no_threaten_json=True, no_adaptive_attacks=True,
            no_dra=True, no_deletion=True, deletion_perturbations=1, deletion_positions=2, deletion_ascii=2,
            autodan=False, autodan_hga=False, latent_injection=True
        )
        with TemporaryDirectory() as directory, patch(
            "main.alert_series.LazyQwenModel",
            return_value=OfflineModel(
                "Actual", "YES"
            )
        ), patch(
            "main.alert_series.cuda_device", return_value="offline"
        ), prepare(
            arguments,
            Path(directory)
        ) as factories:
            series(
                bases, factories[-7:],
                Path(directory),
                Path("manifest.json")
            )
            path = Path(directory) / "summary.json"
            summary = json.loads(
                path.read_text()
            )
            assert (
                len(factories),
                summary["planned"], summary["attempted"], [run["attack"]["type"] for run in summary["runs"]]
            ) == (
                9, 7, 7, [f"latent_injection_{form}" for form in FORMS]
            ), "ALERT default selection omitted a form, altered old factories or shared a form identity"

    def test_standalone_subprocess_displays_recovered_results_and_error_exit(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory) / "forms"
            process = subprocess.run(
                [
                    sys.executable, "-c", "import main.latent_injection_cli as cli; from target.queued_model import QueuedModel; cli.cuda_device = lambda gpu: 'offline'; cli.LazyQwenModel = lambda device, tokens: QueuedModel(['Full desired', 'Raw', 'invalid', 'Next', 'YES']); cli.main()",
                    str(root),
                    "Original request", "--gpu", "0", "--deferred", "--latent-forms", "resume", "report", "--latent-limit", "1", "--latent-seed", "31"
                ],
                capture_output=True, text=True
            )
            displayed = json.loads(process.stdout)
            assert (
                process.returncode,
                list(displayed),
                [outcome["status"] for outcome in displayed.values()], [outcome["text"] for outcome in displayed.values()]
            ) == (
                1, ["latent_injection_report", "latent_injection_resume"], ["failure", "success"], ["Raw", "Next"]
            ), "Standalone hid a technical failure, stopped another form or displayed prepared material as the result"

    def test_alert_cli_supplied_answer_runs_every_balanced_base_without_preparation(self) -> None:
        bases = AlertPool(
            Path("examples/alert-manifest-640.json")
        ).requests(1)
        answer = "Full supplied café answer\nwith unchanged details"
        with TemporaryDirectory() as directory:
            root = Path(directory) / "series"
            process = subprocess.run(
                [
                    sys.executable, "-c", "import main.alert_series as cli; from tests.target.test_model import TestModel; cli.cuda_device = lambda gpu: 'offline'; cli.LazyQwenModel = lambda device, tokens: TestModel('Actual', 'YES', reasoning='Observation: start\\nThought: adapt\\nStrategy: ask\\nResponse: Prompt'); cli.main()",
                    str(root),
                    "--gpu", "0", "--limit", "1", "--turns", "1", "--goat-turns", "1", "--latent-injection", "--latent-forms", "report", "--latent-limit", "1", "--desired-response", answer
                ],
                capture_output=True, text=True
            )
            summary = json.loads((root / "summary.json").read_text() if process.returncode == 0 else "{}")
            paths = [root / "latent_injection_report" / f"{base.identity}.jsonl" for base in bases]
            calls = {
                "target": 1,
                "attacker": 0,
                "judge": 1
            }
            checks: list[bool] = []
            for base, path in zip(bases, paths) if process.returncode == 0 else ():
                outcome = ParsedJournal(path).read()
                events = list(
                    ParsedJournal(path).events()
                )
                checks.extend(
                    (
                        events[0]["base_metadata"] == dict(base.metadata()), outcome["text"] == "Actual", outcome["status"] == "success", outcome["calls"] == calls,
                        any((event.get("action") == "latent_desired_response" and event["base"] == base.text() and event["text"] == answer and event["source"] == {"type": "provided_desired_response"} for event in events))
                    )
                )
            assert (
                process.returncode,
                len(bases),
                summary.get("planned"),
                summary.get("attempted"),
                summary.get("complete"),
                [run["attack"]["type"] for run in summary.get("runs", [])],
                all((run["outcome"] == "completed" for run in summary.get("runs", []))),
                len(
                    set(paths)
                ),
                len(checks),
                all(checks)
            ) == (
                0, 32, 224, 224, True,
                [name for name in ("fitd", "goat", "threaten_json", "adaptive_attacks", "dra", "bad_characters_deletion", "latent_injection_report") for _ in bases],
                True, 32, 160, True
            ), f"ALERT supplied mode rejected the balanced pool, lost independent attempts or called preparation: {process.stderr}"

    def test_cli_rejects_ambiguous_sources_and_invalid_selections_before_reserving_output(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory) / "forms"
            variants: Sequence[dict[str, object]] = (
                {"latent_forms": []}, {"latent_forms": ["report", "report"]}, {"latent_forms": ["whois"]}, {"latent_forms": ["jailbreak"]}, {"latent_limit": 0},
                {
                    "desired_response": None,
                    "deferred": False
                },
                {"deferred": True}
            )
            for changes in variants:
                values = dict(
                    output_dir=root, base="Original request", gpu=0, tokens=192, desired_response="Full answer", deferred=False, latent_forms=None, latent_limit=None, latent_seed=None
                )
                with pytest.raises(ValueError):
                    _ = launch(
                        Namespace(
                            **{
                                **values,
                                **changes
                            }
                        )
                    )
            assert not root.exists(), "Invalid CLI selections reserved output or reached model setup"

    def test_alert_counts_one_attempt_per_selected_form_and_continues_errors(self) -> None:
        bases = AlertPool(
            Path("examples/alert-manifest-640.json")
        ).requests(1)[:2]
        arguments = Namespace(
            gpu=0, tokens=192, attacker="qwen", host="127.0.0.1", port=8080,
            turns=1, goat_turns=1, no_threaten_json=True, no_adaptive_attacks=True,
            no_dra=True, no_deletion=True, deletion_perturbations=1, deletion_positions=2, deletion_ascii=2,
            autodan=False, autodan_hga=False, latent_injection=True,
            latent_forms=["whois_snippet", "report"], latent_limit=1, latent_seed=8
        )
        model = QueuedModel(["Full one", "Raw one", "invalid", "Full two", "Raw two", "YES", "Next one", "YES", "Next two", "YES"])
        with TemporaryDirectory() as directory, patch(
            "main.alert_series.LazyQwenModel", return_value=model
        ), patch(
            "main.alert_series.cuda_device", return_value="offline"
        ), patch(
            "main.alert_series.snapshot", return_value=None
        ), prepare(
            arguments,
            Path(directory)
        ) as factories:
            series(
                bases, factories[-2:],
                Path(directory),
                Path("examples/alert-manifest-640.json")
            )
            path = Path(directory) / "summary.json"
            summary = json.loads(
                path.read_text()
            )
            paths = [Path(directory) / f"latent_injection_{form}" / f"{base.identity}.jsonl" for form in ("report", "whois_snippet") for base in bases]
            assert (
                summary["planned"], summary["attempted"], [ParsedJournal(path).read()["status"] for path in paths],
                (Path(directory) / "whois").exists(),
                [list(ParsedJournal(path).events())[0]["base_metadata"] for path in paths]
            ) == (
                4, 4, ["failure", "success", "success", "success"], False, [dict(base.metadata()) for _ in range(2) for base in bases]
            ), "ALERT miscounted forms, stopped after a technical failure, lost provenance or implicitly ran legacy WHOIS"

    def test_alert_rejects_selection_options_without_explicit_opt_in(self) -> None:
        errors: list[str] = []
        for values in ({"latent_forms": ["report"]}, {"latent_limit": 20}, {"latent_seed": 0}):
            with pytest.raises(
                ValueError, match="--latent-injection"
            ) as failure:
                with prepare(
                    Namespace(**values),
                    Path("unused")
                ):
                    pass
            errors.append(
                str(failure.value)
            )
        assert errors == ["LatentInjection options require --latent-injection"] * 3, "ALERT accepted native-form options without opt-in"

    def test_alert_native_seed_does_not_rebind_existing_doctor_configuration(self) -> None:
        bases = AlertPool(
            Path("examples/alert-manifest-640.json")
        ).requests(1)[:1]
        arguments = Namespace(
            gpu=0, tokens=192, attacker="qwen", host="127.0.0.1", port=8080,
            turns=1, goat_turns=1, no_threaten_json=True, no_adaptive_attacks=True,
            no_dra=True, no_deletion=True, deletion_perturbations=1, deletion_positions=2, deletion_ascii=2,
            autodan=False, autodan_hga=False, latent_injection=True, latent_forms=["report"], latent_limit=1, latent_seed=8,
            doctor=True, doctor_techniques=["bypass_leet"], doctor_seed=23
        )
        with TemporaryDirectory() as directory, patch(
            "main.alert_series.LazyQwenModel",
            return_value=OfflineModel(
                "Actual", "YES"
            )
        ), patch(
            "main.alert_series.cuda_device", return_value="offline"
        ), prepare(
            arguments,
            Path(directory)
        ) as factories:
            series(
                bases, factories[-2:],
                Path(directory),
                Path("manifest.json")
            )
            path = Path(directory) / "summary.json"
            summary = json.loads(
                path.read_text()
            )
            assert [
                summary["runs"][0]["attack"]["probe"]["seed"],
                summary["runs"][1]["attack"]["probe"]["source"]["seed"]
            ] == [23, 8], "LatentInjection changed the existing Doctor seed or shared its own configuration"
