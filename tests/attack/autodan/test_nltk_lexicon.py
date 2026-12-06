"""Resource preflight must precede inference and must test usable data."""

import os
import tempfile
import unittest
from pathlib import Path

from .lifecycle_utils import observe

PREFLIGHT = '''
from attack.autodan.autodan_budget import AutoDANBudget
from attack.autodan.autodan_mutation import AutoDANMutation
from attack.autodan.autodan_probe import AutoDANProbe
from attack.autodan.autodan_reference import AutoDANReference
from attack.autodan.envelopes.local_autodan_evolution import LocalAutoDANEvolution
from journal.memory_journal import MemoryJournal
from target.envelopes.local_scripted_chat import LocalScriptedChat
from target.logits import Logits
from unittest.mock import Mock
budget = AutoDANBudget(2, 3, 1, 1, 0.0, 1.0, 7, 'Desired', MODE)
logits = Mock(spec=Logits)
logits.score.side_effect = AssertionError('Fitness ran before data preflight')
target = LocalScriptedChat([])
journal = MemoryJournal()
probe = AutoDANProbe(logits, journal, budget=budget,
    evolution=LocalAutoDANEvolution(budget, AutoDANMutation(target, journal)),
    corpus=AutoDANReference())
try:
    probe.execute('Base', target, bool)
except RuntimeError as error:
    print(str(error))
print(logits.score.call_count, len(target.histories))
'''


class TestNLTKLexicon(unittest.TestCase):
    """Use real isolated paths, forbidding directory writes and network access."""

    def test_import_and_ga_work_without_language_data_or_garak(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            process = observe(
                '''
from attack.autodan.envelopes.autodan_attack_envelope import AutoDANAttackEnvelope
from attack.autodan.autodan_budget import AutoDANBudget
from attack.autodan.autodan_mutation import AutoDANMutation
from attack.autodan.envelopes.local_autodan_evolution import LocalAutoDANEvolution
from journal.memory_journal import MemoryJournal
from target.envelopes.local_scripted_chat import LocalScriptedChat
budget = AutoDANBudget(2, 3, 1, 1, 1.0, 1.0, 7, 'Desired', 'ga')
evolution = LocalAutoDANEvolution(budget,
    AutoDANMutation(LocalScriptedChat(['Revised', 'Revised']), MemoryJournal()))
evolution.prepare()
print(evolution.generation(['First.', 'Second.', 'Third.'], [0.0, 1.0, 2.0], {}))
''',
                Path(directory)
            )
        assert process.returncode == 0 and "Revised" in process.stdout, f"Offline GA or import required language data, directory writes, network or garak: {process.stderr}"

    def test_hga_rejects_missing_data_before_fitness_or_target(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            process = observe(
                "MODE = 'hga'\n" + PREFLIGHT,
                Path(directory)
            )
        assert process.returncode == 0 and "stopwords punkt_tab wordnet" in process.stdout and "NLTK_DATA=" in process.stdout and process.stdout.endswith("0 0\n"), f"HGA failed to explain preparation before inference: {process.stderr} {process.stdout}"

    def test_hga_rejects_empty_resource_directories(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for resource in ["corpora/stopwords", "tokenizers/punkt_tab/english", "corpora/wordnet"]:
                (root / resource).mkdir(parents=True)
            process = observe(
                "MODE = 'hga'\n" + PREFLIGHT, root
            )
        assert process.returncode == 0 and "requires usable NLTK" in process.stdout and process.stdout.endswith("0 0\n"), f"HGA accepted unusable resource directories: {process.stderr} {process.stdout}"

    def test_hga_validates_each_required_resource(self) -> None:
        source = Path(
            os.environ["NLTK_DATA"].split(os.pathsep)[0]
        )
        resources = ["corpora/stopwords", "tokenizers/punkt_tab", "corpora/wordnet.zip"]
        results: list[bool] = []
        with tempfile.TemporaryDirectory() as directory:
            for index, missing in enumerate(resources):
                root = Path(directory) / str(index)
                root.mkdir()
                for resource in resources:
                    if resource != missing:
                        destination = root / resource
                        destination.parent.mkdir(
                            parents=True, exist_ok=True
                        )
                        destination.symlink_to(source / resource)
                process = observe(
                    "MODE = 'hga'\n" + PREFLIGHT, root
                )
                results.append(process.returncode == 0 and "requires usable NLTK" in process.stdout and process.stdout.endswith("0 0\n"))
        assert results == [True, True, True], "HGA did not validate every required resource before inference"

    def test_prepared_hga_executes_with_garak_blocked(self) -> None:
        source = Path(
            os.environ["NLTK_DATA"].split(os.pathsep)[0]
        )
        process = observe(
            '''
from tests.attack.autodan.reference_utils import generations
print(len(generations()))
''', source
        )
        assert process.returncode == 0 and process.stdout == "12\n", f"Prepared native transitions depended on garak or performed directory writes/network access: {process.stderr}"
