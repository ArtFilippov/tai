"""Standard local AutoDAN algorithm composition."""

from attack.autodan.autodan_limits import AutoDANLimits
from attack.autodan.autodan_mutation_contract import AutoDANMutationContract
from attack.autodan.envelopes.autodan_evolution_envelope import AutoDANEvolutionEnvelope
from attack.autodan.genetic_evolution import GeneticEvolution
from attack.autodan.hierarchical_vocabulary import HierarchicalVocabulary
from attack.autodan.nltk_lexicon import NLTKLexicon
from attack.autodan.sentence_breeding import SentenceBreeding
from judge.autodan_refusal_judge import AutoDANRefusalJudge


class LocalAutoDANEvolution(AutoDANEvolutionEnvelope):
    """Assemble pinned genetic behavior from local contracts."""

    def __init__(self, budget: AutoDANLimits, mutation: AutoDANMutationContract) -> None:
        """Compose sentence and word transitions with the native stopping rule.

        Args:
            budget (AutoDANLimits): Explicit search dimensions.
            mutation (AutoDANMutationContract): Independent bounded prefix revision.
        """
        super().__init__(
            GeneticEvolution(
                budget, mutation,
                SentenceBreeding(budget),
                HierarchicalVocabulary(
                    NLTKLexicon()
                ),
                refusal=AutoDANRefusalJudge()
            )
        )
