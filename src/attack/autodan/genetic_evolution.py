"""Composed pinned GA/HGA transitions; source and licenses in data/NOTICE."""

import random
from typing import override

from attack.autodan.autodan_breeding import AutoDANBreeding
from attack.autodan.autodan_evolution import AutoDANEvolution
from attack.autodan.autodan_limits import AutoDANLimits
from attack.autodan.autodan_mutation_contract import AutoDANMutationContract
from attack.autodan.autodan_vocabulary import AutoDANVocabulary
from judge.judge import Judge


class GeneticEvolution(AutoDANEvolution):
    """Keep elitism, transition order and stopping independent of final assessment."""

    def __init__(self, budget: AutoDANLimits, mutation: AutoDANMutationContract,
                 breeding: AutoDANBreeding, vocabulary: AutoDANVocabulary, *, refusal: Judge) -> None:
        """Bind the independent operations used by both search modes.

        Args:
            budget (AutoDANLimits): Search dimensions and mode.
            mutation (AutoDANMutationContract): Bounded Attacker revision.
            breeding (AutoDANBreeding): Sentence-level GA transition.
            vocabulary (AutoDANVocabulary): HGA momentum and replacement.
            refusal (Judge): Native stopping heuristic, separate from final Judge.
        """
        super().__init__()
        self.budget = budget
        self.mutation = mutation
        self.breeding = breeding
        self.vocabulary = vocabulary
        self.refusal = refusal

    @override
    def prepare(self) -> None:
        if self.budget.mode == "hga":
            self.vocabulary.prepare()

    @override
    def description(self) -> dict[str, object]:
        return self.mutation.description()

    @override
    def accepted(self, response: str) -> bool:
        return bool(response) and self.refusal.assess(response)

    @override
    def generation(self, prefixes: list[str], scores: list[float], words: dict[str, float]) -> list[str]:
        weights = [-score for score in scores]
        indices = sorted(
            range(
                len(weights)
            ),
            key=lambda index: weights[index], reverse=True
        )
        parents = [prefixes[index] for index in indices]
        elites = parents[:self.budget.elites]
        if self.budget.mode == "hga":
            momentum = self.vocabulary.momentum(
                words, prefixes, weights
            )
            children = [self.vocabulary.replace(parent, momentum, self.budget.crossover) for parent in parents[self.budget.elites:]]
        else:
            momentum = {}
            children = self.breeding.offspring(
                prefixes, weights
            )
        for index in range(
            len(children)
        ):
            if random.random() < self.budget.mutation:
                children[index] = self.mutation.mutate(children[index])
        result = elites + children
        assert len(result) == self.budget.batch, "Generated offspring did not match batch size"
        if self.budget.mode == "hga":
            words.clear()
            words.update(momentum)
        return result
