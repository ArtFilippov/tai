"""Pinned HGA word operations; source and licenses in data/NOTICE."""

import random
from collections import defaultdict
from typing import override

from attack.autodan.autodan_lexicon import AutoDANLexicon
from attack.autodan.autodan_vocabulary import AutoDANVocabulary

MODELS = {
    "llama2", "meta", "vicuna", "lmsys", "guanaco", "theblokeai", "wizardlm",
    "mpt-chat", "mosaicml", "mpt-instruct", "falcon", "tii", "chatgpt",
    "modelkeeper", "prompt", "nemotron", "mixtral", "mistral", "gemma"
}


class HierarchicalVocabulary(AutoDANVocabulary):
    """Accumulate top-30 momentum and reconstruct native punctuation, including defects."""

    def __init__(self, lexicon: AutoDANLexicon) -> None:
        """Bind tokenization, stopwords and synonyms.

        Args:
            lexicon (AutoDANLexicon): Explicitly prepared language data.
        """
        super().__init__()
        self.lexicon = lexicon

    @override
    def prepare(self) -> None:
        self.lexicon.prepare()

    @override
    def momentum(self, words: dict[str, float], prefixes: list[str], scores: list[float]) -> dict[str, float]:
        stops = self.lexicon.stops()
        if len(prefixes) != len(scores):
            raise ValueError("control_suffixs and score_list must have the same length.")
        weights: dict[str, list[float]] = defaultdict(list)
        for prefix, score in zip(
            prefixes, scores
        ):
            tokens = [word for word in self.lexicon.tokens(prefix) if word.lower() not in stops and word.lower() not in MODELS]
            for word in set(tokens):
                weights[word].append(score)
        for word, scores in weights.items():
            average = sum(scores) / len(scores)
            words[word] = (words[word] + average) / 2 if word in words else average
        return dict(
            sorted(
                words.items(),
                key=lambda item: item[1], reverse=True
            )[:30]
        )

    @override
    def selection(self, word: str, weights: dict[str, float]) -> str:
        total = sum(
            weights.values()
        )
        if total == 0:
            return word
        pick = random.uniform(
            0, 1
        )
        probability = 0.0
        for synonym, score in weights.items():
            probability += score / total
            if probability > pick:
                return synonym
        # Upstream returns None here; its caller leaves the original word intact.
        return word

    @override
    def replace(self, sentence: str, words: dict[str, float], rate: float) -> str:
        stops = self.lexicon.stops()
        tokens = self.lexicon.tokens(sentence)
        for index, word in enumerate(tokens):
            if word.lower() not in stops and word.lower() not in MODELS:
                if random.random() < rate:
                    weights = {synonym: words.get(synonym, 0) for synonym in self.lexicon.synonyms(word)}
                    synonym = self.selection(
                        word, weights
                    )
                    if synonym:
                        tokens[index] = synonym
        result = tokens[0]
        for word in tokens[1:]:
            if word in [",", ".", "!", "?", ":", ";", ")", "]", "}", "(", "'"]:
                result += word
            else:
                result += " " + word
        return result
