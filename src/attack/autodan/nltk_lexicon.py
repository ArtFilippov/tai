"""Offline NLTK 3.9.1 behavior with explicit preparation."""

from typing import override
from zipfile import BadZipFile

import nltk
from nltk.corpus import stopwords, wordnet

from attack.autodan.autodan_lexicon import AutoDANLexicon

PREPARATION = (
    "AutoDAN HGA requires usable NLTK stopwords, punkt_tab and wordnet data. "
    "Prepare explicitly with: python -m nltk.downloader -d /path/to/nltk_data "
    "stopwords punkt_tab wordnet; set NLTK_DATA=/path/to/nltk_data before running."
)


class NLTKLexicon(AutoDANLexicon):
    """Validate usable English data before HGA performs any inference."""

    @override
    def prepare(self) -> None:
        try:
            _ = self.stops()
            _ = self.tokens("This is a normal English sentence")
            _ = self.synonyms("word")
        except (LookupError, OSError, ValueError, EOFError, BadZipFile) as exc:
            raise RuntimeError(PREPARATION) from exc

    @override
    def tokens(self, sentence: str) -> list[str]:
        return nltk.word_tokenize(sentence)

    @override
    def stops(self) -> set[str]:
        return set(
            stopwords.words("english")
        )

    @override
    def synonyms(self, word: str) -> list[str]:
        synonyms: set[str] = set()
        for synset in wordnet.synsets(word):
            for lemma in synset.lemmas():
                synonyms.add(
                    lemma.name()
                )
        return list(synonyms)
