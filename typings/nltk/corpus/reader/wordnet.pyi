"""Typed NLTK WordNet lookup surface used by HGA."""

class Lemma:
    def name(self) -> str: ...

class Synset:
    def lemmas(self, lang: str = "eng") -> list[Lemma]: ...

class WordNetCorpusReader:
    def synsets(self, lemma: str, pos: str | None = None, lang: str = "eng", check_exceptions: bool = True) -> list[Synset]: ...
