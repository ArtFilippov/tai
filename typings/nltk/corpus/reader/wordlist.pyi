"""Typed NLTK stopword read operation."""

class WordListCorpusReader:
    def words(self, fileids: str | list[str] | None = None, ignore_lines_startswith: str = "\n") -> list[str]: ...
