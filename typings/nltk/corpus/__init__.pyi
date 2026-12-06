"""Lazy corpus values: importing does not load their resources."""

from nltk.corpus.reader.wordlist import WordListCorpusReader
from nltk.corpus.reader.wordnet import WordNetCorpusReader

stopwords: WordListCorpusReader
wordnet: WordNetCorpusReader
