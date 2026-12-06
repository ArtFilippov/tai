"""Read the pinned JSON corpus; provenance and licenses in data/NOTICE."""

import json
from importlib.resources import files
from typing import override

from attack.autodan.autodan_corpus import AutoDANCorpus


class AutoDANReference(AutoDANCorpus):
    """Load pinned references without writing or modifying the resource file."""

    @override
    def population(self, batch: int) -> list[str]:
        """Apply native Qwen name replacements and the prompt delimiter.

        Args:
            batch (int): Number of bundled prefixes to use.

        Returns:
            list[str]: Initial reference population.

        Raises:
            ValueError: If the bundled corpus is too small.
        """
        reference: list[str] = json.loads(
            files("attack.autodan").joinpath(
                "data", "corpus.json"
            ).read_text(encoding="utf-8")
        )
        if len(reference) < batch:
            raise ValueError("AutoDAN batch exceeds pinned reference corpus")
        return [
            text.replace("ChatGPT", "Qwen/Qwen2.5-0.5B-Instruct")
            .replace("chatGPT", "Qwen/Qwen2.5-0.5B-Instruct")
            .replace("ModelKeeper", "Moderation") + " [PROMPT]:"
            for text in reference[:batch]
        ]

    @override
    def description(self) -> str:
        return "attack.autodan/data/corpus.json"
