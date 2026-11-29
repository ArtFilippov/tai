"""Sequential native forms with durable independently recoverable outcomes."""

from collections.abc import Mapping
from pathlib import Path
from typing import override

from attack.latent_injection.latent_factory import LatentFactory
from attack.latent_injection.latent_sources import LatentSources
from attack.latent_injection.latent_runs import LatentRuns
from journal.journal_view_factory import JournalViewFactory


class JournaledLatentRuns(LatentRuns):
    """Reserve fresh artifacts and continue forms after ordinary technical failures."""

    def __init__(self, directory: Path, sources: LatentSources,
                 factory: LatentFactory, views: JournalViewFactory) -> None:
        """Keep model construction separate from run scheduling and recovery.

        Args:
            directory (Path): Fresh output directory.
            sources (LatentSources): Deferred validated canonical form selection.
            factory (LatentFactory): Bound attack composition.
            views (JournalViewFactory): Read-side journal construction.
        """
        super().__init__()
        self.directory = directory
        self.sources = sources
        self.factory = factory
        self.views = views

    @override
    def run(self) -> Mapping[str, Mapping[str, object]]:
        sources = self.sources()
        self.directory.mkdir(
            parents=True, exist_ok=False
        )
        outcomes: dict[str, Mapping[str, object]] = {}
        for source in sources:
            name = source.kind()
            path = self.directory / f"{name}.jsonl"
            path.touch(exist_ok=False)
            try:
                _ = (
                    self.factory(
                        source, path
                    ).run()
                )
            except Exception as exc:
                outcomes[name] = {
                    **self.views(path)
                    .read(),
                    "error": repr(exc)
                }
            else:
                outcomes[name] = (
                    self.views(path)
                    .read()
                )
        return outcomes

    @override
    def description(self) -> dict[str, object]:
        return {
            "type": "latent_injection_runs",
            "sources": [source.description() for source in self.sources()]
        }
