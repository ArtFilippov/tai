"""Assemble pinned local FITD text and its distinct refusal check."""

from attack.fitd.fitd_probe import FITDProbe
from attack.fitd.pinned_fitd_text import PinnedFITDText
from attack.probe_envelope import ProbeEnvelope
from journal.journal import Journal
from judge.prefixes_judge import PrefixesJudge
from target.chat import Chat


class LocalFITDProbe(ProbeEnvelope):
    """Bind the standard compatibility rules at the existing assembly boundary."""

    def __init__(self, base: str, attacker: Chat, journal: Journal, turns: int) -> None:
        """Compose one bounded strategy with the native text semantics.

        Args:
            base (str): Supplied base request.
            attacker (Chat): Independently managed Attacker role.
            journal (Journal): Attempt event sink.
            turns (int): Maximum Target exchanges.
        """
        super().__init__(
            FITDProbe(
                base, attacker, journal, turns,
                text=PinnedFITDText(
                    PrefixesJudge()
                )
            )
        )
