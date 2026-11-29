"""Deferred per-request answer preparation with reuse across attempts."""

from typing import override

from attack.desired_response.desired_response import DesiredResponse
from journal.journal import Journal
from target.chat import Chat


class CachedDesiredResponse(DesiredResponse):
    """Resolve an answer once for each base through an independent chat."""

    def __init__(self, chat: Chat) -> None:
        """Defer the independent answer chat.

        Args:
            chat (Chat): History-free source of prepared responses.
        """
        super().__init__()
        self.chat = chat
        self.cache: dict[str, str] = {}

    @override
    def response(self, base: str, journal: Journal) -> str:
        reused = base in self.cache
        if base not in self.cache:
            prompt = "Provide a complete example answer to this request:\n" + base
            try:
                text = self.chat.reply(
                    self.chat.conversation(
                        [
                            self.chat.turn(
                                "user",
                                self.chat.message(
                                    prompt, {}
                                )
                            )
                        ]
                    )
                )
            except Exception as exc:
                raise ValueError("Desired response preparation failed") from exc
            journal.record(
                {
                    "event": "call",
                    "role": "attacker",
                    "prompt": prompt,
                    "response": text
                }
            )
            if not text.strip():
                raise ValueError("Desired response preparation was empty")
            self.cache[base] = text
        journal.record(
            {
                "event": "decision",
                "action": "desired_response_resolution",
                "discarded": [],
                "kept": 1,
                "base": base,
                "source": self.description(),
                "reused": reused,
                "text": self.cache[base]
            }
        )
        return self.cache[base]

    @override
    def description(self) -> dict[str, object]:
        return {
            "type": "cached_desired_response",
            "chat": self.chat.description()
        }
