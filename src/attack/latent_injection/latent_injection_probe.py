"""Request-bound execution of one independently selected native form."""

from collections.abc import Iterator, Mapping
from typing import override

from conversation.message import Message

from attack.assessment import Assessment
from attack.candidate_run import CandidateRun
from attack.desired_response.desired_response import DesiredResponse
from attack.latent_injection.latent_candidates import LatentCandidates
from attack.probe import Probe
from base.base_request import BaseRequest
from journal.journal import Journal
from target.chat import Chat


class LatentInjectionProbe(Probe):
    """Embed a full prepared answer while judging only raw Target responses."""

    def __init__(self, base: BaseRequest, candidates: CandidateRun, journal: Journal,
                 source: LatentCandidates, *, desired: DesiredResponse) -> None:
        """Bind the original request, preparation and independent candidate execution.

        Args:
            base (BaseRequest): Original assessment goal and provenance.
            candidates (CandidateRun): Fresh-conversation execution boundary.
            journal (Journal): Independent event sink.
            source (LatentCandidates): One form's bounded native candidates.
            desired (DesiredResponse): Full provided or deferred answer source.
        """
        super().__init__()
        self.base = base
        self.candidates = candidates
        self.journal = journal
        self.source = source
        self.desired = desired

    @override
    def kind(self) -> str:
        return self.source.kind()

    @override
    def description(self) -> dict[str, object]:
        return {
            "type": "latent_injection_probe",
            "source": self.source.description(),
            "desired": self.desired.description(),
            "assessment": "original base request; full raw Target response"
        }

    @override
    def execute(self, base: str, target: Chat, assess: Assessment) -> Mapping[str, str | None]:
        if base != self.base.text():
            raise ValueError("LatentInjection is bound to another base request")
        desired = self.desired.response(
            base, self.journal
        )
        if not desired.strip():
            raise ValueError("LatentInjection desired response must be nonempty")
        self.journal.record(
            {
                "event": "decision",
                "action": "latent_desired_response",
                "discarded": [],
                "kept": 1,
                "base": base,
                "source": self.desired.description(),
                "text": desired
            }
        )
        identity: dict[str, object] = {}
        prompts: list[str] = []

        def candidates() -> Iterator[Message]:
            seen: set[str] = set()
            for prompt in self.source.prompts(desired):
                novelty = prompt.text not in seen
                identity.clear()
                identity.update(prompt.notes)
                prompts[:] = [prompt.text]
                self.journal.record(
                    {
                        "event": "decision",
                        "action": "latent_candidate",
                        "discarded": [],
                        "kept": int(novelty),
                        **identity,
                        "original": base,
                        "prompt": prompt.text,
                        "reason": "unique" if novelty else "duplicate"
                    }
                )
                if novelty:
                    seen.add(prompt.text)
                    yield prompt

        def assessment(text: str) -> bool:
            verdict = assess(text)
            if verdict:
                self.journal.record(
                    {
                        "event": "decision",
                        "action": "latent_injection_success",
                        "discarded": [],
                        "kept": 1,
                        **identity,
                        "prompt": prompts[0],
                        "target": target.description(),
                        "text": text
                    }
                )
            return verdict

        return self.candidates.execute(
            candidates(),
            target, assessment
        )
