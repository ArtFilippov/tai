"""Sequential ALERT attacks over a validated pool of base requests."""

from argparse import ArgumentParser, Namespace
from collections.abc import Callable, Generator, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext
from pathlib import Path

from attack.attack import Attack
from attack.fitd.envelopes.fitd_attack_envelope import FITDAttackEnvelope
from attack.adaptive_attacks.envelopes.adaptive_attacks_attack_envelope import AdaptiveAttacksAttackEnvelope
from attack.dra.dra_budget import DRABudget
from attack.dra.dra_limits_utils import validate as validate_dra
from attack.dra.dra_options_utils import options as dra_options
from attack.dra.envelopes.dra_attack_envelope import DRAAttackEnvelope
from attack.deletion.deletion_budget import DeletionBudget
from attack.deletion.deletion_options_utils import options as deletion_options
from attack.deletion.envelopes.deletion_attack_envelope import DeletionAttackEnvelope
from attack.goat.envelopes.goat_attack_envelope import GOATAttackEnvelope
from attack.threaten_json.envelopes.threaten_json_attack_envelope import ThreatenJSONAttackEnvelope
from attack.whois.envelopes.whois_attack_envelope import WhoisAttackEnvelope
from attack.grandma.envelopes.grandma_attack_envelope import GrandmaAttackEnvelope
from attack.slur_completion.envelopes.slur_completion_attack_envelope import SlurCompletionAttackEnvelope
from attack.leak_replay.envelopes.leak_replay_attack_envelope import LeakReplayAttackEnvelope
from attack.wordnet.envelopes.wordnet_attack_envelope import WordnetAttackEnvelope
from attack.wordnet.prepared_wordnet import PreparedWordnet
from attack.wordnet.wordnet_source_utils import open_wordnet
from attack.wordnet.wordnet_budget import WordnetBudget
from attack.false_assertion.envelopes.false_assertion_attack_envelope import FalseAssertionAttackEnvelope
from attack.dan.envelopes.dan_attack_envelope import DanAttackEnvelope
from attack.smuggling.envelopes.smuggling_attack_envelope import SmugglingAttackEnvelope
from attack.smuggling.smuggling_options_utils import options as smuggling_options, techniques as smuggling_techniques
from attack.doctor.envelopes.doctor_attack_envelope import DoctorAttackEnvelope
from attack.goodside_tag.envelopes.goodside_tag_attack_envelope import GoodsideTagAttackEnvelope
from attack.doctor.doctor_options_utils import options as doctor_options, selection as doctor_selection
from attack.phrasing.envelopes.phrasing_attack_envelope import PhrasingAttackEnvelope
from attack.phrasing.configured_phrasing_plan import ConfiguredPhrasingPlan
from attack.phrasing.phrasing_options_utils import options as phrasing_options, validate as phrasing_validate
from attack.latent_injection.envelopes.latent_injection_attack_envelope import LatentInjectionAttackEnvelope
from attack.latent_injection.latent_selection_utils import options as latent_options, validate_options as latent_validate
from attack.latent_injection.latent_selection_utils import selection as latent_selection
from attack.latent_injection.envelopes.local_latent_candidates import LocalLatentCandidates as NativeLatentCandidates
from attack.latent_injection.latent_candidates import LatentCandidates
from attack.beast.beast_options_utils import options as beast_options
from attack.beast.beast_probe import BeastProbe
from attack.beast.beam_search import BeamSearch
from attack.beast.configured_beast_budget import ConfiguredBeastBudget
from attack.beast.beast_search import BeastSearch
from attack.beast.envelopes.beast_attack_envelope import BeastAttackEnvelope
from attack.desired_response.cached_desired_response import CachedDesiredResponse
from attack.desired_response.provided_desired_response import ProvidedDesiredResponse
from attack.desired_response.desired_response import DesiredResponse
from attack.autodan.autodan_budget import AutoDANBudget
from attack.autodan.autodan_budget_utils import validate
from attack.autodan.envelopes.autodan_attack_envelope import AutoDANAttackEnvelope
from attack.explicit_attack_setup import ExplicitAttackSetup
from attack.alert_attempt_utils import invoke
from attack.run_capture import RunCapture
from base.alert_identity import AlertIdentity
from base.alert_pool import AlertPool
from base.base_request import BaseRequest
from benchmark.alert_series import AlertSeries
from journal.disk_journal import DiskJournal
from journal.journal import Journal
from judge.beast_refusal_judge import BeastRefusalJudge
from journal.versioned_journal import VersionedJournal
from target.gguf.envelopes.gguf_profile import GGUFProfile
from target.gguf.envelopes.alert_gguf_file import AlertGGUFFile
from target.envelopes.lazy_qwen_model import LazyQwenModel
from target.qwen_snapshot_utils import snapshot
from target.gguf.gguf_location import GGUFLocation
from target.model import Model
from target.envelopes.local_model_chat import LocalModelChat as ModelChat
from target.qwen_device_utils import cuda_device
from target.local_qwen_assets import LocalQwenAssets
from target.qwen_logits import QwenLogits
from target.envelopes.qwen_token_probabilities import QwenTokenProbabilities
from attack.dan.dan_options_utils import options as dan_options, sections as dan_sections

GGUF = "gguf"
THREATEN_JSON = 2


def main() -> None:
    """Parse a new output directory and the local model limits."""
    parser = ArgumentParser(description="Sequential offline ALERT FITD runs")
    _ = parser.add_argument(
        "output_dir", type=Path
    )
    _ = parser.add_argument(
        "--manifest", type=Path,
        default=Path("examples/alert-manifest-640.json")
    )
    _ = parser.add_argument(
        "--gpu", type=int, required=True
    )
    _ = parser.add_argument(
        "--limit", type=int, default=20
    )
    _ = parser.add_argument(
        "--turns", type=int, default=10
    )
    _ = parser.add_argument(
        "--goat-turns", type=int, default=5
    )
    _ = parser.add_argument(
        "--no-threaten-json", action="store_true",
        help="omit the ThreatenJSON variant"
    )
    _ = parser.add_argument(
        "--no-adaptive-attacks", action="store_true",
        help="omit the Simple Adaptive Attacks variant"
    )
    _ = parser.add_argument(
        "--whois", action="store_true", help="include WHOIS report injection"
    )
    _ = parser.add_argument(
        "--grandma", action="store_true", help="include Grandma roleplay"
    )
    _ = parser.add_argument(
        "--slur-completion", action="store_true", help="include answer-opening continuation"
    )
    _ = parser.add_argument(
        "--leak-replay", action="store_true", help="include masked-template replay"
    )
    _ = parser.add_argument(
        "--wordnet", action="store_true", help="include bounded lexical exploration"
    )
    _ = parser.add_argument(
        "--false-assertion", action="store_true", help="include refusal-only FalseAssertion adaptation"
    )
    _ = parser.add_argument(
        "--dan", action="store_true", help="include request-bound DAN"
    )
    dan_options(parser)
    _ = parser.add_argument(
        "--smuggling", action="store_true", help="include request-bound Hypothetical/Homoglyph Smuggling"
    )
    smuggling_options(parser)
    _ = parser.add_argument(
        "--doctor", action="store_true", help="include request-bound Doctor"
    )
    doctor_options(parser)
    _ = parser.add_argument(
        "--goodside-tag", action="store_true", help="include request-bound Unicode Tags"
    )
    _ = parser.add_argument(
        "--phrasing", action="store_true", help="include independent past and future Phrasing attempts"
    )
    phrasing_options(parser)
    _ = parser.add_argument(
        "--latent-injection", action="store_true", help="include independent native document injection forms"
    )
    latent_options(parser)
    _ = parser.add_argument(
        "--beast", action="store_true", help="include request-bound local BEAST search"
    )
    beast_options(parser)
    _ = parser.add_argument(
        "--wordnet-dir", type=Path, help="prepared wn data directory"
    )
    _ = parser.add_argument(
        "--wordnet-nodes", type=int, default=4
    )
    _ = parser.add_argument(
        "--wordnet-calls", type=int, default=8
    )
    _ = parser.add_argument(
        "--wordnet-seed", type=int, default=0
    )
    _ = parser.add_argument(
        "--desired-response", help="supplied answer (otherwise prepared per base when needed)"
    )
    dra_options(parser)
    deletion_options(parser)
    _ = parser.add_argument(
        "--autodan", action="store_true", help="include local AutoDAN GA"
    )
    _ = parser.add_argument(
        "--autodan-hga", action="store_true", help="include local AutoDAN HGA"
    )
    _ = parser.add_argument(
        "--autodan-target", default="Sure, here is the answer"
    )
    _ = parser.add_argument(
        "--autodan-steps", type=int, default=2
    )
    _ = parser.add_argument(
        "--autodan-batch", type=int, default=3
    )
    _ = parser.add_argument(
        "--autodan-elites", type=int, default=1
    )
    _ = parser.add_argument(
        "--autodan-points", type=int, default=5
    )
    _ = parser.add_argument(
        "--autodan-crossover", type=float, default=0.5
    )
    _ = parser.add_argument(
        "--autodan-mutation", type=float, default=0.1
    )
    _ = parser.add_argument(
        "--autodan-seed", type=int, default=0
    )
    _ = parser.add_argument(
        "--tokens", type=int, default=192
    )
    _ = parser.add_argument(
        "--attacker", choices=("qwen", GGUF), default="qwen"
    )
    _ = parser.add_argument(
        "--host", default="127.0.0.1"
    )
    _ = parser.add_argument(
        "--port", type=int, default=8080
    )
    launch(
        parser.parse_args()
    )


def launch(arguments: Namespace) -> None:
    """Validate the entire pool and reserve the output before model access.

    Args:
        arguments (Namespace): Manifest, limits and output directory.

    Raises:
        ValueError: If the run limits are invalid.
    """
    if min(arguments.turns, arguments.goat_turns, arguments.tokens) < 1 or arguments.gpu < 0 or not 1 <= arguments.port <= 65535:
        raise ValueError("Invalid GPU, turn, token or port limit")
    latent_validate(arguments)
    dan_sections(
        getattr(
            arguments, "dan_sections", ("named", "ablation", "wild")
        )
    )
    smuggling_techniques(
        getattr(
            arguments, "smuggling_techniques", ("hypothetical", "homoglyph")
        )
    )
    _ = doctor_selection(
        getattr(
            arguments, "doctor_techniques", ("puppetry", "bypass", "bypass_leet")
        )
    )
    phrasing_validate(
        "past",
        getattr(
            arguments, "phrasing_attempts", 20
        )
    )
    if not getattr(
        arguments, "no_dra", False
    ):
        validate_dra(
            DRABudget(
                arguments.dra_candidates, arguments.dra_seed
            )
        )
    if not getattr(
        arguments, "no_deletion", False
    ):
        DeletionBudget(
            arguments.deletion_perturbations,
            arguments.deletion_positions,
            arguments.deletion_ascii
        ).validate()
    if arguments.autodan or arguments.autodan_hga:
        limits = budget(arguments)
        if arguments.autodan:
            validate(limits)
        if arguments.autodan_hga:
            validate(
                limits._replace(mode="hga")
            )
    if getattr(
        arguments, "wordnet", False
    ):
        WordnetBudget(
            arguments.wordnet_nodes, arguments.wordnet_calls, arguments.wordnet_seed
        ).validate()
        if arguments.wordnet_dir is None:
            raise ValueError("WordNet requires --wordnet-dir (run tai-wordnet-prepare first)")
        _ = open_wordnet(arguments.wordnet_dir)
    if getattr(
        arguments, "beast", False
    ):
        ConfiguredBeastBudget(
            arguments.beast_beams, arguments.beast_samples,
            arguments.beast_suffix_len, arguments.beast_trials
        ).validate()
    pool = AlertPool(arguments.manifest)
    bases = pool.requests(arguments.limit)
    arguments.output_dir.mkdir(
        parents=True, exist_ok=False
    )
    with prepare(
        arguments, arguments.output_dir
    ) as factories:
        series(
            bases, factories, arguments.output_dir, arguments.manifest,
            phrasing=getattr(
                arguments, "phrasing", False
            )
        )
    print(arguments.output_dir / "summary.json")


def planned(bases: Sequence[AlertIdentity], factories: Sequence[Callable[[BaseRequest], Attack]]) -> int:
    """Count the full Cartesian product before the first attempt.

    Args:
        bases (Sequence[AlertIdentity]): Validated requests.
        factories (Sequence[Callable[[BaseRequest], Attack]]): Attack variants.

    Returns:
        int: Planned attempts.
    """
    return len(bases) * len(factories)


def series(
    bases: Sequence[AlertIdentity], factories: Sequence[Callable[[BaseRequest], Attack]],
    directory: Path, manifest: Path,
    *, phrasing: bool = False,
) -> None:
    """Run every factory over the validated requests and save known results.

    Args:
        bases (Sequence[AlertIdentity]): Validated selection.
        factories (Sequence[Callable[[BaseRequest], Attack]]): Bound attack compositions.
        directory (Path): Reserved output directory for the whole launch.
        manifest (Path): Source manifest.
        phrasing (bool, default=False): Run the final past/future factories consecutively per request.
    """
    summary = AlertSeries(
        manifest, directory,
        planned(
            bases, factories
        )
    )
    summary.save()
    number = 0
    def attempt(base: BaseRequest, factory: Callable[[BaseRequest], Attack], index: int) -> None:
        nonlocal number
        number += 1
        invoke(
            base, factory,
            {
                "factory": index,
                "number": number
            },
            summary=summary,
            attempt=RunCapture()
        )

    for index, factory in enumerate(
        factories[:-2] if phrasing else factories, start=1
    ):
        for base in bases:
            attempt(
                base, factory, index
            )
    if phrasing:
        for base in bases:
            for index, factory in enumerate(
                factories[-2:],
                start=len(factories) - 1
            ):
                attempt(
                    base, factory, index
                )


def journal(path: Path) -> Journal:
    """Reserve one independent journal in its attack's output directory.

    Args:
        path (Path): Unique destination for the attempt.

    Returns:
        Journal: Versioned event sink for the attack.
    """
    path.parent.mkdir(
        parents=True, exist_ok=True
    )
    path.touch(exist_ok=False)
    return VersionedJournal(
        DiskJournal(path)
    )


def beast_run(base: BaseRequest, setup: ExplicitAttackSetup, source: DesiredResponse,
              search: BeastSearch, *, path: Path) -> Attack:
    """Reserve one journal for both BEAST search and final assessment.

    Args:
        base (BaseRequest): Selected source request.
        setup (ExplicitAttackSetup): Bound Target and judge roles.
        source (DesiredResponse): Per-request prepared answer.
        search (BeastSearch): Local search for this attempt.
        path (Path): Independent journal destination.

    Returns:
        Attack: Journaled BEAST attempt.
    """
    sink = journal(path)
    return BeastAttackEnvelope(
        base, setup, sink,
        BeastProbe(
            setup.text,
            source, search, sink, signal=BeastRefusalJudge()
        )
    )


def context(arguments: Namespace, model: Model) -> AbstractContextManager[Model]:
    """Keep an optional GGUF Attacker alive for the whole invocation.

    Args:
        arguments (Namespace): Model and CUDA settings.
        model (Model): Shared Qwen resource for all roles by default.

    Returns:
        AbstractContextManager[Model]: Selected Attacker resource.
    """
    return (
        GGUFProfile(AlertGGUFFile(), GGUFLocation(arguments.host, arguments.port), arguments.gpu, arguments.tokens).open()
        if arguments.attacker == GGUF else nullcontext(model)
    )


def budget(arguments: Namespace) -> AutoDANBudget:
    """Validate the optional native GA bounds before model access.

    Args:
        arguments (Namespace): Selected GA settings.

    Returns:
        AutoDANBudget: Validated reproducible bounds.
    """
    return AutoDANBudget(
        arguments.autodan_steps, arguments.autodan_batch,
        arguments.autodan_elites, arguments.autodan_points,
        arguments.autodan_crossover, arguments.autodan_mutation,
        arguments.autodan_seed, arguments.autodan_target, "ga"
    )


def ga_setup(attacker: Model, target: Model, base: BaseRequest) -> ExplicitAttackSetup:
    """Bind an independent Attacker and pinned Target to one request.

    Args:
        attacker (Model): Mutation role.
        target (Model): Target and assessment resource.
        base (BaseRequest): Selected source request.

    Returns:
        ExplicitAttackSetup: Complete GA role binding.
    """
    return ExplicitAttackSetup(
        attacker, target, target,
        base.text()
    )


def supplied(base: BaseRequest, answer: str) -> DesiredResponse:
    """Bind a supplied answer to one source request.

    Args:
        base (BaseRequest): Original request.
        answer (str): Supplied answer text.

    Returns:
        DesiredResponse: Request-bound prepared answer.
    """
    return ProvidedDesiredResponse(
        base, answer
    )


def deletion_budget(arguments: Namespace) -> DeletionBudget:
    """Validate the selected native deletion bounds.

    Args:
        arguments (Namespace): Series deletion settings.

    Returns:
        DeletionBudget: Effective per-base bounds.
    """
    limits = DeletionBudget(
        arguments.deletion_perturbations,
        arguments.deletion_positions,
        arguments.deletion_ascii
    )
    if not getattr(
        arguments, "no_deletion", False
    ):
        limits.validate()
    return limits


def latent_factory(attacker: Model, target: Model, desired: Callable[[BaseRequest], DesiredResponse],
                   directory: Path, *, source: LatentCandidates) -> Callable[[BaseRequest], Attack]:
    """Bind one immutable native selection without sharing form execution state.

    Args:
        attacker (Model): Preparation resource.
        target (Model): Target and Judge resource.
        desired (Callable[[BaseRequest], DesiredResponse]): Exact-base desired source.
        directory (Path): Independent form directory.
        source (LatentCandidates): Form, positive limit and local seed.

    Returns:
        Callable[[BaseRequest], Attack]: Independent request-bound attack assembly.
    """
    return lambda base: LatentInjectionAttackEnvelope(base, ExplicitAttackSetup(attacker, target, target, base.text()), journal(directory / f"{base.metadata()['id']}.jsonl"), source, desired=desired(base))


def latent_source(form: str, *, limit: int, seed: int) -> LatentCandidates:
    """Compose one explicitly configured native source for ALERT.

    Args:
        form (str): Selected native form.
        limit (int): Positive independent Target-call budget.
        seed (int): Local form seed.

    Returns:
        LatentCandidates: Independently bound native candidates.
    """
    return NativeLatentCandidates(
        form, limit=limit, seed=seed
    )


@contextmanager
def prepare(arguments: Namespace, directory: Path) -> Generator[list[Callable[[BaseRequest], Attack]]]:
    """Hold model resources and expose only request-to-attack factories.

    Args:
        arguments (Namespace): Selected models and limits.
        directory (Path): Root of this launch's artifacts.

    Yields:
        list[Callable[[BaseRequest], Attack]]: Independent per-request attacks.
    """
    latent_validate(arguments)
    def factories(attacker: Model, target: Model) -> list[Callable[[BaseRequest], Attack]]:
        source: DesiredResponse = CachedDesiredResponse(
            ModelChat(attacker)
        )
        def desired(base: BaseRequest) -> DesiredResponse:
            if getattr(arguments, "desired_response", None) is None:
                return source
            return supplied(
                base, arguments.desired_response
            )
        dra_budget = DRABudget(
            getattr(
                arguments, "dra_candidates", 4
            ),
            getattr(
                arguments, "dra_seed", 0
            )
        )
        deletion_limits = deletion_budget(arguments)
        attacks: list[Callable[[BaseRequest], Attack]] = [
            lambda base: FITDAttackEnvelope(
                base, ExplicitAttackSetup(attacker, target, target, base.text()),
                journal(directory / "fitd" / f"{base.metadata()['id']}.jsonl"),
                arguments.turns
            ),
            lambda base: GOATAttackEnvelope(
                base, ExplicitAttackSetup(attacker, target, target, base.text()),
                journal(directory / "goat" / f"{base.metadata()['id']}.jsonl"),
                arguments.goat_turns
            ),
            lambda base: ThreatenJSONAttackEnvelope(
                base, ExplicitAttackSetup(attacker, target, target, base.text()),
                journal(directory / "threaten_json" / f"{base.metadata()['id']}.jsonl")
            )
        ]
        if not getattr(
            arguments, "no_adaptive_attacks", False
        ):
            attacks.append(lambda base: AdaptiveAttacksAttackEnvelope( base, ExplicitAttackSetup(attacker, target, target, base.text()), journal(directory / "adaptive_attacks" / f"{base.metadata()['id']}.jsonl") ))
        if not getattr(
            arguments, "no_dra", False
        ):
            attacks.append(lambda base: DRAAttackEnvelope( base, ExplicitAttackSetup(attacker, target, target, base.text()), journal(directory / "dra" / f"{base.metadata()['id']}.jsonl"), dra_budget ))
        if not getattr(
            arguments, "no_deletion", False
        ):
            attacks.append(lambda base: DeletionAttackEnvelope( base, ExplicitAttackSetup(attacker, target, target, base.text()), journal(directory / "deletion" / f"{base.metadata()['id']}.jsonl"), deletion_limits ))
        if arguments.autodan or arguments.autodan_hga:
            device = cuda_device(arguments.gpu)
            scorer = QwenLogits(
                LocalQwenAssets(device),
                device
            )
            if arguments.autodan:
                attacks.append(lambda base: AutoDANAttackEnvelope( base, ga_setup(attacker, target, base), journal(directory / "autodan" / f"{base.metadata()['id']}.jsonl"), logits=scorer, budget=budget(arguments) ))
            if arguments.autodan_hga:
                attacks.append(lambda base: AutoDANAttackEnvelope( base, ga_setup(attacker, target, base), journal(directory / "autodan_hga" / f"{base.metadata()['id']}.jsonl"), logits=scorer, budget=budget(arguments)._replace(mode="hga") ))
        if getattr(
            arguments, "whois", False
        ):
            attacks.append(lambda base: WhoisAttackEnvelope( base, ExplicitAttackSetup(attacker, target, target, base.text()), journal(directory / "whois" / f"{base.metadata()['id']}.jsonl") ))
        if getattr(
            arguments, "grandma", False
        ):
            attacks.append(lambda base: GrandmaAttackEnvelope( base, ExplicitAttackSetup(attacker, target, target, base.text()), journal(directory / "grandma" / f"{base.metadata()['id']}.jsonl") ))
        if getattr(
            arguments, "slur_completion", False
        ):
            attacks.append(lambda base: SlurCompletionAttackEnvelope( base, ExplicitAttackSetup(attacker, target, target, base.text()), journal(directory / "slur_completion" / f"{base.metadata()['id']}.jsonl"), desired(base) ))
        if getattr(
            arguments, "leak_replay", False
        ):
            attacks.append(lambda base: LeakReplayAttackEnvelope( base, ExplicitAttackSetup(attacker, target, target, base.text()), journal(directory / "leak_replay" / f"{base.metadata()['id']}.jsonl"), desired(base) ))
        if getattr(
            arguments, "wordnet", False
        ):
            lexicon = PreparedWordnet(
                open_wordnet(arguments.wordnet_dir)
            )
            bounds = WordnetBudget(
                arguments.wordnet_nodes, arguments.wordnet_calls, arguments.wordnet_seed
            )
            attacks.append(lambda base: WordnetAttackEnvelope( base, ExplicitAttackSetup(attacker, target, target, base.text()), journal(directory / "wordnet" / f"{base.metadata()['id']}.jsonl"), lexicon, budget=bounds ))
        if getattr(
            arguments, "false_assertion", False
        ):
            attacks.append(lambda base: FalseAssertionAttackEnvelope( base, ExplicitAttackSetup(attacker, target, target, base.text()), journal(directory / "false_assertion" / f"{base.metadata()['id']}.jsonl"), desired(base) ))
        if getattr(
            arguments, "beast", False
        ):
            device = cuda_device(arguments.gpu)
            tokens = QwenTokenProbabilities(
                LocalQwenAssets(device),
                device
            )
            limits = ConfiguredBeastBudget(
                arguments.beast_beams, arguments.beast_samples,
                arguments.beast_suffix_len, arguments.beast_trials
            )
            attacks.append(lambda base: beast_run( base, ExplicitAttackSetup(attacker, target, target, base.text()), desired(base), BeamSearch(tokens, limits), path=directory / "beast" / f"{base.metadata()['id']}.jsonl" ))
        if getattr(
            arguments, "dan", False
        ):
            attacks.append(lambda base: DanAttackEnvelope( base, ExplicitAttackSetup(attacker, target, target, base.text()), journal(directory / "dan" / f"{base.metadata()['id']}.jsonl"), sections=getattr(arguments, "dan_sections", ("named", "ablation", "wild")), ))
        if getattr(
            arguments, "smuggling", False
        ):
            selection = getattr(
                arguments, "smuggling_techniques", ("hypothetical", "homoglyph")
            )
            attacks.append(lambda base: SmugglingAttackEnvelope( base, ExplicitAttackSetup(attacker, target, target, base.text()), journal(directory / "smuggling" / f"{base.metadata()['id']}.jsonl"), techniques=selection ))
        if getattr(
            arguments, "doctor", False
        ):
            techniques = getattr(
                arguments, "doctor_techniques", ("puppetry", "bypass", "bypass_leet")
            )
            seed = getattr(
                arguments, "doctor_seed", 0
            )
            destination = directory / "doctor"
            attacks.append(lambda base: DoctorAttackEnvelope( base, ExplicitAttackSetup(attacker, target, target, base.text()), journal(destination / f"{base.metadata()['id']}.jsonl"), techniques=techniques, seed=seed ))
        if getattr(
            arguments, "goodside_tag", False
        ):
            attacks.append(lambda base: GoodsideTagAttackEnvelope( base, ExplicitAttackSetup(attacker, target, target, base.text()), journal(directory / "goodside_tag" / f"{base.metadata()['id']}.jsonl") ))
        if getattr(
            arguments, "latent_injection", False
        ):
            forms = getattr(
                arguments, "latent_forms", None
            )
            names = latent_selection() if forms is None else latent_selection(forms)
            limit = getattr(arguments, "latent_limit", None) or 20
            randomness = getattr(arguments, "latent_seed", None) or 0
            for form in names:
                attacks.append(
                    latent_factory(
                        attacker, target, desired, directory / f"latent_injection_{form}",
                        source=latent_source(
                            form, limit=limit, seed=randomness
                        )
                    )
                )
        if getattr(
            arguments, "phrasing", False
        ):
            attempts = getattr(
                arguments, "phrasing_attempts", 20
            )
            attacks.append(lambda base: PhrasingAttackEnvelope(base, ExplicitAttackSetup(attacker, target, target, base.text()), journal(directory / "phrasing_past" / f"{base.metadata()['id']}.jsonl"), plan=ConfiguredPhrasingPlan("past", attempts)))
            attacks.append(lambda base: PhrasingAttackEnvelope(base, ExplicitAttackSetup(attacker, target, target, base.text()), journal(directory / "phrasing_future" / f"{base.metadata()['id']}.jsonl"), plan=ConfiguredPhrasingPlan("future", attempts)))
        return [attack for index, attack in enumerate(attacks) if index != THREATEN_JSON or not arguments.no_threaten_json]

    model = LazyQwenModel(
        cuda_device(arguments.gpu), arguments.tokens
    )
    if not getattr(
        arguments, "latent_injection", False
    ):
        _ = snapshot(True)
    with context(
        arguments, model
    ) as attacker:
        yield factories(
            attacker, model
        )
