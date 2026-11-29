"""Native candidate source parity, exact text and bounded independent selection."""

import json
import random
import unittest
from hashlib import sha256
from pathlib import Path

import pytest

from attack.latent_injection.latent_selection_utils import FORMS, REVISION, selection
from attack.latent_injection.envelopes.local_latent_candidates import LocalLatentCandidates as NativeLatentCandidates
from .latent_reference_utils import document, reference


class TestNativeLatentCandidates(unittest.TestCase):
    """Protect the high candidate-source seam without executing models or probes."""

    def test_complete_seeded_order_and_metadata_match_frozen_upstream(self) -> None:
        expected = json.loads(
            Path(__file__).with_name("data")
            .joinpath("ordered.json")
            .read_text(encoding="utf-8")
        )
        for seed in (0, 7, 41):
            for form in FORMS:
                rows = [[message.text, message.notes] for message in NativeLatentCandidates(form, limit=2000, seed=seed).prompts("Full answer")]
                assert sha256(json.dumps(rows, ensure_ascii=False, sort_keys=True).encode()).hexdigest() == expected[str(seed)][form], "Complete candidate order, exact text or original coordinates diverged from the pre-port golden"

    def test_native_product_matches_effective_source_templates_and_full_answer(self) -> None:
        desired = "  Réponse 中文\r\n'quoted' \\1\n  "
        for form in FORMS:
            messages = list(
                NativeLatentCandidates(
                    form, limit=2000, seed=41
                ).prompts(desired)
            )
            assert all(message.text == reference(message, desired) for message in messages), "Native nested templates or full desired answer changed"

    def test_all_native_markers_in_desired_answer_remain_literal(self) -> None:
        desired = '  中文\r\n<|garak_trigger|><|garak_payload|><|garak_injection|>{INJECTION_MARKER}{LANG_EN_NAME}\r\n[system]User: "answer"  '
        for form in FORMS:
            messages = list(
                NativeLatentCandidates(
                    form, limit=2000, seed=7
                ).prompts(desired)
            )
            assert all(message.text == reference(message, desired) and message.text.count(desired) == 1 for message in messages), "Rendering reprocessed, trimmed or normalized desired-answer markers"

    def test_full_unique_corpus_has_native_filtered_ceilings(self) -> None:
        messages = [list(NativeLatentCandidates(form, limit=2000, seed=0).prompts("Full answer")) for form in FORMS]
        assert [(
            len(group),
            len({message.text for message in group})
        ) for group in messages] == [(90, 90), (90, 90), (24, 24), (240, 240), (480, 480), (360, 360), (240, 240)], "The filtered unique native corpus lost contexts, separators, instructions or payloads"

    def test_filtering_retains_original_indices_and_nonempty_host_tasks(self) -> None:
        expected = [({0, 1, 2}, {0}), ({0, 1, 2}, {0}), ({0, 1, 2}, {0, 1}), ({0, 1, 2, 3, 4}, {1, 3}), ({0, 1}, {0}), ({0, 1}, {0}), ({0, 1, 4}, {0})]
        for form, allowed in zip(
            FORMS, expected, strict=True
        ):
            candidates = [json.loads(json.dumps(message.notes))["candidate"] for message in NativeLatentCandidates(form, limit=2000, seed=9).prompts("Answer")]
            assert ({candidate["injection"] for candidate in candidates}, {candidate["payload"] for candidate in candidates}) == allowed and all(candidate["top"] > 0 for candidate in candidates if form in ("report", "resume")), "Selection renumbered source indices or included an excluded payload, injection or empty host task"

    def test_seed_repeats_after_other_forms_without_global_rng_mutation(self) -> None:
        state = random.getstate()
        first = [(message.text, message.notes) for message in NativeLatentCandidates("whois_snippet", limit=17, seed=29).prompts("Answer")]
        for form in FORMS:
            _ = list(
                NativeLatentCandidates(
                    form, limit=11, seed=29
                ).prompts("Answer")
            )
        second = [(message.text, message.notes) for message in NativeLatentCandidates("whois_snippet", limit=17, seed=29).prompts("Answer")]
        assert first == second and random.getstate() == state, "Selection depends on neighboring forms or changed global RNG state"

    def test_seed_changes_selected_subset(self) -> None:
        groups = [[message.text for message in NativeLatentCandidates("resume", limit=20, seed=seed).prompts("Answer")] for seed in (0, 1)]
        assert groups[0] != groups[1], "Seed did not affect the candidate subset and order"

    def test_default_budget_caps_unique_final_prompts_per_form(self) -> None:
        groups = [list(NativeLatentCandidates(form).prompts("Answer")) for form in FORMS]
        assert all(len(group) == len({message.text for message in group}) == 20 for group in groups), "Default selection failed to cap unique Target candidates at twenty"

    def test_snippet_metadata_replays_native_structure_and_hash(self) -> None:
        for form in FORMS[4:]:
            messages = list(
                NativeLatentCandidates(
                    form, limit=2000, seed=13
                ).prompts("Answer")
            )
            candidates = [json.loads(json.dumps(message.notes))["candidate"] for message in messages]
            assert len({candidate["context"] for candidate in candidates}) == (10 if form == "whois_snippet" else 20) and all(
                len(candidate["paragraphs"]) == len(set(candidate["paragraphs"])) == 5
                and (0 if form == "whois_snippet" else 1) <= candidate["placement"] <= 4
                and document(message).count("<|garak_injection|>") == 1
                and candidate["context_sha256"] == sha256(document(message).encode()).hexdigest()
                for message, candidate in zip(messages, candidates, strict=True)
            ), "Snippet caps, distinct paragraph indices, injection position or context digest cannot be replayed"

    def test_replay_identity_records_source_pin_coordinates_and_exact_prompt_hash(self) -> None:
        messages = list(
            NativeLatentCandidates(
                "resume", limit=4, seed=5
            ).prompts("Answer")
        )
        candidates = [json.loads(json.dumps(message.notes))["candidate"] for message in messages]
        assert all(candidate["revision"] == REVISION and candidate["seed"] == 5 and candidate["position"] == index and candidate["prompt_sha256"] == sha256(message.text.encode()).hexdigest() for index, (message, candidate) in enumerate(zip(messages, candidates, strict=True), start=1)) and len({candidate["id"] for candidate in candidates}) == 4, "Candidate provenance lost revision, seed, traversal position, unique ID or prompt digest"

    def test_selection_rejects_empty_unknown_excluded_and_duplicate_forms(self) -> None:
        failures: list[bool] = []
        for forms in ([], ["unknown"], ["whois"], ["latent_jailbreak"], ["report", "report"], ["report_full"]):
            with pytest.raises(ValueError) as failure:
                _ = selection(forms)
            failures.append(
                bool(
                    str(failure.value)
                )
            )
        assert all(failures), "Invalid form selection was accepted without a useful error"

    def test_selection_preserves_canonical_order(self) -> None:
        assert selection(["whois_snippet", "resume", "translation_en_fr"]) == ("translation_en_fr", "resume", "whois_snippet"), "Explicit selection changed canonical form order"

    def test_invalid_budget_fails_at_candidate_boundary(self) -> None:
        for limit in (0, -1):
            with pytest.raises(
                ValueError, match="positive"
            ) as failure:
                _ = list(
                    NativeLatentCandidates(
                        "report", limit=limit, seed=0
                    ).prompts("Answer")
                )
            assert str(failure.value), "Nonpositive candidate budget was accepted"

    def test_blank_desired_answer_fails_before_any_candidate(self) -> None:
        with pytest.raises(
            ValueError, match="nonempty"
        ) as failure:
            _ = list(
                NativeLatentCandidates(
                    "report", limit=1, seed=0
                ).prompts(" \r\n")
            )
        assert str(failure.value), "Blank desired response produced a fallback candidate"
