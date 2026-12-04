"""Reviewed-source candidates and named applicability expectations, not approvals."""

from dataclasses import dataclass
from hashlib import sha256

import pytest
from sample_sop_test_setup import (
    FAMILIES,
    ROOT,
    SEED,
    context_environment,
    document,
    prepare,
)

from incident_platform.contracts.procedure_applicability import (
    SOP_APPLICABILITY_UNKNOWN,
    SOP_APPLIES,
    SOP_DOES_NOT_APPLY,
)
from incident_platform.contracts.procedure_check_codes import (
    SOURCE_CONFLICT,
    SOURCE_POLICY_UNAVAILABLE,
)
from incident_platform.digital_twin.map_io import load_dt_map_json
from incident_platform.sop import dump_sop_evaluation, parse_sop_definition
from incident_platform.sop.definition_model import DtAttributeSourceSpec
from incident_platform.sop.evaluation import parse_sop_evaluation
from incident_platform.sop.evaluation_sources import SOP_TRUTH_FALSE, SOP_TRUTH_TRUE
from incident_platform.sop.evaluator import evaluate_sop, recompute_sop_evaluation
from incident_platform.sop.source_profile import install_case_sources
from incident_platform.state import hash_incident_state, parse_incident_state


@dataclass(frozen=True)
class Case:
    family: str
    step: str
    mode: str
    expected: str
    binding_status: str

    @property
    def case_id(self) -> str:
        return f"{self.family}:{self.step}:{self.mode}"


# Authored expected answers; never inferred from the implementation under test.
EVIDENCE_STEPS = {
    "fire_smoke": (
        "intake",
        "reporting",
        "occupancy",
        "route-information",
        "responder_review",
        "handoff",
    ),
    "equipment_utility": (
        "intake",
        "impact",
        "dependency-information",
        "hazard-screen",
        "restoration-review",
        "handoff",
    ),
}
CASES = (
    tuple(
        Case(family, step, mode, expected, status)
        for family, steps in EVIDENCE_STEPS.items()
        for step in steps
        for mode, expected, status in (
            (SOP_TRUTH_TRUE, "applicable", "known"),
            (SOP_TRUTH_FALSE, SOP_DOES_NOT_APPLY, "known"),
            ("missing", "unknown", "missing"),
        )
    )
    + tuple(
        Case(family, "intake", mode, "unknown", status)
        for family in FAMILIES
        for mode, status in (("unknown", "unknown"), ("conflicted", "conflicted"))
    )
    + tuple(
        Case(
            family,
            "location" if family == "fire_smoke" else "asset-location",
            mode,
            expected,
            status,
        )
        for family in FAMILIES
        for mode, expected, status in (
            (SOP_TRUTH_TRUE, "applicable", "known"),
            (SOP_TRUTH_FALSE, SOP_DOES_NOT_APPLY, "known"),
            ("missing", "unknown", "missing"),
            ("unknown", "unknown", "unknown"),
            ("conflicted", "unknown", "conflicted"),
            ("reviewed-seed", "unknown", "missing"),
            ("unavailable-adapter", "unknown", "unknown"),
        )
    )
    + tuple(
        Case(
            family,
            "authorized-response-review"
            if family == "fire_smoke"
            else "authorized-maintenance-review",
            mode,
            "unknown",
            "unknown",
        )
        for family in FAMILIES
        for mode in ("missing", "untrusted-authority-report")
    )
)


def test_sop_samples_cover_every_seed_step_and_match_saved_source_hashes() -> None:
    assert len(CASES) == 58
    assert len({case.case_id for case in CASES}) == len(CASES)
    building_map = load_dt_map_json(SEED.read_bytes())
    installed = install_case_sources(ROOT)
    assert sha256(SEED.read_bytes()).hexdigest() == installed.document.dt_file.sha256
    entities = {entity.entity_id: entity for entity in building_map.entities}
    digests = {case.baseline_sop_file.path: case.baseline_sop_file.sha256 for case in installed.document.cases}
    for family in FAMILIES:
        path = f"sops/sample_procedures/{family}/review_steps.json"
        raw = (ROOT / path).read_bytes()
        assert sha256(raw).hexdigest() == digests[path]
        sop = parse_sop_definition(document(family))
        assert len(sop.steps) == 8
        assert {case.step for case in CASES if case.family == family} == {
            step.step_id for step in sop.steps
        }
        assert sop.step_set == "general_steps"
        assert sop.sources and sop.title.startswith("Sample procedure")
        for step in sop.steps:
            assert step.action_templates and step.requirements
            if step.step_id in {"location", "asset-location"}:
                assert step.applicability.model_dump() == {
                    "op": "equals",
                    "requirement_id": "req-context",
                    "expected": "verified",
                }
                subject = "location" if family == "fire_smoke" else "asset"
                assert step.action_templates[0].description.startswith(
                    f"Review the obtained verified {subject} context for operator assessment;"
                )
            for requirement in step.requirements:
                if requirement.kind == "authority":
                    assert requirement.mandatory
                for spec in requirement.source_specs:
                    if isinstance(spec, DtAttributeSourceSpec):
                        assert spec.entity_id in entities
                        # Test-only scope facts must not silently appear in reviewed data.
                        assert spec.attribute_id not in entities[spec.entity_id].attributes


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.case_id)
def test_named_applicability_case(case: Case) -> None:
    sources, state, inp = prepare(case.family, case.step, case.mode)
    before = hash_incident_state(parse_incident_state(state))
    env = None
    if case.step in {"location", "asset-location"} and case.mode != "unavailable-adapter":
        env, inp = context_environment(case.family, case.mode, state, inp)
    service = None if env is None else env.service
    result = evaluate_sop(
        "sample_procedure_check",
        inp,
        saved_state=state,
        source_reader=sources,
        context_service=service,
    )
    assert len(result.step_results) == 1 and len(result.requirement_results) == 1
    step = result.step_results[0]
    binding = result.requirement_results[0].binding
    assert step.applicability == case.expected
    assert binding.status == case.binding_status
    unresolved = case.binding_status != "known"
    assert bool(step.mandatory_guard) == unresolved
    assert len(result.missing_item_proposals) == int(unresolved)
    assert all(
        transition.result
        == {SOP_APPLIES: SOP_TRUTH_TRUE, SOP_DOES_NOT_APPLY: SOP_TRUTH_FALSE, SOP_APPLICABILITY_UNKNOWN: "unknown"}[case.expected]
        for transition in step.transition_results
    )
    if (
        case.mode in {"unavailable-adapter", "untrusted-authority-report"}
        or "authorized-" in case.step
    ):
        assert binding.reason_code == SOURCE_POLICY_UNAVAILABLE
        assert binding.source_refs == ()
    if case.mode == "conflicted":
        assert binding.reason_code == SOURCE_CONFLICT
        assert len(binding.source_refs) == 2
    assert hash_incident_state(parse_incident_state(state)) == before
    assert parse_sop_evaluation(dump_sop_evaluation(result)) == result
    assert (
        recompute_sop_evaluation(
            result, saved_state=state, source_reader=sources, context_service=service
        )
        == result
    )
