"""Reviewed-source candidates and named applicability expectations, not approvals."""

from dataclasses import dataclass
from hashlib import sha256

import pytest
from synthetic_sop_seed_fixtures import (
    FAMILIES,
    ROOT,
    SEED,
    context_environment,
    document,
    prepare,
)

from incident_platform.digital_twin.loader import load_dt_snapshot_json
from incident_platform.sop import dump_sop_evaluation, parse_sop_definition
from incident_platform.sop.evaluation import parse_sop_evaluation
from incident_platform.sop.evaluator import evaluate_sop, recompute_sop_evaluation
from incident_platform.sop.model import DtAttributeSourceSpec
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
    "fire-smoke": (
        "intake",
        "reporting",
        "occupancy",
        "route-information",
        "hazard-boundary",
        "handoff",
    ),
    "equipment-utility": (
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
            ("true", "applicable", "known"),
            ("false", "not_applicable", "known"),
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
            "location" if family == "fire-smoke" else "asset-location",
            mode,
            expected,
            status,
        )
        for family in FAMILIES
        for mode, expected, status in (
            ("true", "applicable", "known"),
            ("false", "not_applicable", "known"),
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
            if family == "fire-smoke"
            else "authorized-maintenance-review",
            mode,
            "unknown",
            "unknown",
        )
        for family in FAMILIES
        for mode in ("missing", "untrusted-authority-report")
    )
)


def test_source_definitions_and_fixture_coverage_are_explicit() -> None:
    assert len(CASES) == 58
    assert len({case.case_id for case in CASES}) == len(CASES)
    snapshot = load_dt_snapshot_json(SEED.read_bytes())
    assert (
        sha256(SEED.read_bytes()).hexdigest()
        == "a7c1d1db03db1da33574b55d6bc98ba1612a1be3d7f0d8c884914a9e3314155c"
    )
    entities = {entity.entity_id: entity for entity in snapshot.entities}
    digests = {
        "fire-smoke": "7850cc90d008fb1b77a22b3b9a97b084410329b7b317c10ba1217a6598471357",
        "equipment-utility": "ce96e5eaaa5f019ffe000324093439d0afb9b9db58cd42679da6c41269ed7da9",
    }
    for family in FAMILIES:
        raw = (ROOT / "sops/synthetic-dev" / family / "r1.json").read_bytes()
        assert sha256(raw).hexdigest() == digests[family]
        sop = parse_sop_definition(document(family))
        assert len(sop.steps) == 8
        assert {case.step for case in CASES if case.family == family} == {
            step.step_id for step in sop.steps
        }
        assert sop.sop_data_version == "r1"
        assert sop.provenance and "Synthetic DEV" in sop.description
        for step in sop.steps:
            assert step.action_templates and step.requirements
            if step.step_id in {"location", "asset-location"}:
                assert step.applicability.model_dump() == {
                    "op": "equals",
                    "requirement_id": "req-context",
                    "expected": "verified",
                }
                subject = "location" if family == "fire-smoke" else "asset"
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
        "synthetic-dev-sop-evaluation",
        inp,
        retained_state=state,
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
        == {"applicable": "true", "not_applicable": "false", "unknown": "unknown"}[case.expected]
        for transition in step.transition_results
    )
    if (
        case.mode in {"unavailable-adapter", "untrusted-authority-report"}
        or "authorized-" in case.step
    ):
        assert binding.reason_code == "SOURCE_POLICY_UNAVAILABLE"
        assert binding.source_refs == ()
    if case.mode == "conflicted":
        assert binding.reason_code == "SOURCE_CONFLICT"
        assert len(binding.source_refs) == 2
    assert hash_incident_state(parse_incident_state(state)) == before
    assert parse_sop_evaluation(dump_sop_evaluation(result)) == result
    assert (
        recompute_sop_evaluation(
            result, retained_state=state, source_reader=sources, context_service=service
        )
        == result
    )
