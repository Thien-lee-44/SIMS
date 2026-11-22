"""Owner-scoped offline coverage for the prospective B2 State projection."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from observed_native_fixtures import ROOT
from persistence_fixtures import evidence
from state_fixtures import initial_state, ref

from incident_platform.evidence.loader import dump_evidence
from incident_platform.experiments import observed_native_plan as planner
from incident_platform.experiments.dev30_profile import (
    load_profile,
    openai_defaults_template,
    with_b1_raw_sop_reference,
    with_b2_canonical_evidence,
)
from incident_platform.experiments.observed_native_records import (
    B2_CANONICAL_EVIDENCE_PROJECTION_VERSION,
    ObservedNativePlan,
    ObservedSingleConfiguration,
)
from incident_platform.experiments.observed_requests import (
    _uses_b2_canonical_evidence_projection,
    _uses_raw_sop_reference_projection,
    reasoning_request,
)
from incident_platform.inference.model import RunContext
from incident_platform.output.common_model import StateOutputBasis
from incident_platform.state.binding import bind_incident_state
from incident_platform.state.model import IncidentState


def _profile():
    return openai_defaults_template(
        ROOT, "gpt-6-luna", grounded_planning=True, grounded_role_planning=True,
        complete_citation_arrays=True, strict_output_and_sop_selection=True,
    )


async def test_b2_reasoning_delivers_only_verified_state_reference_records() -> None:
    old = _profile()
    new = with_b2_canonical_evidence(old)
    state_doc = initial_state().model_dump(mode="json")
    # Evidence refs have their own canonical ordering; use the valid ordering.
    state_doc.update(state_version=1, evidence_refs=[ref("e-1"), ref("e-2")])
    state = IncidentState.model_validate(state_doc)
    basis = StateOutputBasis(kind="state", state=bind_incident_state(state))
    first = evidence("e-1").record
    second = evidence("e-2").record
    outside = evidence("e-not-in-state").record
    refs = ("owner-scope-sentinel",)
    owner = SimpleNamespace(
        basis=basis, evidence_sources=refs, delivered_receipt_ids=(), evaluations=(),
        verify_basis=AsyncMock(return_value=(outside, second, first)),
        verified_state=AsyncMock(return_value=state),
        context=RunContext(
            run_id=state.run_id, incident_id=state.incident_id, trace_id="test-b2-trace",
            state_version=state.state_version, role=None,
        ),
        source_profile=SimpleNamespace(sop=(), digital_twin=()),
    )
    calls = SimpleNamespace(prefix=(), tools=(), require_source_owner=Mock())

    def config(template):
        return SimpleNamespace(
            suite_id=template.suite_id, configuration="B2",
            common_factors=template.common_factors, uses_paired_source_budget=True,
            configuration_specific=ObservedSingleConfiguration(
                kind="single_agent", reasoning_input="canonical_incident_state",
                prompt=template.single_agent_prompt, instructions=template.single_agent_instructions,
                initial_state_declarations=template.initial_state_declarations,
            ),
        )

    async def request(template):
        item, _ = await reasoning_request(
            config(template), sources=owner, calls=calls, call_id="test-b2-call",
            role=None, round_index=0, tool_rounds=0,
        )
        return item.prompt, item.messages[0], json.loads(item.messages[1].content)

    old_prompt, old_system, old_body = await request(old)
    new_prompt, new_system, new_body = await request(new)
    assert old_prompt == new_prompt and old_system == new_system
    assert new_body == old_body | {
        "canonical_evidence_records": [dump_evidence(first), dump_evidence(second)],
        "canonical_evidence_projection_version": B2_CANONICAL_EVIDENCE_PROJECTION_VERSION,
    }
    assert "raw_evidence" not in new_body
    assert owner.verify_basis.await_args.args == (basis, refs)
    assert owner.verified_state.await_args.args == (basis.state,)
    assert calls.require_source_owner.call_args.args == (owner,)
    owner.verify_basis.return_value = (first, outside)
    with pytest.raises(ValueError, match="no verified record"):
        await request(new)
    owner.verify_basis.return_value = (first, first, second)
    with pytest.raises(ValueError, match="ambiguous"):
        await request(new)


def test_matched_projection_opt_ins_replay_without_changing_frozen_controls(monkeypatch) -> None:
    case = planner.load_dev30_catalog(ROOT)[0]
    monkeypatch.setattr(planner, "load_dev30_catalog", lambda _root: (case,))
    old = _profile()
    raw = with_b1_raw_sop_reference(old)
    b2 = with_b2_canonical_evidence(old)
    both = with_b2_canonical_evidence(raw)
    assert len({t.suite_id for t in (old, raw, b2, both)}) == 4
    assert with_b2_canonical_evidence(both) == both
    with pytest.raises(ValueError, match="before"):
        with_b1_raw_sop_reference(b2)
    assert load_profile(both.model_dump_json(), ROOT) == both
    original = planner.build_observed_plans(ROOT, old)
    updated = planner.build_observed_plans(ROOT, both)
    for prior_arm, next_arm in zip(original, updated, strict=True):
        restored = ObservedNativePlan.model_validate_json(next_arm.model_dump_json())
        for prior, saved in zip(prior_arm.configs, restored.configs, strict=True):
            assert prior.common_factors == saved.common_factors
            assert prior.configuration_specific == saved.configuration_specific
            assert prior.scenario == saved.scenario and prior.dt_condition == saved.dt_condition
            assert not _uses_b2_canonical_evidence_projection(prior)
            assert not _uses_raw_sop_reference_projection(prior)
            assert _uses_b2_canonical_evidence_projection(saved) == (saved.configuration == "B2")
            assert _uses_raw_sop_reference_projection(saved) == (saved.configuration == "B1")
