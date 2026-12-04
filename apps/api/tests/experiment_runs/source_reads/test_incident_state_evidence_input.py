"""B2 builds model input from the selected state and saved evidence."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from incident_state_test_data import initial_state, ref
from state_storage_test_data import evidence
from workflow_plan_setup import ROOT

from incident_platform.contracts.baselines import B1, B2
from incident_platform.evidence.loader import dump_evidence
from incident_platform.experiments.inputs import build_plan as planner
from incident_platform.experiments.inputs.comparison_profile import (
    load_profile,
    make_responses_defaults_template,
    with_b1_raw_sop_reference,
    with_b2_checked_evidence,
)
from incident_platform.experiments.inputs.reasoning_input import RUN_INPUT_INCIDENT_STATE
from incident_platform.experiments.inputs.settings import (
    ObservedNativePlan,
    ObservedSingleConfiguration,
)
from incident_platform.experiments.runs.model_requests import (
    _uses_b2_evidence,
    _uses_raw_sop_references,
    build_reasoning_request,
)
from incident_platform.inference.model import RunContext
from incident_platform.output.reference_output import StateOutputBasis
from incident_platform.state.binding import bind_incident_state
from incident_platform.state.model import IncidentState


def _profile():
    return make_responses_defaults_template(
        ROOT, "gpt-6-luna", grounded_planning=True, grounded_role_planning=True,
        complete_citation_arrays=True, strict_output_and_sop_selection=True,
    )


async def test_b2_reasoning_delivers_only_verified_state_reference_records() -> None:
    old = _profile()
    new = with_b2_checked_evidence(old)
    state_doc = initial_state().model_dump(mode="json")
    # Put evidence references in the order defined by the state format.
    state_doc.update(state_version=1, evidence_refs=[ref("e-1"), ref("e-2")])
    state = IncidentState.model_validate(state_doc)
    basis = StateOutputBasis(kind="state", state=bind_incident_state(state))
    first = evidence("e-1").record
    second = evidence("e-2").record
    outside = evidence("e-not-in-state").record
    refs = ("selected-run-evidence",)
    case_sources = SimpleNamespace(
        basis=basis, evidence_sources=refs, delivered_receipt_ids=(), evaluations=(),
        verify_basis=AsyncMock(return_value=(outside, second, first)),
        verified_state=AsyncMock(return_value=state),
        context=RunContext(
            run_id=state.run_id, incident_id=state.incident_id, trace_id="test-b2-trace",
            state_version=state.state_version, role=None,
        ),
        source_profile=SimpleNamespace(sop=(), digital_twin=()),
    )
    calls = SimpleNamespace(prefix=(), tools=(), require_current_sources=Mock())

    def config(template):
        return SimpleNamespace(
            suite_id=template.suite_id, configuration=B2,
            common_factors=template.common_factors, uses_paired_source_budget=True,
            configuration_specific=ObservedSingleConfiguration(
                kind="single_agent", reasoning_input=RUN_INPUT_INCIDENT_STATE,
                prompt=template.single_agent_prompt, instructions=template.single_agent_instructions,
                initial_state_declarations=template.initial_state_declarations,
            ),
        )

    async def request(template):
        item, _ = await build_reasoning_request(
            config(template), sources=case_sources, calls=calls, call_id="test-b2-call",
            role=None, round_index=0, tool_rounds=0,
        )
        return item.prompt, item.messages[0], json.loads(item.messages[1].content)

    old_prompt, old_system, old_body = await request(old)
    new_prompt, new_system, new_body = await request(new)
    assert old_prompt == new_prompt and old_system == new_system
    assert new_body == old_body | {
        "stored_evidence_records": [dump_evidence(first), dump_evidence(second)],
    }
    assert "raw_evidence" not in new_body
    assert case_sources.verify_basis.await_args.args == (basis, refs)
    assert case_sources.verified_state.await_args.args == (basis.state,)
    assert calls.require_current_sources.call_args.args == (case_sources,)
    case_sources.verify_basis.return_value = (first, outside)
    with pytest.raises(ValueError, match="has no checked record"):
        await request(new)
    case_sources.verify_basis.return_value = (first, first, second)
    with pytest.raises(ValueError, match="matches more than one record"):
        await request(new)


def test_evidence_input_options_keep_other_run_settings_and_allow_replay(monkeypatch) -> None:
    case = planner.load_comparison_cases(ROOT)[0]
    monkeypatch.setattr(planner, "load_comparison_cases", lambda _root: (case,))
    old = _profile()
    raw = with_b1_raw_sop_reference(old)
    b2 = with_b2_checked_evidence(old)
    both = with_b2_checked_evidence(raw)
    assert len({t.suite_id for t in (old, raw, b2, both)}) == 4
    assert with_b2_checked_evidence(both) == both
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
            assert not _uses_b2_evidence(prior)
            assert not _uses_raw_sop_references(prior)
            assert _uses_b2_evidence(saved) == (saved.configuration == B2)
            assert _uses_raw_sop_references(saved) == (saved.configuration == B1)
