"""Check the SOP references available to the evidence-only run."""

from copy import deepcopy

import pytest
from pydantic import ValidationError
from workflow_plan_setup import ROOT

from incident_platform.contracts.baselines import B1
from incident_platform.experiments.inputs import build_plan as planner
from incident_platform.experiments.inputs.comparison_profile import (
    load_profile,
    make_responses_defaults_template,
    with_b1_raw_sop_reference,
)
from incident_platform.experiments.inputs.settings import B1_RAW_SOP_REFERENCE_SUITE_PREFIX
from incident_platform.experiments.runs.model_requests import (
    _planning_output_schema,
    _uses_raw_sop_references,
)
from incident_platform.output.output_with_source_findings import ObservedStructuredOutput
from incident_platform.sop.location_models import RawCaseEvaluationRef
from incident_platform.sop.raw_evaluation import SopCheckHashFields, SopCheckKind


def test_raw_sop_schema_narrows_only_the_two_sop_reference_fields() -> None:
    original = ObservedStructuredOutput.model_json_schema()
    assert _planning_output_schema() == original
    specialised = _planning_output_schema(raw_sop_references=True)
    expected = deepcopy(original)
    raw_ref = {"$ref": "#/$defs/RawCaseEvaluationRef"}
    for case_sources in ("ObservedUnresolvedFinding", "ObservedSopCitation"):
        evaluation = expected["$defs"][case_sources]["properties"]["evaluation"]
        assert raw_ref in evaluation["oneOf"]
        assert {"$ref": "#/$defs/StateCaseEvaluationRef"} in evaluation["oneOf"]
        expected["$defs"][case_sources]["properties"]["evaluation"] = raw_ref
    assert specialised == expected
    raw_schema = specialised["$defs"]["RawCaseEvaluationRef"]
    assert set(raw_schema["required"]) == {
        "schema_id", "evaluation_id", "artifact_sha256",
        "hash_algorithm", "json_format", "hash_fields",
    }
    original_ref = RawCaseEvaluationRef(
        schema_id=SopCheckKind.EVIDENCE_LOCATION,
        evaluation_id="evaluation-test", artifact_sha256="0" * 64,
        hash_algorithm="sha-256", json_format="rfc8785",
        hash_fields=SopCheckHashFields.DOCUMENT,
    )
    copied = original_ref.model_dump(mode="json")
    assert RawCaseEvaluationRef.model_validate(copied) == original_ref
    with pytest.raises(ValidationError):
        RawCaseEvaluationRef.model_validate(copied | {"hash_fields": "step_only"})
    assert _planning_output_schema() == original


def test_raw_evidence_sop_option_does_not_change_state_or_fixed_role_inputs(monkeypatch) -> None:
    case = planner.load_comparison_cases(ROOT)[0]
    monkeypatch.setattr(planner, "load_comparison_cases", lambda _root: (case,))
    old = make_responses_defaults_template(
        ROOT, "gpt-6-luna", grounded_planning=True, grounded_role_planning=True,
        complete_citation_arrays=True, strict_output_and_sop_selection=True,
    )
    opted = with_b1_raw_sop_reference(old)
    assert load_profile(opted.model_dump_json(), ROOT) == opted
    assert opted.suite_id != old.suite_id
    assert opted.suite_id.startswith(B1_RAW_SOP_REFERENCE_SUITE_PREFIX)
    assert old.single_agent_prompt == opted.single_agent_prompt
    assert old.single_agent_instructions == opted.single_agent_instructions
    assert old.common_factors == opted.common_factors
    old_arms = planner.build_observed_plans(ROOT, old)
    new_arms = planner.build_observed_plans(ROOT, opted)
    for prior, current in zip(old_arms, new_arms, strict=True):
        for initial, new in zip(prior.configs, current.configs, strict=True):
            assert initial.configuration == new.configuration
            assert initial.common_factors == new.common_factors
            assert initial.configuration_specific == new.configuration_specific
            assert not _uses_raw_sop_references(initial)
            assert _uses_raw_sop_references(new) == (new.configuration == B1)
