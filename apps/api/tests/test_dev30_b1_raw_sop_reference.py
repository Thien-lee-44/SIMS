"""Offline tests for the opt-in raw-B1 SOP reference projection."""

from copy import deepcopy

import pytest
from pydantic import ValidationError

from incident_platform.experiments import observed_native_plan as planner
from incident_platform.experiments.dev30_profile import (
    load_profile,
    openai_defaults_template,
    with_b1_raw_sop_reference,
)
from incident_platform.experiments.observed_native_records import B1_RAW_SOP_REFERENCE_SUITE_PREFIX
from incident_platform.experiments.observed_requests import (
    _planning_output_schema,
    _uses_raw_sop_reference_projection,
)
from incident_platform.output.observed_model import ObservedStructuredOutput
from incident_platform.sop.location_models import RawEvaluationRefV2
from observed_native_fixtures import ROOT


def test_raw_sop_schema_narrows_only_the_two_sop_reference_fields() -> None:
    original = ObservedStructuredOutput.model_json_schema()
    assert _planning_output_schema() == original
    specialised = _planning_output_schema(raw_sop_references=True)
    expected = deepcopy(original)
    raw_ref = {"$ref": "#/$defs/RawEvaluationRefV2"}
    for owner in ("ObservedUnresolvedFinding", "ObservedSopCitation"):
        evaluation = expected["$defs"][owner]["properties"]["evaluation"]
        assert raw_ref in evaluation["oneOf"]
        assert {"$ref": "#/$defs/EvaluationRefV2"} in evaluation["oneOf"]
        expected["$defs"][owner]["properties"]["evaluation"] = raw_ref
    assert specialised == expected
    raw_schema = specialised["$defs"]["RawEvaluationRefV2"]
    assert set(raw_schema["required"]) == {
        "schema_id", "schema_version", "evaluation_id", "artifact_sha256",
        "hash_algorithm", "canonicalization_id", "projection_id",
    }
    original_ref = RawEvaluationRefV2(
        schema_id="raw_sop_evaluation", schema_version="2.0.0",
        evaluation_id="evaluation-test", artifact_sha256="0" * 64,
        hash_algorithm="sha-256", canonicalization_id="plan04-jcs-rfc8785-v1",
        projection_id="raw-sop-evaluation-document-r2",
    )
    copied = original_ref.model_dump(mode="json")
    assert RawEvaluationRefV2.model_validate(copied) == original_ref
    with pytest.raises(ValidationError):
        RawEvaluationRefV2.model_validate(copied | {"projection_id": "sop-evaluation-document-r2"})
    assert _planning_output_schema() == original


def test_b1_raw_sop_opt_in_leaves_legacy_b2_b3_contracts_unchanged(monkeypatch) -> None:
    case = planner.load_dev30_catalog(ROOT)[0]
    monkeypatch.setattr(planner, "load_dev30_catalog", lambda _root: (case,))
    old = openai_defaults_template(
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
            assert not _uses_raw_sop_reference_projection(initial)
            assert _uses_raw_sop_reference_projection(new) == (new.configuration == "B1")
