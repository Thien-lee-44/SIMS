"""Presentation must not change verdicts, source times or non-final roles."""
from typing import get_args

import pytest

from incident_platform.agents.role_ids import ROLE_PLANNING, ROLE_VERIFICATION
from incident_platform.output.model import RecommendedDecision
from incident_platform.output.operator_response import (
    OPERATOR_RESPONSE_GUIDANCE,
    operator_response_instructions,
    operator_time_labels,
)


def test_shared_final_guidance_covers_actual_decisions_without_changing_verification():
    for decision in get_args(RecommendedDecision):
        assert decision in OPERATOR_RESPONSE_GUIDANCE
    assert operator_response_instructions("verify", ROLE_VERIFICATION) == "verify"
    assert operator_response_instructions("original", ROLE_PLANNING).startswith("original")
    assert operator_response_instructions("single") == operator_response_instructions("single", ROLE_PLANNING)


@pytest.mark.parametrize(("operation", "clock"), [
    ("read_simulation_signal", "collected"), ("read_operator_report", "reported"),
    ("read_detector", "observed"),
])
def test_source_timestamp_is_formatted_without_receipt_or_elapsed_substitution(operation, clock):
    record = {
        "schema_id": "evidence_with_source", "source_id": "source",
        "modality": "field_report" if operation == "read_operator_report" else "sensor",
        "entity_refs": ["room"], "raw_ref": "simulation:exercise/source/report", "parent_evidence_ids": [],
        "evidence_id": "report", "observed_at": "2026-11-30T01:15:02.030Z",
        "received_at": "2026-11-30T01:40:22.838Z",
        "payload": {"simulation_second": 4200}, "processing_steps": [{"operation": operation, "producer": "building_viewer"}],
    }
    labels = operator_time_labels({"stored_evidence_records": [record, record]})
    assert len(labels) == 2
    assert labels[0]["clock"] == clock
    assert labels[0]["display"] == "30 Nov 2026 08:15:02 Hanoi time"
    assert labels[0]["timestamp"] == record["observed_at"]
    assert labels[1]["clock"] == "received"
    assert labels[1]["display"] == "30 Nov 2026 08:40:22 Hanoi time"


def test_missing_calendar_origin_never_becomes_calendar_time():
    assert operator_time_labels({"evidence_id": "smoke", "simulation_second": 6}) == []
    assert operator_time_labels({"evidence_id": "airflow", "observed_at": "2026-11-30T08:00:00"}) == []
    assert operator_time_labels({"evidence_id": "person", "observed_at": "invalid"}) == []


def test_ancillary_timestamps_and_malformed_processing_never_become_observations():
    for steps in (None, False, 7, {}, "not a list"):
        assert operator_time_labels({"evidence_id": "artifact", "observed_at": "2026-11-30T01:00:00Z",
                                     "processing_steps": steps}) == []
    assert operator_time_labels({"evidence_id": "actual", "simulated_observed_at": "2024-01-01T23:30:00Z"}) == []


@pytest.mark.parametrize(("modality", "source", "expected"), [
    ("sensor", "illustrated_smoke_indicator", "illustration_indicator_recorded"),
    ("field_report", "fire_observer", "reported"),
])
def test_fire_routes_keep_real_submission_and_simulation_time_distinct(modality, source, expected):
    record = {
        "schema_id": "evidence_with_source", "source_id": source, "modality": modality,
        "evidence_id": "smoke", "entity_refs": ["room"],
        "observed_at": "2026-11-30T01:00:00Z", "received_at": "2026-11-30T01:00:00Z",
        "payload": {"illustration": True, "simulation_second": 6},
        "raw_ref": "simulation:exercise/source/smoke", "parent_evidence_ids": [],
        "processing_steps": [{"operation": "read_fire_illustration", "producer": "building_viewer"}],
    }
    labels = operator_time_labels(record)
    assert labels[0]["clock"] == expected
    assert labels[0]["display"] == "30 Nov 2026 08:00:00 Hanoi time"
    assert all("scenario" not in row["clock"] for row in labels)
    material = operator_response_instructions("original", ROLE_PLANNING, record)
    assert expected in material


def test_reference_artifact_time_is_never_a_sample_observation():
    record = {
        "schema_id": "evidence_with_source", "source_id": "sensor", "modality": "sensor",
        "evidence_id": "reference", "entity_refs": ["room"],
        "observed_at": "2026-11-29T23:43:46Z", "received_at": "2026-11-29T23:43:46Z",
        "payload": {"measurement_role": "independent_operating_reference",
                    "readings": [{"simulation_second": 4200, "value": 298.1}]},
        "raw_ref": "simulation:exercise/source/reference", "parent_evidence_ids": [],
        "processing_steps": [{"operation": "select_saved_physical_points_and_times", "producer": "building_operating_reference"}],
    }
    assert operator_time_labels(record)[0]["clock"] == "reference_record_time_not_sample_time"


def test_handoff_planning_requests_discriminating_evidence_without_rewriting_saved_result():
    import copy
    import json

    saved = {"recommended_decision": "human_handoff", "outcome": {
        "status": "human_handoff", "reason": "Two supported explanations remain.",
        "operator_decision_requested": "Review the saved readings."}}
    original = copy.deepcopy(saved)
    instructions = operator_response_instructions("Keep exact registered sources.", ROLE_PLANNING, saved)
    assert "observation or read-only comparison" in instructions
    assert "how each result changes the next decision" in instructions
    assert "mapped equipment" in instructions
    assert "first information to establish" in instructions
    assert "supply-air temperature check" in instructions
    assert "measured change or range" in instructions
    assert "do not invent a sensor, value or inspection result" in instructions
    assert operator_response_instructions("Verify unchanged evidence.", ROLE_VERIFICATION, saved) == "Verify unchanged evidence."
    assert saved == original
    assert json.loads(json.dumps(saved))["outcome"]["status"] == "human_handoff"


def test_source_abstention_wording_is_plain_without_rewriting_saved_prose():
    saved = {"outcome": {"reason": "Its source class is null."}}
    instructions = operator_response_instructions("Original", ROLE_PLANNING, saved)
    assert 'Say "The source could not be identified."' in instructions
    assert 'never expose' in instructions
    assert saved["outcome"]["reason"] == "Its source class is null."


def test_thermal_handoff_respects_direction_and_remaining_airflow_uncertainty():
    guidance = operator_response_instructions("Original", ROLE_PLANNING)
    assert "supply air warmer than its applicable target" in guidance
    assert "including cooler air" in guidance
    assert "does not rule out insufficient delivered airflow" in guidance
    assert "before preferring" in guidance
    assert "keep both explanations open" in guidance
    assert "per-room endpoint values in the cited evidence" in guidance
    assert "Keep distinct supported findings" in guidance
    assert "matches a current-command model expectation" in guidance


def test_smoke_handoff_uses_current_observations_without_inventing_site_role():
    guidance = operator_response_instructions("Original", ROLE_PLANNING)
    assert "immediate protective handoff" in guidance
    assert "through the alert cutoff" in guidance
    assert "do not invent a contact" in guidance
    assert "Do not wait for CO" in guidance


def test_plain_limits_keep_action_relevant_missing_evidence_without_runtime_rewrite():
    saved={"outcome":{"reason":"Existing accepted posterior 49.7%; supply reading missing."}}
    before=saved["outcome"]["reason"]
    instructions=operator_response_instructions("Original",ROLE_PLANNING,saved)
    assert "one or two plain sentences" in instructions
    assert "Do not hide an unavailable reading" in instructions
    assert "raw posterior percentages" in instructions
    assert saved["outcome"]["reason"]==before


def test_operational_prose_keeps_provenance_out_of_source_uncertainty_and_action_short():
    instructions=operator_response_instructions("Original",ROLE_PLANNING)
    assert "Do not use demo, exercise or simulation status as the reason" in instructions
    assert "first concrete step in one sentence" in instructions
    assert "'Details: ...'" in instructions
    assert "Keep urgent safety actions visible" in instructions
    assert "do not present the conditional follow-up as approved" in instructions
