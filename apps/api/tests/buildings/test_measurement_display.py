"""Display numbers and clocks are resolved from cited samples, never model prose."""
import json
from datetime import datetime

from incident_platform.agents.role_ids import ROLE_PLANNING
from incident_platform.buildings.analysis.measurement_display import cited_measurement_groups
from incident_platform.inference.model import Message, RunContext


def material():
    context = RunContext(run_id="run", incident_id="incident", trace_id="trace", state_version=1, role=ROLE_PLANNING)
    sample = {"simulation_second": 600, "simulated_observed_at": "2026-01-01T00:10:00Z",
              "received_at": "2026-11-30T01:16:16.547Z", "reading": {
                  "point": "sensor_y", "entity_id": "sensor", "kind": "temperature", "unit": "K", "value": 298.15}}
    path = {"point": "sensor_y", "entity_id": "sensor", "room_id": "room", "equipment_ids": [], "relation_ids": []}
    record = {"schema_id": "evidence_with_source", "evidence_id": "measured", "entity_refs": ["sensor"],
              "observed_at": sample["received_at"], "payload": {"signal": "temperature", "unit": "K", "value": 298.15}}
    reference = {"schema_id": "evidence_with_source", "evidence_id": "reference", "entity_refs": ["sensor"],
                 "observed_at": "2020-01-01T00:00:00Z", "payload": {"measurement_role": "independent_operating_reference",
                   "point": "sensor_y", "signal": "temperature", "unit": "K", "readings": [{"simulation_second": 600, "value": 297.15}]}}
    saved = {"incident_id": "incident", "history": [sample], "latest": [sample], "paths": [path]}
    answer = {"assessment": {"claims": [{"evidence_refs": [
        {"schema_id": "evidence_with_source", "run_id": "run", "evidence_id": name} for name in ("measured", "reference")]}]}}
    return context, saved, record, reference, answer


def request_messages(saved, record, reference):
    return (Message(role="user", content=json.dumps({"saved_building_context": saved})),
            Message(role="user", content=json.dumps({"role_input": {"stored_evidence_records": [record, reference]}})))


def test_display_uses_cited_sample_collection_time_and_same_channel_reference():
    context, saved, record, reference, answer = material()
    result = cited_measurement_groups(request_messages(saved, record, reference), context, answer)
    assert len(result) == 1
    sample = result[0]["samples"][0]
    assert datetime.fromisoformat(sample["collected_at"]) == datetime.fromisoformat("2026-11-30T01:16:16.547Z")
    assert sample["reported_value"] == 298.15
    assert sample["operating_references"][0]["reference_value"] == 297.15
    assert "simulated_observed_at" not in sample and "display_time" not in sample


def test_display_rejects_other_incident_uncited_report_and_mismatched_capture():
    context, saved, record, reference, answer = material()
    assert cited_measurement_groups(request_messages({**saved, "incident_id": "other"}, record, reference), context, answer) == ()
    assert cited_measurement_groups(request_messages(saved, record, reference), context, {}) == ()
    record["observed_at"] = "2026-11-30T01:16:17Z"
    assert cited_measurement_groups(request_messages(saved, record, reference), context, answer) == ()


def test_display_does_not_substitute_a_different_reference_point_or_unit():
    context, saved, record, reference, answer = material()
    reference["payload"]["point"] = "other_y"
    result = cited_measurement_groups(request_messages(saved, record, reference), context, answer)
    assert result[0]["samples"][0]["operating_references"] == []


def test_draft_display_binds_original_planning_scope_without_accepting_it(monkeypatch):
    from types import SimpleNamespace

    import incident_platform.buildings.analysis.building_analysis as module
    from incident_platform.persistence.roles.five_role_records import FiveRoleCallReserved

    context, saved, record, reference, answer = material()
    messages = request_messages(saved, record, reference)
    scope = object()
    reservation = FiveRoleCallReserved.model_construct(
        request=SimpleNamespace(context=context, messages=messages), payload_scope=scope,
    )
    history = SimpleNamespace(events=(SimpleNamespace(observation=reservation),))
    payload = object()
    monkeypatch.setattr(module, "_saved_model_response", lambda *args: {"content": "{}"})
    monkeypatch.setattr(module, "CommonRoleResponse", SimpleNamespace(
        model_validate=lambda value: SimpleNamespace(payload=payload),
    ))
    def bind(value, selected):
        assert value is payload and selected is scope
        return SimpleNamespace(model_dump=lambda **kwargs: answer)
    monkeypatch.setattr(module, "bind_semantic_payload", bind)
    result = module._saved_measurement_display(history, None)
    assert result[0]["samples"][0]["evidence_id"] == "measured"
    monkeypatch.setattr(module, "_saved_model_response", lambda *args: {"content": "invalid"})
    assert module._saved_measurement_display(history, None) == ()


def test_comparison_arithmetic_distinguishes_representation_from_wrong_difference():
    from decimal import Decimal

    from incident_platform.buildings.analysis.request_context import comparison_arithmetic

    measured, reference = 298.1273069872611, 298.10886975089744
    comparison = comparison_arithmetic(measured, reference)
    expected = float(Decimal(str(measured)) - Decimal(str(reference)))
    assert comparison["reported_minus_reference"] == expected
    bound = comparison["representation_error_bound"]
    assert abs((measured - reference) - expected) <= bound
    assert abs(0.0184 - expected) > bound
    assert abs(-expected - expected) > bound


def test_comparison_arithmetic_keeps_flow_quantity_and_rejects_nonfinite_values():
    import pytest

    from incident_platform.buildings.analysis.request_context import comparison_arithmetic

    comparison = comparison_arithmetic(0.12, 0.20)
    assert comparison["reported_minus_reference"] == -0.08
    assert comparison["representation_error_bound"] < 0.001
    with pytest.raises(ValueError):
        comparison_arithmetic(float("nan"), 0.20)


def test_cited_model_expectation_requires_exact_measured_identity_time_and_value():
    from copy import deepcopy

    context, saved, record, reference, answer = material()
    model = {"schema_id": "evidence_with_source", "evidence_id": "model",
             "source_id": "room", "modality": "sensor", "entity_refs": ["sensor"],
             "observed_at": record["observed_at"], "received_at": record["observed_at"],
             "payload": {"measurement_role": "physical_model_expectation", "readings": [
                 {"point": "sensor_y", "entity_id": "sensor", "quantity": "temperature", "unit": "K",
                  "value": 298.15, "model_expected_value": 297.8, "collected_at": record["observed_at"]}]},
             "raw_ref": "model:room", "processing_steps": [{"operation": "read_published_controller_and_model_expectation", "producer": "building_observation"}], "parent_evidence_ids": []}
    answer["assessment"]["claims"][0]["evidence_refs"].append(
        {"schema_id": "evidence_with_source", "run_id": "run", "evidence_id": "model"})
    def display(candidate):
        messages = request_messages(saved, record, reference) + (Message(role="user", content=json.dumps(
            {"role_input": {"stored_evidence_records": [candidate]}})),)
        return cited_measurement_groups(messages, context, answer)[0]["samples"][0]
    model["payload"]["model_supply_temperature"] = {"value": 288.15, "unit": "K", "basis": "Design setpoint, not measured"}
    messages = request_messages(saved, record, reference) + (Message(role="user", content=json.dumps(
        {"role_input": {"stored_evidence_records": [model]}})),)
    group = cited_measurement_groups(messages, context, answer)[0]
    assert group["model_parameters"] == [{"evidence_id": "model", "quantity": "temperature", "unit": "K", "value": 288.15,
                                           "basis": "Design setpoint, not measured"}]
    result = display(model)
    assert result["model_expectations"] == [{"evidence_id": "model", "expected_value": 297.8}]
    assert result["operating_references"][0]["reference_value"] == 297.15
    for key, wrong in (("point", "other_y"), ("entity_id", "other"), ("unit", "degC"),
                       ("quantity", "airflow"), ("value", 298.16), ("collected_at", "2026-11-30T01:16:17Z")):
        changed = deepcopy(model); changed["payload"]["readings"][0][key] = wrong
        assert display(changed)["model_expectations"] == []
    duplicate = deepcopy(model); duplicate["payload"]["readings"] *= 2
    assert display(duplicate)["model_expectations"] == []
    answer["assessment"]["claims"][0]["evidence_refs"].pop()
    assert display(model)["model_expectations"] == []


def test_indicator_display_clock_uses_validated_observation_not_receipt_or_reference_import():
    from incident_platform.buildings.analysis.measurement_display import operator_display_metadata

    context, saved, _, _, _ = material()
    indicator = {"schema_id": "evidence_with_source", "evidence_id": "indicator",
        "source_id": "observed_indicator", "modality": "sensor", "entity_refs": ["room"],
        "observed_at": "2026-12-01T07:05:21Z", "received_at": "2026-12-01T07:05:22Z",
        "payload": {"illustration": True}, "raw_ref": "observation:indicator", "parent_evidence_ids": [],
        "processing_steps": [{"operation": "read_fire_illustration", "producer": "observed_safety_indicator"}]}
    messages = request_messages(saved, indicator, {})
    times, _ = operator_display_metadata(messages, context)
    assert len(times) == 1
    assert times[0]["timestamp"] == indicator["observed_at"]
    assert times[0]["clock"] == "illustration_indicator_recorded"
    assert operator_display_metadata(request_messages({**saved, "incident_id": "other"}, indicator, {}), context) == ((), {})
    indicator["payload"]["measurement_role"] = "independent_operating_reference"
    assert operator_display_metadata(request_messages(saved, indicator, {}), context)[0] == ()


def test_co_display_uses_only_cited_room_and_time_with_explicit_simulation_basis():
    import json

    from incident_platform.buildings.analysis.measurement_display import cited_tracer_groups
    from incident_platform.inference.model import Message
    record = {"schema_id":"evidence_with_source","evidence_id":"smoke_report","source_id":"indicator",
        "modality":"sensor","entity_refs":["room"],"observed_at":"2026-12-01T08:01:00Z",
        "received_at":"2026-12-01T08:01:01Z","payload":{"illustration":True,"co_samples":[
            {"point_id":"co_room","room_id":"room","observed_at":"2026-12-01T08:00:00Z","value":0.4},
            {"point_id":"co_room","room_id":"room","observed_at":"2026-12-01T08:01:00Z","value":0.49},
            {"point_id":"co_room","room_id":"room","observed_at":"2026-12-01T08:02:00Z","value":4},
            {"point_id":"co_other","room_id":"other","observed_at":"2026-12-01T08:01:00Z","value":5}]},
        "raw_ref":"observation:exercise/indicator/report","processing_steps":[{"operation":"read_fire_illustration","producer":"sensor"}],"parent_evidence_ids":[]}
    messages=(Message(role="user",content=json.dumps({"role_input":{"stored_evidence_records":[record]}})),)
    groups=cited_tracer_groups(messages,{"smoke_report"},"2026-12-01T08:01:02Z")
    assert len(groups)==1 and groups[0]["basis"]=="simulated_zone_mass_balance"
    assert [row["reported_value"] for row in groups[0]["samples"]]==[0.4,0.49]
    assert all(row["simulation_second"] is None for row in groups[0]["samples"])
    assert cited_tracer_groups(messages,set(),"2026-12-01T08:01:02Z")==[]
    assert cited_tracer_groups(messages,{"smoke_report"},"2026-12-01T08:00:59Z")==[]
