"""STATE-01A contract tests for the approved IncidentState v1 component shape."""

import copy
import json
from typing import Any

import pytest

from incident_platform.contracts.envelope import EnvelopeError, EnvelopeErrorCode
from incident_platform.contracts.errors import ArtifactRejectedError
from incident_platform.state import (
    IncidentState,
    IncidentStateValidationError,
    dump_incident_state,
    load_incident_state_json,
    parse_incident_state,
)

Doc = dict[str, Any]
OMITTED = object()


def valid_doc() -> Doc:
    evidence_ref = {"run_id": "run-1", "evidence_id": "ev-1"}
    return {
        "schema_id": "incident_state",
        "schema_version": "1.0.0",
        "run_id": "run-1",
        "incident_id": "incident-1",
        "state_version": 1,
        "hypotheses": [
            {
                "hypothesis_id": "hyp-1",
                "statement": "Smoke may originate in room 201.",
                "assessment": "unknown",
                "evidence_refs": [evidence_ref],
            }
        ],
        "evidence_refs": [evidence_ref],
        "conflicts": [
            {
                "conflict_id": "conflict-1",
                "propositions": ["sensor reports smoke", "camera shows no smoke"],
                "evidence_refs": [evidence_ref],
                "status": "unresolved",
                "resolution_basis": None,
            }
        ],
        "mandatory_missing_information": [
            {
                "missing_information_id": "missing-1",
                "question": "Has the area been inspected?",
                "required_by": "fire-sop-inspection",
                "candidate_source_or_tool_ids": ["field-report-tool"],
            }
        ],
        "sop_applicability": [
            {
                "sop_id": "fire-sop",
                "sop_data_version": "r1",
                "step_id": "inspect-area",
                "applicability": "applicable",
                "reason": "Inspection is required for the reported smoke.",
            }
        ],
        "digital_twin_context_refs": [
            {
                "dt_snapshot_id": "campus-a",
                "dt_snapshot_version": "r1",
                "entity_ids": ["room-201"],
                "relation_ids": ["contains"],
                "resolution_status": "resolved",
            }
        ],
        "current_plan": [
            {
                "plan_step_id": "plan-step-1",
                "description": "Inspect room 201.",
                "evidence_refs": [evidence_ref],
                "sop_refs": [
                    {
                        "sop_id": "fire-sop",
                        "sop_data_version": "r1",
                        "step_id": "inspect-area",
                    }
                ],
                "digital_twin_refs": [
                    {
                        "dt_snapshot_id": "campus-a",
                        "dt_snapshot_version": "r1",
                        "entity_ids": ["room-201"],
                        "relation_ids": ["contains"],
                    }
                ],
            }
        ],
        "recommendation_verification": None,
        "risk_severity": {"assessment": "unknown"},
        "routing_metadata": {
            "rules_version": "state-rules-v1",
            "retrieval_count": 0,
            "replan_count": 0,
        },
    }


def rejection(document: object) -> list[tuple[str, tuple[str | int, ...]]]:
    with pytest.raises(IncidentStateValidationError) as caught:
        parse_incident_state(document)
    return [(violation.code, violation.loc) for violation in caught.value.violations]


def valid_initial_doc() -> Doc:
    document = valid_doc()
    document["state_version"] = 0
    document["sop_applicability"][0]["applicability"] = "unknown"
    document["sop_applicability"][0]["reason"] = "Inspection status is not yet known."
    document["current_plan"] = []
    return document


@pytest.mark.parametrize(
    "required_by",
    ["fire-sop-inspection", "  The operator needs this answer before planning.  ",
     "unknown", "false", "not_applicable"],
)
def test_round_trip_preserves_every_component_and_run_scoped_reference(required_by: str) -> None:
    document = valid_doc()
    document["mandatory_missing_information"][0]["required_by"] = required_by
    state = parse_incident_state(document)

    assert state.evidence_refs[0].run_id == "run-1"
    assert dump_incident_state(state) == document
    assert load_incident_state_json(json.dumps(document)) == state
    assert parse_incident_state(dict(reversed(list(document.items())))) == state
    assert IncidentState.model_validate(state) == state


@pytest.mark.parametrize("field", list(valid_doc()))
def test_every_top_level_field_is_required(field: str) -> None:
    document = valid_doc()
    del document[field]

    if field in {"schema_id", "schema_version"}:
        with pytest.raises(EnvelopeError):
            parse_incident_state(document)
    else:
        assert ("missing", (field,)) in rejection(document)


@pytest.mark.parametrize(
    ("field", "value", "code"),
    [
        ("schema_id", "state", EnvelopeErrorCode.UNKNOWN_SCHEMA_ID),
        ("schema_version", 1, EnvelopeErrorCode.INVALID_SCHEMA_VERSION),
        ("schema_version", "1.0.1", EnvelopeErrorCode.UNSUPPORTED_SCHEMA_VERSION),
    ],
)
def test_exact_envelope_version_is_required(
    field: str, value: object, code: EnvelopeErrorCode
) -> None:
    document = valid_doc()
    document[field] = value

    with pytest.raises(EnvelopeError) as caught:
        parse_incident_state(document)

    assert caught.value.code is code


def test_evidence_references_are_single_run_scoped_and_unique() -> None:
    document = valid_doc()
    document["evidence_refs"].append({"run_id": "run-2", "evidence_id": "ev-1"})
    assert rejection(document) == [("CROSS_RUN_EVIDENCE_REFERENCE", ("evidence_refs", 1, "run_id"))]

    document = valid_doc()
    document["evidence_refs"].append({"run_id": "run-2", "evidence_id": "ev-1"})
    document["evidence_refs"].append({"run_id": "run-2", "evidence_id": "ev-1"})
    assert ("DUPLICATE_SET_ELEMENT", ("evidence_refs",)) in rejection(document)


def test_unknown_is_not_coerced_to_risk_or_sop_values() -> None:
    document = valid_doc()
    document["risk_severity"] = {"assessment": "high"}
    assert rejection(document)[0][1] == ("risk_severity", "assessment")

    document = valid_doc()
    document["sop_applicability"][0]["applicability"] = "false"
    assert rejection(document)[0][1] == ("sop_applicability", 0, "applicability")


def test_resolved_conflict_requires_an_auditable_basis() -> None:
    document = valid_doc()
    document["conflicts"][0]["status"] = "resolved"
    assert rejection(document) == [
        ("MISSING_RESOLUTION_BASIS", ("conflicts", 0, "resolution_basis"))
    ]

    document["conflicts"][0]["resolution_basis"] = {
        "kind": "evidence",
        "evidence_ref": {"run_id": "run-1", "evidence_id": "ev-2"},
    }
    document["evidence_refs"].append({"run_id": "run-1", "evidence_id": "ev-2"})
    assert parse_incident_state(document).conflicts[0].status == "resolved"

    document = valid_doc()
    document["conflicts"][0]["resolution_basis"] = {
        "kind": "operator",
        "decision_id": "decision-1",
    }
    assert rejection(document) == [
        ("UNEXPECTED_RESOLUTION_BASIS", ("conflicts", 0, "resolution_basis"))
    ]

    document = valid_doc()
    document["conflicts"][0]["status"] = "resolved"
    document["conflicts"][0]["resolution_basis"] = {
        "kind": "sop",
        "sop_id": "fire-sop",
        "step_id": "inspect-area",
    }
    assert (
        "missing",
        ("conflicts", 0, "resolution_basis", "sop", "sop_data_version"),
    ) in rejection(document)


def test_component_ids_and_sop_steps_are_unique() -> None:
    document = valid_doc()
    document["mandatory_missing_information"].append(
        copy.deepcopy(document["mandatory_missing_information"][0])
    )
    assert rejection(document) == [
        (
            "DUPLICATE_COMPONENT_ID",
            ("mandatory_missing_information", 1, "missing_information_id"),
        )
    ]

    document = valid_doc()
    document["sop_applicability"].append(copy.deepcopy(document["sop_applicability"][0]))
    assert rejection(document) == [("DUPLICATE_SOP_STEP", ("sop_applicability", 1))]


def test_all_duplicate_component_id_violations_are_reported_with_indices() -> None:
    document = valid_doc()
    document["hypotheses"].append(copy.deepcopy(document["hypotheses"][0]))
    document["conflicts"].append(copy.deepcopy(document["conflicts"][0]))
    document["current_plan"].append(copy.deepcopy(document["current_plan"][0]))

    assert rejection(document) == [
        ("DUPLICATE_COMPONENT_ID", ("hypotheses", 1, "hypothesis_id")),
        ("DUPLICATE_COMPONENT_ID", ("conflicts", 1, "conflict_id")),
        ("DUPLICATE_COMPONENT_ID", ("current_plan", 1, "plan_step_id")),
    ]


@pytest.mark.parametrize(
    ("path", "value", "code"),
    [
        (("hypotheses", 0, "statement"), " \t", "BLANK_TEXT"),
        (("mandatory_missing_information", 0, "question"), "", "BLANK_TEXT"),
        (("mandatory_missing_information", 0, "required_by"), " ", "BLANK_TEXT"),
        (("sop_applicability", 0, "reason"), "\n", "BLANK_TEXT"),
        pytest.param(("mandatory_missing_information", 0, "question"), None, "string_type",
                     id="null-question"),
        pytest.param(("mandatory_missing_information", 0, "required_by"), None, "string_type",
                     id="null-required-by"),
        pytest.param(("mandatory_missing_information", 0, "question"), False, "string_type",
                     id="boolean-question"),
        pytest.param(("mandatory_missing_information", 0, "required_by"), False, "string_type",
                     id="boolean-required-by"),
        pytest.param(("mandatory_missing_information", 0, "question"), OMITTED, "missing",
                     id="omitted-question"),
        pytest.param(("mandatory_missing_information", 0, "required_by"), OMITTED, "missing",
                     id="omitted-required-by"),
    ],
)
def test_required_free_text_rejects_invalid_values_and_unicode(
    path: tuple[str | int, ...], value: object, code: str
) -> None:
    document = valid_doc()
    # Nested JSON fixtures intentionally include malformed values for boundary tests.
    target: Any = document
    for part in path[:-1]:
        target = target[part]
    if value is OMITTED:
        del target[path[-1]]
    else:
        target[path[-1]] = value
    assert (code, path) in rejection(document)

    document = valid_doc()
    target = document
    for part in path[:-1]:
        target = target[part]
    target[path[-1]] = "bad \ud800"
    assert ("INVALID_UNICODE", path) in rejection(document)


def test_semantic_support_requires_evidence_and_resolved_dt_requires_a_member() -> None:
    document = valid_doc()
    document["hypotheses"][0]["assessment"] = "supported"
    document["hypotheses"][0]["evidence_refs"] = []
    assert ("MISSING_ASSESSMENT_EVIDENCE", ("hypotheses", 0, "evidence_refs")) in rejection(
        document
    )

    document = valid_doc()
    document["recommendation_verification"] = {
        "recommendation_id": "rec-1",
        "summary": "Inspect the room.",
        "verification_status": "supported",
        "evidence_refs": [],
    }
    assert (
        "MISSING_VERIFICATION_EVIDENCE",
        ("recommendation_verification", "evidence_refs"),
    ) in rejection(document)

    document = valid_doc()
    document["digital_twin_context_refs"][0]["entity_ids"] = []
    document["digital_twin_context_refs"][0]["relation_ids"] = []
    assert (
        "EMPTY_RESOLVED_DT_CONTEXT",
        ("digital_twin_context_refs", 0),
    ) in rejection(document)


def test_digital_twin_context_refs_reject_duplicates() -> None:
    document = valid_doc()
    document["digital_twin_context_refs"].append(
        copy.deepcopy(document["digital_twin_context_refs"][0])
    )
    assert rejection(document) == [("DUPLICATE_SET_ELEMENT", ("digital_twin_context_refs",))]


def test_component_references_must_be_declared_by_the_canonical_state() -> None:
    document = valid_doc()
    document["hypotheses"][0]["evidence_refs"] = [{"run_id": "run-1", "evidence_id": "ev-2"}]
    assert rejection(document) == [
        ("UNDECLARED_EVIDENCE_REFERENCE", ("hypotheses", 0, "evidence_refs", 0))
    ]

    document = valid_doc()
    document["conflicts"][0]["propositions"] = ["sensor reports smoke", "sensor reports smoke"]
    assert rejection(document) == [("DUPLICATE_SET_ELEMENT", ("conflicts", 0, "propositions"))]


def test_all_dangling_references_are_reported_with_real_paths() -> None:
    document = valid_doc()
    document["hypotheses"][0]["evidence_refs"] = [{"run_id": "run-1", "evidence_id": "ev-hyp"}]
    document["conflicts"][0]["evidence_refs"] = [{"run_id": "run-1", "evidence_id": "ev-conflict"}]
    document["current_plan"][0]["evidence_refs"] = [{"run_id": "run-1", "evidence_id": "ev-plan"}]
    document["recommendation_verification"] = {
        "recommendation_id": "rec-1",
        "summary": "Inspect the room.",
        "verification_status": "uncertain",
        "evidence_refs": [{"run_id": "run-1", "evidence_id": "ev-rec"}],
    }

    assert rejection(document) == [
        ("UNDECLARED_EVIDENCE_REFERENCE", ("hypotheses", 0, "evidence_refs", 0)),
        ("UNDECLARED_EVIDENCE_REFERENCE", ("conflicts", 0, "evidence_refs", 0)),
        ("UNDECLARED_EVIDENCE_REFERENCE", ("current_plan", 0, "evidence_refs", 0)),
        (
            "UNDECLARED_EVIDENCE_REFERENCE",
            ("recommendation_verification", "evidence_refs", 0),
        ),
    ]


def test_resolution_basis_and_plan_context_references_must_resolve() -> None:
    document = valid_doc()
    document["conflicts"][0]["status"] = "resolved"
    document["conflicts"][0]["resolution_basis"] = {
        "kind": "evidence",
        "evidence_ref": {"run_id": "run-1", "evidence_id": "ev-404"},
    }
    assert rejection(document) == [
        ("UNDECLARED_EVIDENCE_REFERENCE", ("conflicts", 0, "resolution_basis", "evidence_ref"))
    ]

    document = valid_doc()
    document["conflicts"][0]["status"] = "resolved"
    document["conflicts"][0]["resolution_basis"] = {
        "kind": "sop",
        "sop_id": "other-sop",
        "sop_data_version": "r1",
        "step_id": "inspect-area",
    }
    document["current_plan"][0]["digital_twin_refs"][0]["entity_ids"] = ["room-404"]
    assert rejection(document) == [
        ("UNDECLARED_SOP_RESOLUTION_BASIS", ("conflicts", 0, "resolution_basis")),
        ("UNDECLARED_PLAN_DT_REFERENCE", ("current_plan", 0, "digital_twin_refs", 0)),
    ]


@pytest.mark.parametrize("applicability", ["not_applicable", "unknown"])
def test_plan_can_cite_only_applicable_sop_steps(applicability: str) -> None:
    document = valid_doc()
    document["sop_applicability"][0]["applicability"] = applicability

    assert rejection(document) == [("PLAN_STEP_NOT_PERMITTED", ("current_plan", 0, "sop_refs", 0))]


@pytest.mark.parametrize("status", ["unresolved", "ambiguous", "stale"])
def test_plan_can_cite_only_resolved_digital_twin_context(status: str) -> None:
    document = valid_doc()
    document["digital_twin_context_refs"][0]["resolution_status"] = status

    assert rejection(document) == [
        ("PLAN_CONTEXT_NOT_RESOLVED", ("current_plan", 0, "digital_twin_refs", 0))
    ]


@pytest.mark.parametrize(
    ("kind", "evidence_id", "expected"),
    [
        ("evidence", "ev-1", "CIRCULAR_RESOLUTION_BASIS"),
        ("duplicate_or_invalid_record", "ev-2", "INVALID_RECORD_NOT_IN_CONFLICT"),
    ],
)
def test_evidence_resolution_basis_has_non_circular_kind_semantics(
    kind: str, evidence_id: str, expected: str
) -> None:
    document = valid_doc()
    document["evidence_refs"].append({"run_id": "run-1", "evidence_id": "ev-2"})
    document["conflicts"][0].update(
        status="resolved",
        resolution_basis={
            "kind": kind,
            "evidence_ref": {"run_id": "run-1", "evidence_id": evidence_id},
        },
    )

    assert rejection(document) == [(expected, ("conflicts", 0, "resolution_basis", "evidence_ref"))]


def test_duplicate_or_invalid_basis_can_identify_a_conflicting_record() -> None:
    document = valid_doc()
    document["conflicts"][0].update(
        status="resolved",
        resolution_basis={
            "kind": "duplicate_or_invalid_record",
            "evidence_ref": {"run_id": "run-1", "evidence_id": "ev-1"},
        },
    )

    assert parse_incident_state(document).conflicts[0].status == "resolved"


def test_resolution_time_sop_and_dt_statuses_do_not_invalidate_a_later_snapshot() -> None:
    sop_document = valid_doc()
    sop_document["current_plan"] = []
    sop_document["sop_applicability"][0]["applicability"] = "not_applicable"
    sop_document["conflicts"][0].update(
        status="resolved",
        resolution_basis={
            "kind": "sop",
            "sop_id": "fire-sop",
            "sop_data_version": "r1",
            "step_id": "inspect-area",
        },
    )
    assert parse_incident_state(sop_document).conflicts[0].status == "resolved"

    dt_document = valid_doc()
    dt_document["current_plan"] = []
    dt_document["digital_twin_context_refs"][0]["resolution_status"] = "stale"
    dt_document["conflicts"][0].update(
        status="resolved",
        resolution_basis={
            "kind": "digital_twin",
            "dt_snapshot_id": "campus-a",
            "dt_snapshot_version": "r1",
            "entity_id": "room-201",
        },
    )
    assert parse_incident_state(dt_document).conflicts[0].status == "resolved"


def test_version_zero_artifacts_use_the_initial_state_constraints() -> None:
    document = valid_initial_doc()
    assert parse_incident_state(document).state_version == 0

    document["conflicts"][0].update(
        status="resolved",
        resolution_basis={"kind": "operator", "decision_id": "decision-1"},
    )
    assert rejection(document) == [("INVALID_INITIAL_CONFLICT_STATUS", ("conflicts", 0, "status"))]


def test_version_zero_artifact_collects_all_initial_constraint_failures() -> None:
    document = valid_doc()
    document["state_version"] = 0
    document["hypotheses"][0]["assessment"] = "supported"
    document["conflicts"][0].update(
        status="resolved",
        resolution_basis={"kind": "operator", "decision_id": "decision-1"},
    )
    document["recommendation_verification"] = {
        "recommendation_id": "rec-1",
        "summary": "Inspect the room.",
        "verification_status": "uncertain",
        "evidence_refs": [],
    }
    document["routing_metadata"]["retrieval_count"] = 1

    assert rejection(document) == [
        ("INVALID_INITIAL_HYPOTHESIS_ASSESSMENT", ("hypotheses", 0, "assessment")),
        ("INVALID_INITIAL_CONFLICT_STATUS", ("conflicts", 0, "status")),
        ("INVALID_INITIAL_SOP_APPLICABILITY", ("sop_applicability", 0, "applicability")),
        ("UNEXPECTED_INITIAL_PLAN", ("current_plan",)),
        ("UNEXPECTED_INITIAL_RECOMMENDATION", ("recommendation_verification",)),
        ("NONZERO_INITIAL_ROUTING_COUNTER", ("routing_metadata",)),
    ]


def test_export_cannot_create_an_invalid_version_zero_artifact() -> None:
    document = valid_initial_doc()
    document["conflicts"][0].update(
        status="resolved",
        resolution_basis={"kind": "operator", "decision_id": "decision-1"},
    )
    state = IncidentState.model_validate(document)

    with pytest.raises(IncidentStateValidationError) as caught:
        dump_incident_state(state)

    assert [(item.code, item.loc) for item in caught.value.violations] == [
        ("INVALID_INITIAL_CONFLICT_STATUS", ("conflicts", 0, "status"))
    ]


@pytest.mark.parametrize("value", [-1, 2**53, True])
def test_state_version_rejects_negative_unsafe_and_boolean_values(value: object) -> None:
    document = valid_doc()
    document["state_version"] = value
    assert rejection(document)[0][1] == ("state_version",)


@pytest.mark.parametrize("value", [-1, True])
def test_routing_counters_reject_negative_and_boolean_values(value: object) -> None:
    document = valid_doc()
    document["routing_metadata"]["retrieval_count"] = value
    assert rejection(document)[0][1] == ("routing_metadata", "retrieval_count")


def test_nested_ids_and_false_like_hypothesis_values_are_rejected() -> None:
    document = valid_doc()
    document["evidence_refs"][0] = {"run_id": "run-1", "evidence_id": " invalid "}
    assert rejection(document)[0][1] == ("evidence_refs", 0, "evidence_id")

    document = valid_doc()
    document["hypotheses"][0]["assessment"] = "false"
    assert rejection(document)[0][1] == ("hypotheses", 0, "assessment")

    document = valid_doc()
    document["mandatory_missing_information"][0]["candidate_source_or_tool_ids"] = []
    assert (
        parse_incident_state(document).mandatory_missing_information[0].candidate_source_or_tool_ids
        == ()
    )


def test_plan_digital_twin_reference_requires_a_context_member() -> None:
    document = valid_doc()
    document["current_plan"][0]["digital_twin_refs"][0]["entity_ids"] = []
    document["current_plan"][0]["digital_twin_refs"][0]["relation_ids"] = []

    assert rejection(document) == [
        ("EMPTY_DT_REFERENCE", ("current_plan", 0, "digital_twin_refs", 0))
    ]


def test_strict_json_and_dump_revalidation_are_preserved() -> None:
    with pytest.raises(ArtifactRejectedError) as caught:
        load_incident_state_json('{"schema_id":"incident_state","schema_id":"incident_state"}')
    assert caught.value.to_dict()["code"] == "DUPLICATE_JSON_KEY"

    state = parse_incident_state(valid_doc())
    unsafe = state.model_copy(update={"state_version": -1})
    with pytest.raises(IncidentStateValidationError) as caught:
        dump_incident_state(unsafe)
    assert caught.value.violations[0].loc == ("state_version",)


def test_json_schema_is_frozen_and_forbids_unknown_top_level_fields() -> None:
    schema = IncidentState.model_json_schema()
    assert set(schema["required"]) == set(valid_doc())
    assert schema["additionalProperties"] is False

    document = valid_doc()
    document["unexpected"] = True
    assert rejection(document)[0] == ("extra_forbidden", ("unexpected",))
