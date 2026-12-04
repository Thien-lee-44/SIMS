"""Check how state becomes JSON bytes and a SHA-256 hash."""

import copy
from hashlib import sha256
from typing import Any

import pytest

from incident_platform.contracts.artifact_references import JSON_FORMAT_RFC8785, SHA256_ALGORITHM
from incident_platform.contracts.procedure_applicability import SOP_APPLIES
from incident_platform.state import (
    IncidentStateValidationError,
    hash_incident_state,
    incident_state_json_bytes,
    load_incident_state_json,
    parse_incident_state,
)
from incident_platform.state.model import PLAN_SUPPORTED, PLAN_UNCERTAIN


def valid_doc() -> dict[str, object]:
    evidence_one = {"run_id": "run-1", "evidence_id": "ev-1"}
    evidence_two = {"run_id": "run-1", "evidence_id": "ev-2"}
    return {
        "schema_id": "incident_state",
        "run_id": "run-1",
        "incident_id": "incident-1",
        "state_version": 1,
        "hypotheses": [
            {
                "hypothesis_id": "hyp-2",
                "statement": "A secondary hypothesis.",
                "assessment": "unknown",
                "evidence_refs": [evidence_two, evidence_one],
            },
            {
                "hypothesis_id": "hyp-1",
                "statement": "The primary hypothesis.",
                "assessment": PLAN_SUPPORTED,
                "evidence_refs": [evidence_one],
            },
        ],
        "evidence_refs": [evidence_two, evidence_one],
        "conflicts": [
            {
                "conflict_id": "conflict-1",
                "propositions": ["sensor reports smoke", "camera shows no smoke"],
                "evidence_refs": [evidence_two, evidence_one],
                "status": "unresolved",
                "resolution_basis": None,
            }
        ],
        "mandatory_missing_information": [
            {
                "missing_information_id": "missing-1",
                "question": "Has the area been inspected?",
                "required_by": "fire-sop-inspection",
                "candidate_source_or_tool_ids": ["field-tool-b", "field-tool-a"],
            }
        ],
        "sop_applicability": [
            {
                "sop_id": "fire-sop",
                "step_set": "basic_steps",
                "step_id": "inspect-area",
                "applicability": SOP_APPLIES,
                "reason": "Inspection is required for the reported smoke.",
            }
        ],
        "digital_twin_context_refs": [
            {
                "map_id": "campus-a",
                "map_revision": "sample_locations",
                "entity_ids": ["room-202", "room-201"],
                "relation_ids": ["adjacent-to", "contains"],
                "resolution_status": "resolved",
            }
        ],
        "current_plan": [
            {
                "plan_step_id": "plan-step-1",
                "description": "Inspect \"café\"\u2028now.",
                "evidence_refs": [evidence_two, evidence_one],
                "sop_refs": [
                    {
                        "sop_id": "fire-sop",
                        "step_set": "basic_steps",
                        "step_id": "inspect-area",
                    }
                ],
                "digital_twin_refs": [
                    {
                        "map_id": "campus-a",
                        "map_revision": "sample_locations",
                        "entity_ids": ["room-202", "room-201"],
                        "relation_ids": ["adjacent-to", "contains"],
                    }
                ],
            },
            {
                "plan_step_id": "plan-step-2",
                "description": "Request operator confirmation.",
                "evidence_refs": [],
                "sop_refs": [],
                "digital_twin_refs": [],
            },
        ],
        "recommendation_verification": {
            "recommendation_id": "recommendation-1",
            "summary": "Inspect room 201.",
            "verification_status": PLAN_UNCERTAIN,
            "evidence_refs": [evidence_two, evidence_one],
        },
        "risk_severity": {"assessment": "unknown"},
        "routing_metadata": {
            "rule_set": "count_source_reads_and_plan_changes",
            "retrieval_count": 0,
            "replan_count": 0,
        },
    }


def test_state_hash_uses_standard_json_bytes_that_load_back() -> None:
    state = parse_incident_state(valid_doc())
    hash_input_bytes = incident_state_json_bytes(state)

    assert hash_input_bytes.startswith(b'{"conflicts":')
    assert b": " not in hash_input_bytes
    assert b", " not in hash_input_bytes
    assert hash_incident_state(load_incident_state_json(hash_input_bytes)) == hash_incident_state(state)


def test_hash_is_stable_when_declared_set_members_are_reordered() -> None:
    document = valid_doc()
    reordered = copy.deepcopy(document)
    for path in (
        ("evidence_refs",),
        ("hypotheses",),
        ("hypotheses", 0, "evidence_refs"),
        ("conflicts", 0, "evidence_refs"),
        ("conflicts", 0, "propositions"),
        ("mandatory_missing_information", 0, "candidate_source_or_tool_ids"),
        ("digital_twin_context_refs", 0, "entity_ids"),
        ("digital_twin_context_refs", 0, "relation_ids"),
        ("current_plan", 0, "evidence_refs"),
        ("current_plan", 0, "digital_twin_refs", 0, "entity_ids"),
        ("current_plan", 0, "digital_twin_refs", 0, "relation_ids"),
        ("recommendation_verification", "evidence_refs"),
    ):
        collection: Any = reordered
        for segment in path:
            collection = collection[segment]
        assert isinstance(collection, list)
        collection.reverse()

    assert hash_incident_state(parse_incident_state(reordered)) == hash_incident_state(
        parse_incident_state(document)
    )


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("routing_metadata", "retrieval_count"), 1),
        (("conflicts", 0, "conflict_id"), "conflict-2"),
        (("conflicts", 0, "propositions"), ["Sensor reports heat", "camera shows no smoke"]),
        (("conflicts", 0, "evidence_refs"), [{"run_id": "run-1", "evidence_id": "ev-1"}]),
        (("conflicts", 0, "status"), "resolved"),
        (("conflicts", 0, "resolution_basis"), {"kind": "operator", "decision_id": "decision-2"}),
        (("mandatory_missing_information", 0, "missing_information_id"), "missing-2"),
        (("mandatory_missing_information", 0, "question"), "Has the second area been inspected?"),
        (("mandatory_missing_information", 0, "required_by"), "The operator requested confirmation."),
        (("mandatory_missing_information", 0, "candidate_source_or_tool_ids"), ["field-tool-a"]),
    ],
    ids=["routing-counter", "conflict-id", "conflicting-propositions", "conflicting-evidence",
         "conflict-status", "resolution-basis", "missing-id", "question", "required-by",
         "candidate-source"],
)
def test_hash_changes_when_a_semantic_state_value_changes(
    path: tuple[str | int, ...], value: object
) -> None:
    document = valid_doc()
    # A changed basis needs a resolved baseline so only its identity changes.
    if path == ("conflicts", 0, "resolution_basis"):
        document["conflicts"][0].update(
            status="resolved", resolution_basis={"kind": "operator", "decision_id": "decision-1"}
        )
    changed = copy.deepcopy(document)
    # A valid resolved status always carries a basis; basis sensitivity is isolated above.
    if path == ("conflicts", 0, "status"):
        changed["conflicts"][0]["resolution_basis"] = {"kind": "operator", "decision_id": "decision-1"}
    # The test data covers several kinds of JSON fields.
    target: Any = changed
    for segment in path[:-1]:
        target = target[segment]
    target[path[-1]] = value

    assert hash_incident_state(parse_incident_state(changed)) != hash_incident_state(
        parse_incident_state(document)
    )


def test_hash_records_the_approved_protocol_identifiers() -> None:
    identity = hash_incident_state(parse_incident_state(valid_doc()))

    assert identity.hash_algorithm == SHA256_ALGORITHM == "sha-256"
    assert identity.json_format == JSON_FORMAT_RFC8785 == "rfc8785"
    assert len(identity.value) == 64
    assert int(identity.value, 16) >= 0


def test_state_hashing_rejects_the_old_version_field() -> None:
    state = parse_incident_state(valid_doc())
    unsafe = state.model_copy(update={"schema_version": "unexpected_format"})

    with pytest.raises(IncidentStateValidationError):
        hash_incident_state(unsafe)


def test_state_json_rejects_duplicate_context_links_with_reordered_sets() -> None:
    document = valid_doc()
    duplicate = copy.deepcopy(document["digital_twin_context_refs"][0])
    duplicate["entity_ids"].reverse()
    duplicate["relation_ids"].reverse()
    document["digital_twin_context_refs"].append(duplicate)
    state = parse_incident_state(document)

    with pytest.raises(IncidentStateValidationError) as caught:
        incident_state_json_bytes(state)

    assert [(item.code, item.loc) for item in caught.value.violations] == [
        ("DUPLICATE_SET_ELEMENT", ("digital_twin_context_refs",))
    ]


def test_incident_state_matches_expected_json_bytes() -> None:
    document = {
        "schema_id": "incident_state",
        "run_id": "state_format_test_run",
        "incident_id": "quoted_state_test_incident",
        "state_version": 7,
        "hypotheses": [
            {
                "hypothesis_id": "quoted_hypothesis",
                "statement": "Quoted \"café\"\u2028line.",
                "assessment": "unknown",
                "evidence_refs": [
                    {"run_id": "state_format_test_run", "evidence_id": "ev-2"},
                    {"run_id": "state_format_test_run", "evidence_id": "ev-1"},
                ],
            }
        ],
        "evidence_refs": [
            {"run_id": "state_format_test_run", "evidence_id": "ev-2"},
            {"run_id": "state_format_test_run", "evidence_id": "ev-1"},
        ],
        "conflicts": [],
        "mandatory_missing_information": [],
        "sop_applicability": [],
        "digital_twin_context_refs": [],
        "current_plan": [],
        "recommendation_verification": None,
        "risk_severity": {"assessment": "unknown"},
        "routing_metadata": {
            "rule_set": "count_source_reads_and_plan_changes",
            "retrieval_count": 0,
            "replan_count": 0,
        },
    }
    expected_bytes = incident_state_json_bytes(parse_incident_state(document))

    expected = (
        b'{"conflicts":[],"current_plan":[],"digital_twin_context_refs":[],'
        b'"evidence_refs":[{"evidence_id":"ev-1","run_id":"state_format_test_run"},'
        b'{"evidence_id":"ev-2","run_id":"state_format_test_run"}],"hypotheses":['
        b'{"assessment":"unknown","evidence_refs":[{"evidence_id":"ev-1",'
        b'"run_id":"state_format_test_run"},{"evidence_id":"ev-2","run_id":"state_format_test_run"}],'
        b'"hypothesis_id":"quoted_hypothesis","statement":"Quoted \\"caf\xc3\xa9\\"'
        b'\xe2\x80\xa8line."}],"incident_id":"quoted_state_test_incident",'
        b'"mandatory_missing_information":[],"recommendation_verification":null,'
        b'"risk_severity":{"assessment":"unknown"},"routing_metadata":'
        b'{"replan_count":0,"retrieval_count":0,"rule_set":"count_source_reads_and_plan_changes"},'
        b'"run_id":"state_format_test_run","schema_id":"incident_state",'
        b'"sop_applicability":[],"state_version":7}'
    )
    assert expected_bytes == expected
    assert sha256(expected_bytes).hexdigest() == (
        "4adf6528f7955b20a81f9e21043a5d6fa52ebbda949b97fee91ffd8d188d19c3"
    )
