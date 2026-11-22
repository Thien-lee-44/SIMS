"""STATE-01D tests for IncidentState canonical serialization and identity."""

import copy
from hashlib import sha256
from typing import Any

import pytest

from incident_platform.state import (
    STATE_CANONICALIZATION_ID,
    STATE_HASH_ALGORITHM,
    IncidentStateValidationError,
    canonical_incident_state_bytes,
    hash_incident_state,
    load_incident_state_json,
    parse_incident_state,
)


def valid_doc() -> dict[str, object]:
    evidence_one = {"run_id": "run-1", "evidence_id": "ev-1"}
    evidence_two = {"run_id": "run-1", "evidence_id": "ev-2"}
    return {
        "schema_id": "incident_state",
        "schema_version": "1.0.0",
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
                "assessment": "supported",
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
                        "sop_data_version": "r1",
                        "step_id": "inspect-area",
                    }
                ],
                "digital_twin_refs": [
                    {
                        "dt_snapshot_id": "campus-a",
                        "dt_snapshot_version": "r1",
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
            "verification_status": "uncertain",
            "evidence_refs": [evidence_two, evidence_one],
        },
        "risk_severity": {"assessment": "unknown"},
        "routing_metadata": {
            "rules_version": "state-rules-v1",
            "retrieval_count": 0,
            "replan_count": 0,
        },
    }


def test_canonical_bytes_use_jcs_and_return_a_parseable_semantic_projection() -> None:
    state = parse_incident_state(valid_doc())
    canonical_bytes = canonical_incident_state_bytes(state)

    assert canonical_bytes.startswith(b'{"conflicts":')
    assert b": " not in canonical_bytes
    assert b", " not in canonical_bytes
    assert hash_incident_state(load_incident_state_json(canonical_bytes)) == hash_incident_state(state)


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
    # Paths and values range across intentionally heterogeneous JSON fixture components.
    target: Any = changed
    for segment in path[:-1]:
        target = target[segment]
    target[path[-1]] = value

    assert hash_incident_state(parse_incident_state(changed)) != hash_incident_state(
        parse_incident_state(document)
    )


def test_hash_records_the_approved_protocol_identifiers() -> None:
    identity = hash_incident_state(parse_incident_state(valid_doc()))

    assert identity.hash_algorithm == STATE_HASH_ALGORITHM == "sha-256"
    assert identity.canonicalization_id == STATE_CANONICALIZATION_ID == "plan04-jcs-rfc8785-v1"
    assert len(identity.value) == 64
    assert int(identity.value, 16) >= 0


def test_hashing_rejects_an_unsupported_schema_version_before_canonicalization() -> None:
    state = parse_incident_state(valid_doc())
    unsafe = state.model_copy(update={"schema_version": "1.0.1"})

    with pytest.raises(IncidentStateValidationError):
        hash_incident_state(unsafe)


def test_canonicalization_rejects_members_equal_only_after_nested_set_normalization() -> None:
    document = valid_doc()
    duplicate = copy.deepcopy(document["digital_twin_context_refs"][0])
    duplicate["entity_ids"].reverse()
    duplicate["relation_ids"].reverse()
    document["digital_twin_context_refs"].append(duplicate)
    state = parse_incident_state(document)

    with pytest.raises(IncidentStateValidationError) as caught:
        canonical_incident_state_bytes(state)

    assert [(item.code, item.loc) for item in caught.value.violations] == [
        ("DUPLICATE_SET_ELEMENT", ("digital_twin_context_refs",))
    ]


def test_fixed_jcs_golden_vector() -> None:
    document = {
        "schema_id": "incident_state",
        "schema_version": "1.0.0",
        "run_id": "run-golden",
        "incident_id": "incident-golden",
        "state_version": 7,
        "hypotheses": [
            {
                "hypothesis_id": "hyp-golden",
                "statement": "Quoted \"café\"\u2028line.",
                "assessment": "unknown",
                "evidence_refs": [
                    {"run_id": "run-golden", "evidence_id": "ev-2"},
                    {"run_id": "run-golden", "evidence_id": "ev-1"},
                ],
            }
        ],
        "evidence_refs": [
            {"run_id": "run-golden", "evidence_id": "ev-2"},
            {"run_id": "run-golden", "evidence_id": "ev-1"},
        ],
        "conflicts": [],
        "mandatory_missing_information": [],
        "sop_applicability": [],
        "digital_twin_context_refs": [],
        "current_plan": [],
        "recommendation_verification": None,
        "risk_severity": {"assessment": "unknown"},
        "routing_metadata": {
            "rules_version": "state-rules-v1",
            "retrieval_count": 0,
            "replan_count": 0,
        },
    }
    canonical = canonical_incident_state_bytes(parse_incident_state(document))

    expected = (
        b'{"conflicts":[],"current_plan":[],"digital_twin_context_refs":[],'
        b'"evidence_refs":[{"evidence_id":"ev-1","run_id":"run-golden"},'
        b'{"evidence_id":"ev-2","run_id":"run-golden"}],"hypotheses":['
        b'{"assessment":"unknown","evidence_refs":[{"evidence_id":"ev-1",'
        b'"run_id":"run-golden"},{"evidence_id":"ev-2","run_id":"run-golden"}],'
        b'"hypothesis_id":"hyp-golden","statement":"Quoted \\"caf\xc3\xa9\\"'
        b'\xe2\x80\xa8line."}],"incident_id":"incident-golden",'
        b'"mandatory_missing_information":[],"recommendation_verification":null,'
        b'"risk_severity":{"assessment":"unknown"},"routing_metadata":'
        b'{"replan_count":0,"retrieval_count":0,"rules_version":"state-rules-v1"},'
        b'"run_id":"run-golden","schema_id":"incident_state",'
        b'"schema_version":"1.0.0","sop_applicability":[],"state_version":7}'
    )
    assert canonical == expected
    assert sha256(canonical).hexdigest() == (
        "cfdbedbd4aeeeb59195c4c6730472e041139778729089ef778170b77ff5393af"
    )
