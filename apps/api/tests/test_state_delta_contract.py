"""STATE-02A (#18): the state_delta@1.0.0 contract and its wire fixtures."""

import copy
import json
from pathlib import Path
from typing import Any  # JSON fixtures intentionally include malformed boundary inputs.

import pytest
from pydantic import ValidationError
from state_fixtures import (
    CAMERA,
    GUARD,
    GUARD_CONFLICT,
    SMOKE,
    add_evidence,
    delta_doc,
    fire_history,
    fire_history_docs,
    ref,
)

from incident_platform.contracts.envelope import EnvelopeError
from incident_platform.contracts.strict_json import InvalidJsonError
from incident_platform.state import (
    StateDeltaValidationError,
    dump_state_delta,
    load_state_delta_json,
    parse_state_delta,
)

FIXTURES = Path(__file__).parent / "fixtures" / "state_delta" / "fire-conflicting"
# --- #18: the delta contract ------------------------------------------------------


@pytest.mark.parametrize("path", sorted(FIXTURES.glob("delta-*.json")), ids=lambda p: p.stem)
def test_committed_wire_fixtures_round_trip(path: Path) -> None:
    raw = path.read_text("utf-8")

    parsed = load_state_delta_json(raw)

    assert dump_state_delta(parsed) == json.loads(raw)
    assert parsed.to_state_version == parsed.from_state_version + 1


def test_wire_fixtures_are_the_documented_history() -> None:
    on_disk = [json.loads(p.read_text("utf-8")) for p in sorted(FIXTURES.glob("delta-*.json"))]

    assert on_disk == fire_history_docs()


def test_a_delta_records_actor_cause_time_versions_and_references() -> None:
    proposed = fire_history()[1]

    assert (proposed.from_state_version, proposed.to_state_version) == (1, 2)
    assert (proposed.actor.kind, proposed.actor.actor_id) == ("agent", "b2-agent")
    assert proposed.cause == "New evidence was integrated."
    assert proposed.created_at == "2026-10-22T10:01:00.000000Z"
    assert [r.evidence_id for r in proposed.references.evidence_refs] == [CAMERA]
    assert [change.op for change in proposed.changes] == [
        "add_evidence_ref",
        "add_evidence_ref",
        "assess_hypothesis",
    ]


INVALID_DELTA_CASES: list[tuple[str, dict[str, Any], str]] = [
    ("non-adjacent", {"to_state_version": 3}, "NON_ADJACENT_STATE_VERSIONS"),
    ("negative-version", {"from_state_version": -1, "to_state_version": 0}, "greater_than_equal"),
    ("blank-cause", {"cause": "  "}, "BLANK_TEXT"),
    ("naive-time", {"created_at": "2026-10-22T10:00:00"}, "INVALID_TIMESTAMP"),
    ("actor-kind", {"actor": {"kind": "robot", "actor_id": "x", "role": None}}, "literal_error"),
    ("no-changes", {"changes": []}, "EMPTY_DELTA"),
    ("unknown-op", {"changes": [{"op": "delete_state"}]}, "union_tag_invalid"),
    ("extra-field", {"evidence_variant": "conflicting"}, "extra_forbidden"),
    ("cross-run-reference", {"references": {
        "evidence_refs": [ref(SMOKE, run_id="run-other")], "sop_refs": [], "digital_twin_refs": []
    }}, "CROSS_RUN_EVIDENCE_REFERENCE"),
    ("cross-run-add",
     {"changes": [{"op": "add_evidence_ref", "evidence_ref": ref(SMOKE, "run-other")}]},
     "CROSS_RUN_EVIDENCE_REFERENCE"),
    ("resolved-new-conflict", {"changes": [{"op": "add_conflict", "conflict": {
        **GUARD_CONFLICT, "status": "resolved",
        "resolution_basis": {"kind": "evidence", "evidence_ref": ref(GUARD)},
    }}]}, "NEW_CONFLICT_MUST_BE_UNRESOLVED"),
    ("operator-basis-from-agent", {"changes": [{
        "op": "resolve_conflict", "conflict_id": "c",
        "resolution_basis": {"kind": "operator", "decision_id": "d"},
    }]}, "OPERATOR_BASIS_REQUIRES_OPERATOR"),
    ("resolution-cannot-replace-propositions", {"changes": [{
        "op": "resolve_conflict", "conflict_id": "conflict-guard-reports",
        "resolution_basis": {"kind": "evidence", "evidence_ref": ref(CAMERA)},
        "propositions": ["Replacement claim A.", "Replacement claim B."],
    }]}, "extra_forbidden"),
    ("resolution-cannot-replace-evidence", {"changes": [{
        "op": "resolve_conflict", "conflict_id": "conflict-guard-reports",
        "resolution_basis": {"kind": "evidence", "evidence_ref": ref(CAMERA)},
        "evidence_refs": [ref(SMOKE)],
    }]}, "extra_forbidden"),
    ("duplicate-reference", {"references": {
        "evidence_refs": [ref(SMOKE), ref(SMOKE)], "sop_refs": [], "digital_twin_refs": []
    }}, "DUPLICATE_SET_ELEMENT"),
    ("unknown-counter", {"changes": [{"op": "increment_routing_counter", "counter": "budget"}]},
     "literal_error"),
]


@pytest.mark.parametrize(
    ("override", "code"),
    [case[1:] for case in INVALID_DELTA_CASES],
    ids=[case[0] for case in INVALID_DELTA_CASES],
)
def test_invalid_deltas_are_rejected(override: dict[str, Any], code: str) -> None:
    document = delta_doc(0, add_evidence(SMOKE))
    document.update(copy.deepcopy(override))

    with pytest.raises(StateDeltaValidationError) as raised:
        parse_state_delta(document)

    assert code in [v.code for v in raised.value.violations]
    assert raised.value.to_dict()["schema_id"] == "state_delta"


def test_reader_checks_envelope_and_strict_json() -> None:
    with pytest.raises(EnvelopeError):
        parse_state_delta({**delta_doc(0, add_evidence(SMOKE)), "schema_version": "1.1.0"})
    with pytest.raises(StateDeltaValidationError):
        parse_state_delta([])
    with pytest.raises(InvalidJsonError):
        load_state_delta_json('{"delta_id": "a", "delta_id": "b"}')


def test_exports_revalidate_unvalidated_copies() -> None:
    proposed = fire_history()[0]
    bypass = proposed.model_copy(update={"to_state_version": 9})

    with pytest.raises(StateDeltaValidationError):
        dump_state_delta(bypass)


def test_deltas_are_immutable() -> None:
    with pytest.raises(ValidationError):
        fire_history()[0].cause = "edited"  # history is never edited


@pytest.mark.parametrize(
    ("change", "location"),
    [
        ({"op": "add_hypothesis", "hypothesis": {
            "hypothesis_id": "hyp-cross-run", "statement": "A synthetic hypothesis.",
            "assessment": "unknown", "evidence_refs": [ref(SMOKE, "run-other")],
        }}, ("hypothesis", "evidence_refs", 0)),
        ({"op": "assess_hypothesis", "hypothesis_id": "hyp-fire-room-201",
          "assessment": "unknown", "evidence_refs": [ref(SMOKE, "run-other")]},
         ("evidence_refs", 0)),
        ({"op": "add_conflict", "conflict": {
            **GUARD_CONFLICT, "evidence_refs": [ref(SMOKE, "run-other")],
        }}, ("conflict", "evidence_refs", 0)),
        ({"op": "resolve_conflict", "conflict_id": "conflict-guard-reports",
          "resolution_basis": {"kind": "evidence", "evidence_ref": ref(SMOKE, "run-other")}},
         ("resolution_basis", "evidence_ref")),
        ({"op": "resolve_missing_information", "missing_information_id": "missing-reinspection",
          "resolution_basis": {"kind": "evidence", "evidence_ref": ref(SMOKE, "run-other")}},
         ("resolution_basis", "evidence_ref")),
        ({"op": "replace_current_plan", "current_plan": [{
            "plan_step_id": "plan-cross-run", "description": "Review synthetic data.",
            "evidence_refs": [ref(SMOKE, "run-other")], "sop_refs": [], "digital_twin_refs": [],
        }]}, ("current_plan", 0, "evidence_refs", 0)),
        ({"op": "set_recommendation", "recommendation_verification": {
            "recommendation_id": "rec-cross-run", "summary": "A synthetic recommendation.",
            "verification_status": "uncertain", "evidence_refs": [ref(SMOKE, "run-other")],
        }}, ("recommendation_verification", "evidence_refs", 0)),
    ],
    ids=["hypothesis", "assessment", "conflict", "conflict-basis", "missing-basis",
         "plan", "recommendation"],
)
def test_nested_change_references_cannot_cite_another_run(
    change: dict[str, Any], location: tuple[str | int, ...]
) -> None:
    with pytest.raises(StateDeltaValidationError) as raised:
        parse_state_delta(delta_doc(0, [change]))

    assert [(violation.code, violation.loc) for violation in raised.value.violations] == [
        ("CROSS_RUN_EVIDENCE_REFERENCE", ("changes", 0, *location, "run_id")),
    ]
