"""Check the identity and contents of a saved state."""

import copy
import json
from dataclasses import asdict
from hashlib import sha256
from typing import Any  # These tests pass JSON with different shapes and invalid values.

import pytest
import rfc8785
from incident_state_test_data import delta, fire_history, initial_state
from pydantic import ValidationError

from incident_platform.contracts.errors import (
    INVALID_JSON_VALUE,
    JSON_ENCODING_FAILED,
    NOT_AN_OBJECT,
)
from incident_platform.contracts.strict_json import InvalidJsonError
from incident_platform.state import (
    SavedIncidentState,
    SavedStateValidationError,
    apply_state_delta,
    dump_saved_state,
    hash_incident_state,
    hash_saved_state,
    incident_state_json_bytes,
    load_saved_state_json,
    parse_saved_state,
    replay_state_deltas,
    saved_state_hash_bytes,
)
from incident_platform.state.binding import StateBinding, bind_incident_state, dump_state_binding

Doc = dict[str, Any]


def saved_state_data(version: int = 3) -> Doc:
    state = replay_state_deltas(initial_state(), fire_history()[:version]).state
    return {
        "schema_id": "saved_incident_state",
        "saved_state_id": "first_save",
        "saved_at": "2026-10-24T10:00:00.000000Z",
        "state_binding": dump_state_binding(bind_incident_state(state)),
        "delta_contract": {
            "schema_id": "state_delta",
            "change_rule": "update_open_incident",
        },
        "checkpoint": {"kind": "delta", "delta_id": fire_history()[version - 1].delta_id}
        if version
        else {"kind": "initial"},
        "state": state.model_dump(mode="json"),
    }


def failures(document: object) -> list[tuple[str, tuple[str | int, ...]]]:
    with pytest.raises(SavedStateValidationError) as rejected:
        parse_saved_state(document)
    assert rejected.value.to_dict()["schema_id"] == "saved_incident_state"
    return [(v.code, v.loc) for v in rejected.value.violations]


@pytest.mark.parametrize("version", [0, 3, 6])
def test_saved_state_record_is_read_only_and_keeps_its_state_binding(version: int) -> None:
    document = saved_state_data(version)
    parsed = load_saved_state_json(json.dumps(document).encode())
    assert dump_saved_state(parsed) == document
    assert type(parsed.state_binding) is StateBinding
    assert parsed.state_binding.state_hash.value == hash_incident_state(parsed.state).value
    assert (
        parsed.delta_contract.change_rule
        != parsed.state.routing_metadata.rule_set
    )
    with pytest.raises(ValidationError):
        parsed.saved_state_id = "changed"
    exported = dump_saved_state(parsed)
    exported["state"]["hypotheses"][0]["statement"] = "Changed detached copy."
    assert dump_saved_state(parsed) == document


@pytest.mark.parametrize("field", list(saved_state_data()))
def test_saved_state_reader_requires_every_record_field(field: str) -> None:
    document = saved_state_data()
    del document[field]
    assert ("missing", (field,)) in failures(document)


def test_saved_state_reader_rejects_the_previous_format() -> None:
    document = saved_state_data()
    document["schema_id"] = "unsupported_saved_state"
    document["schema_version"] = "unexpected_format"
    assert ("literal_error", ("schema_id",)) in failures(document)
    assert ("extra_forbidden", ("schema_version",)) in failures(document)


@pytest.mark.parametrize("value", [None, [], False])
def test_non_objects_are_structured_rejections(value: object) -> None:
    assert failures(value) == [(NOT_AN_OBJECT, ())]


@pytest.mark.parametrize(
    "field,value",
    [("run_id", "another-run"), ("incident_id", "another-incident"), ("state_version", 4)],
)
def test_state_link_rejects_the_wrong_state_id(field: str, value: object) -> None:
    document = saved_state_data()
    document["state_binding"][field] = value
    assert ("SAVED_STATE_BINDING_MISMATCH", ("state_binding", field)) in failures(document)


def test_hash_and_checkpoint_errors_are_reported_independently() -> None:
    document = saved_state_data()
    document["state_binding"]["state_hash"]["value"] = "0" * 64
    document["checkpoint"] = {"kind": "initial"}
    assert failures(document) == [
        ("SAVED_STATE_HASH_MISMATCH", ("state_binding", "state_hash")),
        ("SAVED_STATE_CHECKPOINT_MISMATCH", ("checkpoint",)),
    ]


@pytest.mark.parametrize(
    "version,checkpoint", [(0, {"kind": "delta", "delta_id": "d-1"}), (3, {"kind": "initial"})]
)
def test_initial_and_positive_checkpoint_tags_are_distinct(version: int, checkpoint: Doc) -> None:
    document = saved_state_data(version)
    document["checkpoint"] = checkpoint
    assert ("SAVED_STATE_CHECKPOINT_MISMATCH", ("checkpoint",)) in failures(document)


@pytest.mark.parametrize("field", ["state", "state_binding"])
@pytest.mark.parametrize(
    "key,value,code",
    [
        ("schema_id", "unknown", "literal_error"),
        ("schema_version", "unexpected_format", "extra_forbidden"),
    ],
)
def test_embedded_artifact_contracts_are_exact(field: str, key: str, value: str, code: str) -> None:
    document = saved_state_data()
    document[field][key] = value
    assert (code, (field, key)) in failures(document)


def test_replay_rules_use_an_exact_kind_without_a_format_version() -> None:
    document = saved_state_data()
    document["delta_contract"].update(schema_id="unknown", schema_version="unexpected_format")
    assert ("literal_error", ("delta_contract", "schema_id")) in failures(document)
    assert ("extra_forbidden", ("delta_contract", "schema_version")) in failures(document)


def test_transition_rules_are_checked_without_using_routing_metadata() -> None:
    document = saved_state_data()
    document["delta_contract"]["change_rule"] = document["state"]["routing_metadata"][
        "rule_set"
    ]
    assert (
        "UNSUPPORTED_TRANSITION_RULES",
        ("delta_contract", "change_rule"),
    ) in failures(document)


def test_version_zero_state_is_independently_revalidated_before_hashing() -> None:
    document = saved_state_data(0)
    document["state"]["routing_metadata"]["retrieval_count"] = 1
    assert ("NONZERO_INITIAL_ROUTING_COUNTER", ("state", "routing_metadata")) in failures(document)


@pytest.mark.parametrize(
    "path",
    [
        ("state",),
        ("state_binding",),
        ("delta_contract",),
        ("checkpoint",),
        ("state_binding", "state_hash"),
        ("state", "hypotheses", 0),
    ],
)
@pytest.mark.parametrize(
    "operation",
    [
        parse_saved_state,
        dump_saved_state,
        saved_state_hash_bytes,
        hash_saved_state,
    ],
)
def test_nested_unchecked_extras_cannot_be_laundered(
    path: tuple[str | int, ...], operation: Any
) -> None:
    parsed = parse_saved_state(saved_state_data())
    target: Any = parsed
    for part in path:
        target = target[part] if isinstance(part, int) else getattr(target, part)
    target.__dict__["unregistered"] = "untrusted"
    with pytest.raises(SavedStateValidationError) as rejected:
        operation(parsed)
    assert ("extra_forbidden", (*path, "unregistered")) in [
        (v.code, v.loc) for v in rejected.value.violations
    ]


def test_nested_declared_subclass_fields_are_not_silently_dropped() -> None:
    class ExtendedStateBinding(StateBinding):
        audit_note: str

    parsed = parse_saved_state(saved_state_data())
    nested = ExtendedStateBinding(
        **dump_state_binding(parsed.state_binding), audit_note="unregistered"
    )
    bypass = parsed.model_copy(update={"state_binding": nested})
    assert ("extra_forbidden", ("state_binding", "audit_note")) in failures(bypass)


def test_unsafe_copy_invalid_values_reject_at_parse_export_and_hash() -> None:
    parsed = parse_saved_state(saved_state_data())
    bypass = parsed.model_copy(update={"saved_at": "no-time"})
    for operation in (
        parse_saved_state,
        dump_saved_state,
        saved_state_hash_bytes,
        hash_saved_state,
    ):
        with pytest.raises(SavedStateValidationError):
            operation(bypass)
    with pytest.raises(TypeError):
        dump_saved_state({})


def test_json_duplicate_keys_and_source_cycles_are_rejected() -> None:
    with pytest.raises(InvalidJsonError):
        load_saved_state_json('{"schema_id":"saved_incident_state","schema_id":"saved_incident_state"}')
    document = saved_state_data()
    document["state"] = document
    assert (INVALID_JSON_VALUE, ("state",)) in failures(document)


@pytest.mark.parametrize(
    "value", ["2026-10-24T10:00:00", "2026-10-24T10:00:00.1234567Z", None, False]
)
def test_save_time_requires_microsecond_precision_and_a_time_zone(value: object) -> None:
    document = saved_state_data()
    document["saved_at"] = value
    assert failures(document)


def test_equivalent_save_times_have_the_same_hash() -> None:
    document = saved_state_data()
    first = parse_saved_state(document)
    document["saved_at"] = "2026-10-24T17:00:00+07:00"
    assert hash_saved_state(parse_saved_state(document)) == hash_saved_state(first)
    document["saved_at"] = "2020-01-01T00:00:00Z"
    assert parse_saved_state(document).saved_at == "2020-01-01T00:00:00.000000Z"


@pytest.mark.parametrize(
    "field,value",
    [
        ("saved_state_id", "other_save"),
        ("saved_at", "2026-10-25T10:00:00Z"),
        ("checkpoint", {"kind": "delta", "delta_id": "claimed-not-resolved-here"}),
    ],
)
def test_saved_state_record_hash_includes_metadata_but_state_hash_does_not(
    field: str, value: object
) -> None:
    document = saved_state_data()
    original = parse_saved_state(document)
    document[field] = value
    changed = parse_saved_state(document)
    assert original.state_binding.state_hash == changed.state_binding.state_hash
    assert hash_saved_state(original) != hash_saved_state(changed)


def test_saved_state_record_hash_ignores_set_order_but_keeps_plan_order() -> None:
    document = saved_state_data(6)
    second_step = copy.deepcopy(document["state"]["current_plan"][0])
    second_step["plan_step_id"] = "other-step"
    document["state"]["current_plan"].append(second_step)
    document["state_binding"] = dump_state_binding(bind_incident_state(document["state"]))
    original = parse_saved_state(document)
    state_before = incident_state_json_bytes(original.state)
    document["state"]["evidence_refs"].reverse()
    document["state"]["conflicts"][0]["propositions"].reverse()
    reordered = parse_saved_state(document)
    assert saved_state_hash_bytes(original) == saved_state_hash_bytes(reordered)
    assert incident_state_json_bytes(original.state) == state_before
    document["state"]["current_plan"].reverse()
    document["state_binding"] = dump_state_binding(bind_incident_state(document["state"]))
    changed = parse_saved_state(document)
    assert changed.state_binding.state_hash != original.state_binding.state_hash
    assert hash_saved_state(changed) != hash_saved_state(original)
    expected_bytes = saved_state_hash_bytes(original)
    assert expected_bytes == saved_state_hash_bytes(load_saved_state_json(expected_bytes))
    identity = hash_saved_state(original)
    assert asdict(identity) == {
        "value": sha256(expected_bytes).hexdigest(),
        "hash_algorithm": "sha-256",
        "json_format": "rfc8785",
        "hash_fields": "saved_state_record",
    }
    assert set(json.loads(expected_bytes)) == set(saved_state_data())


@pytest.mark.parametrize("version", [0, 3])
def test_matching_hash_does_not_prove_the_state_was_saved(version: int) -> None:
    document = saved_state_data(version)
    document["state"]["hypotheses"][0]["statement"] = "A caller-authored alternative state."
    document["state_binding"] = dump_state_binding(bind_incident_state(document["state"]))
    parsed = parse_saved_state(document)
    assert not hasattr(parsed, "trusted")
    assert hash_saved_state(parsed).value
    document["trusted"] = True
    assert ("extra_forbidden", ("trusted",)) in failures(document)


def test_reading_a_saved_state_keeps_previously_resolved_conflicts() -> None:
    state = replay_state_deltas(initial_state(), fire_history()[:3]).state
    sop = {"sop_id": "example-sop", "step_set": "basic_steps", "step_id": "example-step"}
    state = apply_state_delta(
        state,
        delta(
            3,
            [
                {
                    "op": "set_sop_applicability",
                    "sop_applicability": {
                        **sop,
                        "applicability": "applicable",
                        "reason": "Synthetic test.",
                    },
                },
                {
                    "op": "resolve_conflict",
                    "conflict_id": state.conflicts[0].conflict_id,
                    "resolution_basis": {"kind": "sop", **sop},
                },
            ],
        ),
    )
    state = apply_state_delta(
        state,
        delta(
            4,
            [
                {
                    "op": "set_sop_applicability",
                    "sop_applicability": {
                        **sop,
                        "applicability": "not_applicable",
                        "reason": "Later synthetic reevaluation.",
                    },
                }
            ],
        ),
    )
    document = saved_state_data()
    document.update(
        state=state.model_dump(mode="json"),
        state_binding=dump_state_binding(bind_incident_state(state)),
        checkpoint={"kind": "delta", "delta_id": "check_procedure_again"},
    )
    assert parse_saved_state(document).state.conflicts[0].status == "resolved"


@pytest.mark.parametrize("field", ["state_binding", "delta_contract", "checkpoint", "state"])
def test_nested_null_objects_are_rejected(field: str) -> None:
    document = saved_state_data()
    document[field] = None
    assert failures(document)


@pytest.mark.parametrize(
    "field,value",
    [("value", "not-a-digest"), ("hash_algorithm", "other"), ("json_format", "other")],
)
def test_state_link_rechecks_its_hash_format(field: str, value: str) -> None:
    document = saved_state_data()
    document["state_binding"]["state_hash"][field] = value
    assert failures(document)


def test_direct_model_validation_rejects_source_cycles_before_serialization() -> None:
    document = saved_state_data()
    document["state"] = document
    with pytest.raises(ValidationError):
        SavedIncidentState.model_validate(document)


def test_saved_state_hash_reports_when_writing_json_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    saved_state = parse_saved_state(saved_state_data())
    original = rfc8785.dumps

    def reject_saved_state(value: Any) -> bytes:
        if isinstance(value, dict) and value.get("schema_id") == "saved_incident_state":
            raise rfc8785.CanonicalizationError("synthetic serializer failure")
        return original(value)

    monkeypatch.setattr(rfc8785, "dumps", reject_saved_state)
    with pytest.raises(SavedStateValidationError) as rejected:
        saved_state_hash_bytes(saved_state)
    assert rejected.value.violations[0].code == JSON_ENCODING_FAILED
