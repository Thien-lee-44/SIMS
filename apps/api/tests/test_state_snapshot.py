"""Pure snapshot integrity, deliberately separate from recovery provenance."""

import copy
import json
from dataclasses import asdict
from hashlib import sha256
from typing import Any  # Malformed and heterogeneous JSON fixtures exercise public boundaries.

import pytest
import rfc8785
from pydantic import ValidationError
from state_fixtures import delta, fire_history, initial_state

from incident_platform.contracts.envelope import EnvelopeError
from incident_platform.contracts.strict_json import InvalidJsonError
from incident_platform.state import (
    StateSnapshot,
    StateSnapshotValidationError,
    apply_state_delta,
    canonical_incident_state_bytes,
    canonical_state_snapshot_bytes,
    dump_state_snapshot,
    hash_incident_state,
    hash_state_snapshot,
    load_state_snapshot_json,
    parse_state_snapshot,
    replay_state_deltas,
)
from incident_platform.state.binding import StateBinding, bind_incident_state, dump_state_binding

Doc = dict[str, Any]


def snapshot_doc(version: int = 3) -> Doc:
    state = replay_state_deltas(initial_state(), fire_history()[:version]).state
    return {
        "schema_id": "state_snapshot",
        "schema_version": "1.0.0",
        "snapshot_id": "snapshot-synthetic-1",
        "captured_at": "2026-10-24T10:00:00.000000Z",
        "state_binding": dump_state_binding(bind_incident_state(state)),
        "delta_contract": {
            "schema_id": "state_delta",
            "schema_version": "1.0.0",
            "transition_rules_version": "state-transition-r1",
        },
        "checkpoint": {"kind": "delta", "delta_id": fire_history()[version - 1].delta_id}
        if version
        else {"kind": "initial"},
        "state": state.model_dump(mode="json"),
    }


def failures(document: object) -> list[tuple[str, tuple[str | int, ...]]]:
    with pytest.raises(StateSnapshotValidationError) as rejected:
        parse_state_snapshot(document)
    assert rejected.value.to_dict()["schema_id"] == "state_snapshot"
    return [(v.code, v.loc) for v in rejected.value.violations]


@pytest.mark.parametrize("version", [0, 3, 6])
def test_snapshot_round_trip_is_frozen_and_uses_the_shared_binding(version: int) -> None:
    document = snapshot_doc(version)
    parsed = load_state_snapshot_json(json.dumps(document).encode())
    assert dump_state_snapshot(parsed) == document
    assert type(parsed.state_binding) is StateBinding
    assert parsed.state_binding.state_hash.value == hash_incident_state(parsed.state).value
    assert (
        parsed.delta_contract.transition_rules_version
        != parsed.state.routing_metadata.rules_version
    )
    with pytest.raises(ValidationError):
        parsed.snapshot_id = "changed"
    exported = dump_state_snapshot(parsed)
    exported["state"]["hypotheses"][0]["statement"] = "Changed detached copy."
    assert dump_state_snapshot(parsed) == document


@pytest.mark.parametrize("field", list(snapshot_doc()))
def test_every_snapshot_field_is_required(field: str) -> None:
    document = snapshot_doc()
    del document[field]
    if field in ("schema_id", "schema_version"):
        with pytest.raises(EnvelopeError):
            parse_state_snapshot(document)
    else:
        assert ("missing", (field,)) in failures(document)


@pytest.mark.parametrize("value", ["1.1.0", "2.0.0", 1, None])
def test_snapshot_requires_an_exact_envelope_version(value: object) -> None:
    document = snapshot_doc()
    document["schema_version"] = value
    with pytest.raises(EnvelopeError):
        parse_state_snapshot(document)


@pytest.mark.parametrize("value", [None, [], False])
def test_non_objects_are_structured_rejections(value: object) -> None:
    assert failures(value) == [("NOT_AN_OBJECT", ())]


@pytest.mark.parametrize(
    "field,value",
    [("run_id", "another-run"), ("incident_id", "another-incident"), ("state_version", 4)],
)
def test_binding_identity_is_not_silently_repaired(field: str, value: object) -> None:
    document = snapshot_doc()
    document["state_binding"][field] = value
    assert ("SNAPSHOT_STATE_BINDING_MISMATCH", ("state_binding", field)) in failures(document)


def test_hash_and_checkpoint_errors_are_reported_independently() -> None:
    document = snapshot_doc()
    document["state_binding"]["state_hash"]["value"] = "0" * 64
    document["checkpoint"] = {"kind": "initial"}
    assert failures(document) == [
        ("SNAPSHOT_STATE_HASH_MISMATCH", ("state_binding", "state_hash")),
        ("SNAPSHOT_CHECKPOINT_MISMATCH", ("checkpoint",)),
    ]


@pytest.mark.parametrize(
    "version,checkpoint", [(0, {"kind": "delta", "delta_id": "d-1"}), (3, {"kind": "initial"})]
)
def test_initial_and_positive_checkpoint_tags_are_distinct(version: int, checkpoint: Doc) -> None:
    document = snapshot_doc(version)
    document["checkpoint"] = checkpoint
    assert ("SNAPSHOT_CHECKPOINT_MISMATCH", ("checkpoint",)) in failures(document)


@pytest.mark.parametrize("field", ["state", "state_binding", "delta_contract"])
@pytest.mark.parametrize(
    "key,value,code",
    [
        ("schema_id", "unknown", "UNKNOWN_SCHEMA_ID"),
        ("schema_version", "2.0.0", "UNSUPPORTED_SCHEMA_VERSION"),
    ],
)
def test_embedded_artifact_contracts_are_exact(field: str, key: str, value: str, code: str) -> None:
    document = snapshot_doc()
    document[field][key] = value
    assert (code, (field,)) in failures(document)


def test_transition_rules_are_checked_without_using_routing_metadata() -> None:
    document = snapshot_doc()
    document["delta_contract"]["transition_rules_version"] = document["state"]["routing_metadata"][
        "rules_version"
    ]
    assert (
        "UNSUPPORTED_TRANSITION_RULES",
        ("delta_contract", "transition_rules_version"),
    ) in failures(document)


def test_version_zero_state_is_independently_revalidated_before_hashing() -> None:
    document = snapshot_doc(0)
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
        parse_state_snapshot,
        dump_state_snapshot,
        canonical_state_snapshot_bytes,
        hash_state_snapshot,
    ],
)
def test_nested_unchecked_extras_cannot_be_laundered(
    path: tuple[str | int, ...], operation: Any
) -> None:
    parsed = parse_state_snapshot(snapshot_doc())
    target: Any = parsed
    for part in path:
        target = target[part] if isinstance(part, int) else getattr(target, part)
    target.__dict__["unregistered"] = "untrusted"
    with pytest.raises(StateSnapshotValidationError) as rejected:
        operation(parsed)
    assert ("extra_forbidden", (*path, "unregistered")) in [
        (v.code, v.loc) for v in rejected.value.violations
    ]


def test_nested_declared_subclass_fields_are_not_silently_dropped() -> None:
    class ExtendedStateBinding(StateBinding):
        audit_note: str

    parsed = parse_state_snapshot(snapshot_doc())
    nested = ExtendedStateBinding(
        **dump_state_binding(parsed.state_binding), audit_note="unregistered"
    )
    bypass = parsed.model_copy(update={"state_binding": nested})
    assert ("extra_forbidden", ("state_binding", "audit_note")) in failures(bypass)


def test_unsafe_copy_invalid_values_reject_at_parse_export_and_hash() -> None:
    parsed = parse_state_snapshot(snapshot_doc())
    bypass = parsed.model_copy(update={"captured_at": "no-time"})
    for operation in (
        parse_state_snapshot,
        dump_state_snapshot,
        canonical_state_snapshot_bytes,
        hash_state_snapshot,
    ):
        with pytest.raises(StateSnapshotValidationError):
            operation(bypass)
    with pytest.raises(TypeError):
        dump_state_snapshot({})


def test_json_duplicate_keys_and_source_cycles_are_rejected() -> None:
    with pytest.raises(InvalidJsonError):
        load_state_snapshot_json('{"schema_id":"state_snapshot","schema_id":"state_snapshot"}')
    document = snapshot_doc()
    document["state"] = document
    assert ("INVALID_JSON_VALUE", ("state",)) in failures(document)


@pytest.mark.parametrize(
    "value", ["2026-10-24T10:00:00", "2026-10-24T10:00:00.1234567Z", None, False]
)
def test_capture_time_is_required_exact_precision_and_timezone(value: object) -> None:
    document = snapshot_doc()
    document["captured_at"] = value
    assert failures(document)


def test_capture_time_timezone_equivalence_and_no_proposer_clock_order() -> None:
    document = snapshot_doc()
    first = parse_state_snapshot(document)
    document["captured_at"] = "2026-10-24T17:00:00+07:00"
    assert hash_state_snapshot(parse_state_snapshot(document)) == hash_state_snapshot(first)
    document["captured_at"] = "2020-01-01T00:00:00Z"
    assert parse_state_snapshot(document).captured_at == "2020-01-01T00:00:00.000000Z"


@pytest.mark.parametrize(
    "field,value",
    [
        ("snapshot_id", "another-capture"),
        ("captured_at", "2026-10-25T10:00:00Z"),
        ("checkpoint", {"kind": "delta", "delta_id": "claimed-not-resolved-here"}),
    ],
)
def test_capture_and_checkpoint_metadata_changes_snapshot_not_state_hash(
    field: str, value: object
) -> None:
    document = snapshot_doc()
    original = parse_state_snapshot(document)
    document[field] = value
    changed = parse_state_snapshot(document)
    assert original.state_binding.state_hash == changed.state_binding.state_hash
    assert hash_state_snapshot(original) != hash_state_snapshot(changed)


def test_complete_snapshot_canonical_identity_reuses_state_sets_and_preserves_plan_order() -> None:
    document = snapshot_doc(6)
    second_step = copy.deepcopy(document["state"]["current_plan"][0])
    second_step["plan_step_id"] = "other-step"
    document["state"]["current_plan"].append(second_step)
    document["state_binding"] = dump_state_binding(bind_incident_state(document["state"]))
    original = parse_state_snapshot(document)
    state_before = canonical_incident_state_bytes(original.state)
    document["state"]["evidence_refs"].reverse()
    document["state"]["conflicts"][0]["propositions"].reverse()
    reordered = parse_state_snapshot(document)
    assert canonical_state_snapshot_bytes(original) == canonical_state_snapshot_bytes(reordered)
    assert canonical_incident_state_bytes(original.state) == state_before
    document["state"]["current_plan"].reverse()
    document["state_binding"] = dump_state_binding(bind_incident_state(document["state"]))
    changed = parse_state_snapshot(document)
    assert changed.state_binding.state_hash != original.state_binding.state_hash
    assert hash_state_snapshot(changed) != hash_state_snapshot(original)
    canonical = canonical_state_snapshot_bytes(original)
    assert canonical == canonical_state_snapshot_bytes(load_state_snapshot_json(canonical))
    identity = hash_state_snapshot(original)
    assert asdict(identity) == {
        "value": sha256(canonical).hexdigest(),
        "hash_algorithm": "sha-256",
        "canonicalization_id": "plan04-jcs-rfc8785-v1",
        "projection_id": "state-snapshot-document-r1",
    }
    assert set(json.loads(canonical)) == set(snapshot_doc())


@pytest.mark.parametrize("version", [0, 3])
def test_integrity_valid_forged_capture_is_not_a_trusted_root(version: int) -> None:
    document = snapshot_doc(version)
    document["state"]["hypotheses"][0]["statement"] = "A caller-authored alternative state."
    document["state_binding"] = dump_state_binding(bind_incident_state(document["state"]))
    parsed = parse_state_snapshot(document)
    assert not hasattr(parsed, "trusted")
    assert hash_state_snapshot(parsed).value
    document["trusted"] = True
    assert ("extra_forbidden", ("trusted",)) in failures(document)


def test_positive_snapshot_does_not_rejudge_historical_resolution_applicability() -> None:
    state = replay_state_deltas(initial_state(), fire_history()[:3]).state
    sop = {"sop_id": "example-sop", "sop_data_version": "r1", "step_id": "example-step"}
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
    document = snapshot_doc()
    document.update(
        state=state.model_dump(mode="json"),
        state_binding=dump_state_binding(bind_incident_state(state)),
        checkpoint={"kind": "delta", "delta_id": "delta-0005"},
    )
    assert parse_state_snapshot(document).state.conflicts[0].status == "resolved"


@pytest.mark.parametrize("field", ["state_binding", "delta_contract", "checkpoint", "state"])
def test_nested_null_objects_are_rejected(field: str) -> None:
    document = snapshot_doc()
    document[field] = None
    assert failures(document)


@pytest.mark.parametrize(
    "field,value",
    [("value", "not-a-digest"), ("hash_algorithm", "other"), ("canonicalization_id", "other")],
)
def test_binding_hash_shape_is_revalidated(field: str, value: str) -> None:
    document = snapshot_doc()
    document["state_binding"]["state_hash"][field] = value
    assert failures(document)


def test_direct_model_validation_rejects_source_cycles_before_serialization() -> None:
    document = snapshot_doc()
    document["state"] = document
    with pytest.raises(ValidationError):
        StateSnapshot.model_validate(document)


def test_snapshot_canonicalizer_reports_serializer_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    snapshot = parse_state_snapshot(snapshot_doc())
    original = rfc8785.dumps

    def reject_snapshot(value: Any) -> bytes:
        if isinstance(value, dict) and value.get("schema_id") == "state_snapshot":
            raise rfc8785.CanonicalizationError("synthetic serializer failure")
        return original(value)

    monkeypatch.setattr(rfc8785, "dumps", reject_snapshot)
    with pytest.raises(StateSnapshotValidationError) as rejected:
        canonical_state_snapshot_bytes(snapshot)
    assert rejected.value.violations[0].code == "CANONICALIZATION_FAILED"
