"""DATA-01A v1 compatibility acceptance; v2 provenance tests live separately."""

import copy
import json
import pickle
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from incident_platform.contracts.envelope import EnvelopeError, EnvelopeErrorCode
from incident_platform.contracts.errors import ArtifactRejectedError
from incident_platform.contracts.fields import Modality, StableId
from incident_platform.contracts.strict_json import MAX_JSON_DEPTH, InvalidJsonError
from incident_platform.evidence.loader import (
    EvidenceValidationError,
    dump_evidence,
    load_evidence_json,
    parse_evidence,
)
from incident_platform.evidence.model import EvidenceRecord
from incident_platform.evidence.payload import (
    EVIDENCE_OBJECT_DOCUMENT_DEPTH,
    FrozenJsonObject,
)
from incident_platform.scenario import model as scenario_model
from incident_platform.scenario.run import load_scenario_run
from incident_platform.scenario.scheduler import ReplayConfig, build_submissions

# Any: negative tests deliberately construct malformed, heterogeneous JSON trees.
Doc = dict[str, Any]


def valid_doc() -> Doc:
    return {
        "schema_id": "evidence_record",
        "schema_version": "1.0.0",
        "evidence_id": "ev-smoke-01",
        "source_id": "sensor-01",
        "modality": "sensor",
        "payload": {"reading": 0.8, "unit": "ratio"},
        "entity_refs": ["room-201", "sensor-01"],
        "observed_at": "2026-10-18T03:00:00.000000Z",
        "received_at": "2026-10-18T03:00:01.000000Z",
    }


def rejection(doc: object) -> list[tuple[str, tuple[str | int, ...]]]:
    with pytest.raises(EvidenceValidationError) as caught:
        parse_evidence(doc)
    return [(v.code, v.loc) for v in caught.value.violations]


def test_core_round_trip_and_key_order() -> None:
    doc = valid_doc()
    record = load_evidence_json(json.dumps(doc).encode("utf-8"))
    assert dump_evidence(record) == doc
    assert parse_evidence(dict(reversed(list(doc.items())))) == record
    assert load_evidence_json(record.model_dump_json()) == record
    assert EvidenceRecord.model_validate(record) == record


@pytest.mark.parametrize("modality", ["sensor", "image", "field_report"])
def test_all_s0_modalities_share_the_same_core(modality: str) -> None:
    doc = valid_doc()
    doc["modality"] = modality
    assert parse_evidence(doc).modality == modality


@pytest.mark.parametrize("field", list(valid_doc()))
def test_every_core_field_is_required(field: str) -> None:
    doc = valid_doc()
    del doc[field]
    if field in {"schema_id", "schema_version"}:
        with pytest.raises(EnvelopeError):
            parse_evidence(doc)
    else:
        assert ("missing", (field,)) in rejection(doc)


@pytest.mark.parametrize(
    ("field", "value", "code"),
    [
        ("schema_id", None, EnvelopeErrorCode.UNKNOWN_SCHEMA_ID),
        ("schema_id", "scenario_definition", EnvelopeErrorCode.UNKNOWN_SCHEMA_ID),
        ("schema_id", "EvidenceRecord", EnvelopeErrorCode.UNKNOWN_SCHEMA_ID),
        ("schema_version", None, EnvelopeErrorCode.INVALID_SCHEMA_VERSION),
        ("schema_version", 1, EnvelopeErrorCode.INVALID_SCHEMA_VERSION),
        ("schema_version", "01.0.0", EnvelopeErrorCode.INVALID_SCHEMA_VERSION),
        ("schema_version", "1.0.0+dev", EnvelopeErrorCode.INVALID_SCHEMA_VERSION),
        ("schema_version", "1.0.1", EnvelopeErrorCode.UNSUPPORTED_SCHEMA_VERSION),
        ("schema_version", "1.1.0", EnvelopeErrorCode.UNSUPPORTED_SCHEMA_VERSION),
        ("schema_version", "2.0.1", EnvelopeErrorCode.UNSUPPORTED_SCHEMA_VERSION),
    ],
)
def test_exact_version_gate_precedes_domain_validation(
    field: str, value: object, code: EnvelopeErrorCode
) -> None:
    doc = {field: value, **{k: v for k, v in valid_doc().items() if k != field}}
    doc["payload"] = None
    with pytest.raises(EnvelopeError) as caught:
        parse_evidence(doc)
    assert caught.value.code == code
    if code is EnvelopeErrorCode.UNSUPPORTED_SCHEMA_VERSION:
        assert caught.value.to_dict() == {
            "code": code.value,
            "schema_id": "evidence_record",
            "received_schema_version": value,
            "supported_schema_versions": ["1.0.0", "2.0.0"],
        }


@pytest.mark.parametrize("value", [None, [], "record", 1, True])
def test_top_level_requires_an_object(value: object) -> None:
    assert rejection(value) == [("NOT_AN_OBJECT", ())]


@pytest.mark.parametrize("field", ["evidence_id", "source_id"])
@pytest.mark.parametrize("value", [None, 1, "", " a", "a ", "a\n", "é", "a" * 129])
def test_invalid_identifiers_are_not_coerced(field: str, value: object) -> None:
    doc = valid_doc()
    doc[field] = value
    assert rejection(doc)[0][1] == (field,)


def test_identifiers_and_set_order_are_preserved() -> None:
    doc = valid_doc()
    doc["evidence_id"] = "A._:-Z"
    doc["source_id"] = "s" * 128
    assert dump_evidence(parse_evidence(doc)) == doc
    assert scenario_model.StableId is StableId
    assert scenario_model.Modality is Modality


@pytest.mark.parametrize(
    ("field", "value", "code"),
    [
        ("modality", "Sensor", "literal_error"),
        ("modality", "audio", "literal_error"),
        ("modality", None, "literal_error"),
        ("payload", None, "dict_type"),
        ("payload", [], "dict_type"),
        ("entity_refs", ["room-201", "room-201"], "DUPLICATE_SET_ELEMENT"),
        ("entity_refs", None, "tuple_type"),
        ("entity_refs", ["not an id"], "string_pattern_mismatch"),
        ("event_id", "evt-1", "extra_forbidden"),
        ("run_id", "run-1", "extra_forbidden"),
        ("incident_id", "inc-1", "extra_forbidden"),
        ("quality", {}, "extra_forbidden"),
        ("evidence_variant", "clean", "extra_forbidden"),
        ("expected_actions", [], "extra_forbidden"),
    ],
)
def test_shape_and_core_scope(field: str, value: object, code: str) -> None:
    doc = valid_doc()
    doc[field] = value
    assert rejection(doc)[0][0] == code


@pytest.mark.parametrize("field", ["observed_at", "received_at"])
@pytest.mark.parametrize(
    "value",
    [
        None, 0, True, datetime(2026, 10, 18, tzinfo=UTC),
        "2026-10-18", "2026-10-18T03:00:00", "2026-10-18 03:00:00Z",
        "2026-10-18T03:00:00.1234567Z", "2026-10-18T03:00:00.0000000Z",
        "2026-02-30T03:00:00Z", "2026-10-18T24:00:00Z", "2026-10-18T03:00:60Z",
        "2026-10-18T03:00:00+24:00", "2026-10-18T03:00:00+07:60",
        "2026-10-18T03:00:00-00:00",
        "2026-10-18T03:00:00Z\n", "0001-01-01T00:00:00+01:00",
        "9999-12-31T23:59:59-01:00",
    ],
)
def test_invalid_times_are_structured(field: str, value: object) -> None:
    doc = valid_doc()
    doc[field] = value
    assert rejection(doc) == [("INVALID_TIMESTAMP", (field,))]


@pytest.mark.parametrize(
    ("value", "normalized"),
    [
        ("2026-10-18T10:00:00+07:00", "2026-10-18T03:00:00.000000Z"),
        ("2026-10-17T23:00:00-04:00", "2026-10-18T03:00:00.000000Z"),
        ("2026-10-18t03:00:00.1z", "2026-10-18T03:00:00.100000Z"),
        ("2026-10-18T03:00:00.123456Z", "2026-10-18T03:00:00.123456Z"),
        ("0001-01-01T00:00:00Z", "0001-01-01T00:00:00.000000Z"),
    ],
)
def test_normalizes_only_declared_timestamp_fields(value: str, normalized: str) -> None:
    doc = valid_doc()
    doc["observed_at"] = value
    doc["payload"] = {"timestamp_like_text": value}
    record = parse_evidence(doc)
    assert record.observed_at == normalized
    assert record.received_at == doc["received_at"]
    assert record.payload["timestamp_like_text"] == value


def test_equal_instants_are_allowed_but_both_fields_remain_required() -> None:
    doc = valid_doc()
    doc["observed_at"] = "2026-10-18T10:00:01+07:00"
    dumped = dump_evidence(parse_evidence(doc))
    assert dumped["observed_at"] == dumped["received_at"]
    assert {"observed_at", "received_at"} <= dumped.keys()


def test_chronology_uses_utc_and_rejection_is_repeatable() -> None:
    doc = valid_doc()
    doc["observed_at"] = "2026-10-17T23:00:02-04:00"
    expected = {
        "schema_id": "evidence_record",
        "violations": [{
            "code": "OBSERVED_AFTER_RECEIVED", "loc": ["received_at"],
            "message": "evidence cannot be received before it is observed",
        }],
    }
    for _ in range(2):
        with pytest.raises(EvidenceValidationError) as caught:
            parse_evidence(copy.deepcopy(doc))
        assert caught.value.to_dict() == expected


@pytest.mark.parametrize(
    "payload",
    [
        {"x": float("nan")}, {"x": float("inf")}, {"x": 2**53},
        {"x": -(2**53)}, {"x": 10**5000}, {"x": "\ud800"}, {"\ud800": 1},
        {b"key": 1}, {"x": (1, 2)}, {"x": object()},
    ],
    ids=["nan", "inf", "unsafe-positive", "unsafe-negative", "huge-int", "surrogate-value",
         "surrogate-key", "bytes-key", "tuple", "object"],
)
def test_payload_rejects_non_json_before_coercion(payload: object) -> None:
    doc = valid_doc()
    doc["payload"] = payload
    assert rejection(doc) == [("INVALID_JSON_VALUE", ("payload",))]


def test_payload_preserves_json_types_unicode_null_unknown_and_array_order() -> None:
    doc = valid_doc()
    doc["entity_refs"] = []
    doc["payload"] = {
        "values": [True, False, None, "unknown", 1, 1.0, -0.0, 2**53 - 1, -(2**53 - 1)],
        "unicode": ["é", "e\u0301", "🔥"], "empty": {},
    }
    record = parse_evidence(doc)
    dumped = dump_evidence(record)
    assert dumped == doc
    assert [type(v) for v in dumped["payload"]["values"][:6]] == [
        bool, bool, type(None), str, int, float,
    ]
    assert "absent" not in dumped["payload"]
    assert load_evidence_json(json.dumps(dumped, ensure_ascii=False)) == record


def test_payload_is_detached_and_deeply_read_only() -> None:
    doc = valid_doc()
    doc["payload"] = {"nested": [{"value": 1}]}
    original = copy.deepcopy(doc)
    record = parse_evidence(doc)
    doc["payload"]["nested"][0]["value"] = 99
    dumped: Doc = dump_evidence(record)
    dumped["payload"]["nested"][0]["value"] = 100
    assert dump_evidence(record) == original
    with pytest.raises(ValidationError):
        record.source_id = "changed"
    with pytest.raises(TypeError):
        record.payload["new"] = 1
    with pytest.raises(TypeError):
        record.payload["nested"][0]["value"] = 2
    with pytest.raises(AttributeError):
        record.payload["nested"].append(3)
    assert isinstance(record.payload["nested"][0], FrozenJsonObject)


def test_record_with_nested_payload_is_copyable_and_picklable() -> None:
    doc = valid_doc()
    doc["payload"] = {"nested": [{"value": 1}]}
    record = parse_evidence(doc)
    assert copy.deepcopy(record) == record
    assert record.model_copy(deep=True) == record
    assert pickle.loads(pickle.dumps(record)) == record
    assert scenario_model.FrozenJsonObject is FrozenJsonObject


def test_payload_private_backing_store_cannot_mutate_a_validated_record() -> None:
    record = parse_evidence(valid_doc())

    with pytest.raises(TypeError):
        record.payload._items["injected"] = 1

    assert dump_evidence(record) == valid_doc()


def _nested_arrays(levels: int) -> object:
    value: object = "leaf"
    for _ in range(levels):
        value = [value]
    return value


def test_payload_depth_is_valid_for_the_submission_envelope() -> None:
    doc = valid_doc()
    allowed_arrays = MAX_JSON_DEPTH - EVIDENCE_OBJECT_DOCUMENT_DEPTH
    doc["payload"] = {"nested": _nested_arrays(allowed_arrays)}
    record = parse_evidence(doc)
    assert parse_evidence(dump_evidence(record)) == record

    doc["payload"] = {"nested": _nested_arrays(allowed_arrays + 1)}
    assert rejection(doc) == [("INVALID_JSON_VALUE", ("payload",))]


def test_dump_revalidates_unsafe_model_copy() -> None:
    record = parse_evidence(valid_doc())
    invalid = record.model_copy(update={"received_at": "not a timestamp"})
    with pytest.raises(EvidenceValidationError) as caught:
        dump_evidence(invalid)
    assert caught.value.violations[0].code == "INVALID_TIMESTAMP"


@pytest.mark.parametrize(
    ("raw", "code"),
    [
        ('{"payload":{},"payload":{}}', "DUPLICATE_JSON_KEY"),
        ('{"payload":{"x":1,"x":2}}', "DUPLICATE_JSON_KEY"),
        ('{"payload":{"x":NaN}}', "NON_FINITE_NUMBER"),
        ('{"payload":{"x":1e400}}', "NON_FINITE_NUMBER"),
        ('{"payload":{"x":9007199254740992}}', "UNSAFE_INTEGER"),
        ('{"payload":{"x":' + "9" * 5000 + '}}', "UNSAFE_INTEGER"),
        ('{"payload":{"x":"\\ud800"}}', "INVALID_UNICODE"),
        ('{"payload":', "INVALID_JSON"),
        (b'{"payload":"\xff"}', "INVALID_JSON"),
    ],
    ids=["duplicate-top", "duplicate-nested", "nan", "overflow", "unsafe-int", "huge-int",
         "unicode", "syntax", "encoding"],
)
def test_untrusted_json_uses_shared_structured_errors(raw: str | bytes, code: str) -> None:
    with pytest.raises(ArtifactRejectedError) as caught:
        load_evidence_json(raw)
    assert isinstance(caught.value, InvalidJsonError)
    assert caught.value.to_dict()["code"] == code


def test_model_json_schema_describes_the_wire_object() -> None:
    schema = EvidenceRecord.model_json_schema()
    assert set(schema["required"]) == set(valid_doc())
    assert schema["additionalProperties"] is False
    assert schema["properties"]["payload"]["type"] == "object"


@pytest.mark.parametrize("scenario_id", ["fire-smoke-room-01", "equipment-ahu-fan-fault-01"])
@pytest.mark.parametrize("condition", ["clean", "delayed"])
def test_core_accepts_existing_scenario_submissions(scenario_id: str, condition: str) -> None:
    root = Path(__file__).resolve().parents[3] / "scenarios"
    loaded = load_scenario_run(root, scenario_id, "r1", condition)
    config = ReplayConfig(datetime(2026, 10, 18, tzinfo=UTC), "unpaced")
    submissions = build_submissions(loaded, config, "run-evidence-core")
    for submission in submissions:
        evidence = submission.evidence_input
        # Test-only core projection, NOT a lossy production ingestion adapter.
        core = parse_evidence({
            "schema_id": "evidence_record", "schema_version": "1.0.0",
            "evidence_id": evidence.evidence_id, "source_id": evidence.source_id,
            "modality": evidence.modality, "entity_refs": evidence.entity_refs,
            "payload": evidence.payload,
            "observed_at": submission.observed_at, "received_at": submission.received_at,
        })
        assert core.evidence_id == evidence.evidence_id
        assert core.observed_at == submission.observed_at
        assert core.received_at == submission.received_at
        assert core.payload.to_dict() == evidence.payload
        assert core.entity_refs == evidence.entity_refs
        assert parse_evidence(dump_evidence(core)) == core
    assert any(s.observed_at != s.received_at for s in submissions)
