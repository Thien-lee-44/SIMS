"""REPRO-01 pure identity/v2 contract tests: no inference, clock or network."""

import copy
import json
from collections.abc import Callable
from datetime import datetime, timedelta, timezone, tzinfo
from functools import partial
from hashlib import sha256
from pathlib import Path
from typing import Any, cast

import pytest
from pydantic import ConfigDict, Field
from test_b1_pilot_runner import CATALOG, ORIGIN, make_plan, run_record_document

from incident_platform.contracts.envelope import EnvelopeError
from incident_platform.contracts.errors import ArtifactRejectedError
from incident_platform.contracts.strict_json import MAX_SAFE_INTEGER, InvalidJsonError
from incident_platform.experiments.batch import plan_configs
from incident_platform.experiments.identities import (
    ExperimentIdentityError,
    canonical_event_sequence_bytes,
    canonical_experiment_config_bytes,
    canonical_shared_factors_bytes,
    hash_event_sequence,
    hash_experiment_config,
    hash_shared_factors,
    verify_experiment_identities,
    verify_replay_origin,
)
from incident_platform.experiments.pilot_records import (
    ComputedIdentity,
    ExperimentConfigV2,
    InferenceFactorV2,
    ReplayFactor,
    dump_experiment_config_v2,
    dump_run_record_v2,
    load_experiment_config_v2_json,
    load_run_record_v2_json,
    parse_experiment_config_v2,
    parse_run_record_v2,
)
from incident_platform.experiments.records import (
    DerivedIdentity,
    ExperimentRecordError,
    load_experiment_config_json,
    load_run_record_json,
    parse_experiment_config,
    parse_run_record,
)
from incident_platform.scenario.loader import ScenarioValidationError, parse_scenario
from incident_platform.scenario.model import ScenarioDefinition

# Any: helpers intentionally mutate arbitrary nested JSON to probe rejection boundaries.
Doc = dict[str, Any]
FIXTURE = Path(__file__).parent / "fixtures" / "scenario" / "valid_minimal.json"


def source_doc(*, single: bool = False) -> Doc:
    doc: Doc = json.loads(FIXTURE.read_text(encoding="utf-8"))
    if single:
        doc["events"] = doc["events"][:1]
    return doc


def config_doc(source: ScenarioDefinition) -> Doc:
    doc = plan_configs(make_plan(), CATALOG)[0].model_dump(mode="json")
    doc["schema_version"] = "2.0.0"
    doc["common_factors"]["replay"] = {
        "origin_policy": "fixed-utc-r1",
        "replay_origin": ORIGIN.isoformat(),
    }
    doc["scenario"] = {
        field: getattr(source, field)
        for field in ("scenario_id", "scenario_version", "scenario_instance_id", "evidence_variant")
    } | {"event_sequence_identity": hash_event_sequence(source).model_dump()}
    return doc


def finalized_config(source: ScenarioDefinition) -> ExperimentConfigV2:
    doc = config_doc(source)
    initial = parse_experiment_config_v2(doc)
    doc["config_hash"] = hash_experiment_config(initial, source).model_dump()
    doc["shared_factors_fingerprint"] = hash_shared_factors(initial, source).model_dump()
    return parse_experiment_config_v2(doc)


def rejection_codes(action: Callable[[], object]) -> set[str]:
    with pytest.raises(ArtifactRejectedError) as caught:
        action()
    error = caught.value
    if isinstance(error, (ExperimentIdentityError, ExperimentRecordError, ScenarioValidationError)):
        return {v.code for v in error.violations}
    if isinstance(error, EnvelopeError):
        return {error.code.value}
    if isinstance(error, InvalidJsonError):
        return {error.code}
    raise AssertionError(type(error).__name__)


def set_path(doc: Doc, path: tuple[str | int, ...], value: object) -> None:
    node = doc
    for field in path[:-1]:
        node = node[field]
    node[path[-1]] = value


def test_event_jcs_fixed_vector() -> None:
    doc = source_doc(single=True)
    evidence = doc["events"][0]["evidence_input"]
    evidence.pop("quality")
    evidence["entity_refs"] = ["room-b", "room-a"]
    evidence["payload"] = {
        "text": 'café\u2028"line"',
        "reading": 1.0,
        "array": [-0.0, None, "unknown"],
    }
    expected = (
        '{"events":[{"event_type":"evidence_injection","evidence_input":'
        '{"entity_refs":["room-a","room-b"],"evidence_id":"ev-smoke-01",'
        '"modality":"sensor","observed_offset_ms":0,"payload":'
        '{"array":[0,null,"unknown"],"reading":1,"text":"café\u2028\\"line\\""},'
        '"provenance":[{"operation":"recognition","producer":"test-recognizer"}],'
        '"raw_ref":"raw:sensor-smoke-a/msg-0001","source_id":"sensor-smoke-a"},'
        '"received_offset_ms":500}],"projection_id":"scenario-event-sequence-r1",'
        '"scenario_schema_id":"scenario_definition","scenario_schema_version":"1.0.0"}'
    ).encode("utf-8")
    scenario = parse_scenario(doc)
    assert canonical_event_sequence_bytes(scenario) == expected
    assert hash_event_sequence(scenario).value == sha256(expected).hexdigest()
    # A pinned digest makes byte/normalization drift visible independently of the hasher.
    assert (
        hash_event_sequence(scenario).value
        == "9a159d874d404ccd0750012975bb9d1c7f8b7a81357aa1b4ab92ba26d3bf494a"
    )


def test_projection_preserves_full_delivery_stream_and_optional_presence() -> None:
    scenario = parse_scenario(source_doc())
    projected = json.loads(canonical_event_sequence_bytes(scenario))
    assert set(projected) == {
        "projection_id",
        "scenario_schema_id",
        "scenario_schema_version",
        "events",
    }
    assert len(projected["events"]) == 3
    assert [event["evidence_input"]["evidence_id"] for event in projected["events"]] == [
        "ev-smoke-01",
        "ev-report-01",
        "ev-smoke-01",
    ]
    assert "quality" not in projected["events"][1]["evidence_input"]
    assert "quality" in projected["events"][0]["evidence_input"]
    assert all(
        set(event) == {"event_type", "received_offset_ms", "evidence_input"}
        for event in projected["events"]
    )


def test_only_declared_set_and_object_key_order_are_normalized() -> None:
    doc = source_doc(single=True)
    evidence = doc["events"][0]["evidence_input"]
    evidence["entity_refs"] = ["room-b", "room-a"]
    evidence["payload"] = {"z": 1.0, "a": [2, 1], "entity_refs": ["x", "y"]}
    reordered = copy.deepcopy(doc)
    reordered["events"][0]["evidence_input"]["entity_refs"].reverse()
    reordered["events"][0]["evidence_input"]["payload"] = {
        "entity_refs": ["x", "y"],
        "a": [2, 1],
        "z": 1,
    }
    assert hash_event_sequence(parse_scenario(doc)) == hash_event_sequence(
        parse_scenario(reordered)
    )
    reordered["events"][0]["evidence_input"]["payload"]["entity_refs"].reverse()
    assert hash_event_sequence(parse_scenario(doc)) != hash_event_sequence(
        parse_scenario(reordered)
    )


def test_audit_and_experiment_labels_do_not_define_semantic_event_identity() -> None:
    doc = source_doc()
    changed = copy.deepcopy(doc)
    changed.update(
        scenario_id="another",
        scenario_version="r99",
        scenario_instance_id="another.clean",
        evidence_variant="clean",
        difficulty="complex",
        split="evaluation",
        incident_families=["equipment_utility"],
    )
    for index, event in enumerate(changed["events"]):
        event["event_id"] = f"audit-{index}"
    assert hash_event_sequence(parse_scenario(doc)) == hash_event_sequence(parse_scenario(changed))


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("evidence_id",), "another-evidence"),
        (("source_id",), "another-source"),
        (("modality",), "image"),
        (("observed_offset_ms",), -1),
        (("entity_refs",), ["another-room"]),
        (("payload",), {"reading": "changed"}),
        (("raw_ref",), "https://invalid.example/never-fetched"),
        (("provenance",), [{"operation": "recognition", "producer": "another-producer"}]),
        (("quality",), {}),
    ],
)
def test_all_evidence_semantic_fields_participate(path: tuple[str, ...], value: object) -> None:
    original = source_doc(single=True)
    changed = copy.deepcopy(original)
    set_path(changed, ("events", 0, "evidence_input", *path), value)
    assert hash_event_sequence(parse_scenario(original)) != hash_event_sequence(
        parse_scenario(changed)
    )


def test_event_reception_order_count_and_provenance_sequence_participate() -> None:
    original = source_doc()
    base = hash_event_sequence(parse_scenario(original))
    delayed = copy.deepcopy(original)
    delayed["events"][2]["received_offset_ms"] += 1
    swapped = copy.deepcopy(original)
    swapped["events"][1:] = list(reversed(swapped["events"][1:]))
    for index, event in enumerate(swapped["events"], start=1):
        event["sequence"] = index
    prefix = copy.deepcopy(original)
    prefix["events"].pop()
    for changed in (delayed, swapped, prefix):
        assert hash_event_sequence(parse_scenario(changed)) != base
    chain = source_doc(single=True)
    provenance = chain["events"][0]["evidence_input"]["provenance"]
    provenance.append({"operation": "normalization", "producer": "other"})
    first = hash_event_sequence(parse_scenario(chain))
    provenance.reverse()
    assert hash_event_sequence(parse_scenario(chain)) != first


def test_unknown_null_absent_quality_and_timestamp_like_strings_remain_distinct() -> None:
    identities = []
    for payload in ({}, {"x": None}, {"x": "unknown"}, {"x": False}, {"x": 0}):
        doc = source_doc(single=True)
        doc["events"][0]["evidence_input"]["payload"] = payload
        identities.append(hash_event_sequence(parse_scenario(doc)).value)
    assert len(set(identities)) == len(identities)
    present = source_doc(single=True)
    omitted = copy.deepcopy(present)
    del omitted["events"][0]["evidence_input"]["quality"]
    assert hash_event_sequence(parse_scenario(present)) != hash_event_sequence(
        parse_scenario(omitted)
    )
    for text in ("2026-10-22T02:00:00Z", "2026-10-22T09:00:00+07:00", "é", "e\u0301"):
        doc = source_doc(single=True)
        doc["events"][0]["evidence_input"]["payload"] = {"text": text}
        identities.append(hash_event_sequence(parse_scenario(doc)).value)
    assert len(set(identities)) == len(identities)


@pytest.mark.parametrize(
    ("path", "value", "code"),
    [
        (("schema_version",), "1.0.1", "UNSUPPORTED_SCHEMA_VERSION"),
        (("events", 0, "sequence"), 2, "SEQUENCE_NOT_CONTIGUOUS"),
        (("events", 1, "event_id"), "evt-001", "DUPLICATE_EVENT_ID"),
        (("events", 0, "received_offset_ms"), 60001, "EVENTS_OUT_OF_ORDER"),
        (("events", 0, "evidence_input", "observed_offset_ms"), 501, "OBSERVED_AFTER_RECEIVED"),
        (("events", 0, "evidence_input", "quality"), None, "NULL_NOT_ALLOWED"),
        (("events", 0, "evidence_input", "entity_refs"), ["a", "a"], "DUPLICATE_SET_ELEMENT"),
        (("events", 0, "evidence_input", "payload"), {"x": float("nan")}, "INVALID_JSON_VALUE"),
    ],
)
def test_invalid_full_source_is_rejected_before_projection(
    path: tuple[str | int, ...],
    value: object,
    code: str,
) -> None:
    doc = source_doc()
    set_path(doc, path, value)
    assert code in rejection_codes(lambda: hash_event_sequence(parse_scenario(doc)))


def test_unchecked_model_copies_and_hidden_unknown_attributes_are_revalidated() -> None:
    source = parse_scenario(source_doc(single=True))
    invalid_event = source.events[0].model_copy(update={"received_offset_ms": b"500"})
    unsafe = source.model_copy(update={"events": (invalid_event,)})
    assert "int_type" in rejection_codes(partial(hash_event_sequence, unsafe))
    unknown = source.events[0].evidence_input.model_copy(update={"gold": "must-not-disappear"})
    unsafe = source.model_copy(
        update={"events": (source.events[0].model_copy(update={"evidence_input": unknown}),)}
    )
    assert "extra_forbidden" in rejection_codes(partial(hash_event_sequence, unsafe))
    assert "UNSUPPORTED_SCHEMA_VERSION" in rejection_codes(
        lambda: hash_event_sequence(source.model_copy(update={"schema_version": "9.0.0"}))
    )


def test_source_input_is_detached_and_a_changed_prefix_cannot_verify() -> None:
    doc = source_doc()
    source = parse_scenario(doc)
    config = finalized_config(source)
    before = hash_event_sequence(source)
    doc["events"][0]["evidence_input"]["payload"]["reading"] = "mutated input dict"
    assert hash_event_sequence(source) == before
    prefix = source.model_copy(update={"events": source.events[:-1]})
    assert "IDENTITY_MISMATCH" in rejection_codes(
        lambda: verify_experiment_identities(config, prefix, replay_origin=ORIGIN)
    )


def test_config_and_shared_projections_use_exact_boundaries_and_seed_mapping() -> None:
    source = parse_scenario(source_doc())
    config = finalized_config(source)
    full = json.loads(canonical_experiment_config_bytes(config, source))
    shared = json.loads(canonical_shared_factors_bytes(config, source))
    assert set(full) == {
        "common_factors",
        "scenario",
        "configuration",
        "configuration_specific",
        "randomness",
    }
    assert set(shared) == {"common_factors", "scenario"}
    assert shared["common_factors"]["inference"]["seed_policy"] == config.randomness.seed_policy
    assert "seed_policy" not in full["common_factors"]["inference"]
    assert full["common_factors"]["replay"]["replay_origin"] == "2026-10-22T02:00:00.000000Z"
    assert full["scenario"]["event_sequence_identity"] == hash_event_sequence(source).model_dump()
    verified = verify_experiment_identities(config, source, replay_origin=ORIGIN)
    assert verified.config_hash == config.config_hash
    assert verified.shared_factors_fingerprint == config.shared_factors_fingerprint
    assert verified.event_sequence_identity == config.scenario.event_sequence_identity


def test_optional_seed_policy_omission_survives_direct_and_nested_revalidation() -> None:
    source = parse_scenario(source_doc())
    config = finalized_config(source)
    factor = config.common_factors.inference
    revalidated = InferenceFactorV2.model_validate(factor)
    assert "seed_policy" not in revalidated.model_fields_set
    assert ExperimentConfigV2.model_validate(config) == config
    assert "seed_policy" not in dump_experiment_config_v2(config)["common_factors"]["inference"]
    doc = dump_experiment_config_v2(config)
    doc["common_factors"]["inference"]["seed_policy"] = config.randomness.seed_policy
    explicit = parse_experiment_config_v2(doc)
    assert hash_shared_factors(explicit, source) == hash_shared_factors(config, source)
    assert hash_experiment_config(explicit, source) != hash_experiment_config(config, source)
    doc["common_factors"]["inference"]["seed_policy"] = None
    assert "NULL_NOT_ALLOWED" in rejection_codes(lambda: parse_experiment_config_v2(doc))
    doc["common_factors"]["inference"]["seed_policy"] = "different"
    assert "SEED_POLICY_MISMATCH" in rejection_codes(lambda: parse_experiment_config_v2(doc))


@pytest.mark.parametrize(
    ("path", "value", "shared_changes"),
    [
        (("config_id",), "another-config", False),
        (("suite_id",), "another-suite", False),
        (("batch_id",), "another-batch", False),
        (("repetition_index",), 2, False),
        (("randomness", "requested_seed"), 22, False),
        (("configuration_specific", "prompt", "prompt_version"), "different-prompt", False),
        (("randomness", "seed_policy"), "another-seed-policy", True),
        (("common_factors", "inference", "timeout_ms"), 5001, True),
        (("common_factors", "replay", "replay_origin"), "2026-10-23T02:00:00Z", True),
    ],
)
def test_full_config_and_shared_factor_variations(
    path: tuple[str | int, ...],
    value: object,
    shared_changes: bool,
) -> None:
    source = parse_scenario(source_doc())
    config = finalized_config(source)
    doc = dump_experiment_config_v2(config)
    set_path(doc, path, value)
    other = parse_experiment_config_v2(doc)
    common = hash_shared_factors(config, source)
    assert (hash_shared_factors(other, source) != common) == shared_changes
    is_audit = path in (("config_id",), ("suite_id",), ("batch_id",), ("repetition_index",))
    assert (hash_experiment_config(other, source) != config.config_hash) != is_audit


@pytest.mark.parametrize("field", ["config_hash", "shared_factors_fingerprint"])
def test_parsed_forged_digest_never_becomes_verified(field: str) -> None:
    source = parse_scenario(source_doc())
    doc = dump_experiment_config_v2(finalized_config(source))
    doc[field]["value"] = "0" * 64
    parsed = parse_experiment_config_v2(doc)
    assert isinstance(getattr(parsed, field), ComputedIdentity)
    assert "IDENTITY_MISMATCH" in rejection_codes(
        lambda: verify_experiment_identities(parsed, source, replay_origin=ORIGIN)
    )


@pytest.mark.parametrize(
    "field", ["config_hash", "shared_factors_fingerprint", "event_sequence_identity"]
)
def test_unavailable_identity_never_proves_verification(field: str) -> None:
    source = parse_scenario(source_doc())
    doc = dump_experiment_config_v2(finalized_config(source))
    target = doc["scenario"] if field == "event_sequence_identity" else doc
    target[field] = DerivedIdentity.unavailable("not resolved").model_dump()
    parsed = parse_experiment_config_v2(doc)
    assert "IDENTITY_UNAVAILABLE" in rejection_codes(
        lambda: verify_experiment_identities(parsed, source, replay_origin=ORIGIN)
    )


@pytest.mark.parametrize(
    "field", ["scenario_id", "scenario_version", "scenario_instance_id", "evidence_variant"]
)
def test_source_labels_are_checked_separately_from_event_hash(field: str) -> None:
    doc = source_doc()
    source = parse_scenario(doc)
    config = finalized_config(source)
    doc[field] = "clean" if field == "evidence_variant" else "another-id"
    changed = parse_scenario(doc)
    assert hash_event_sequence(changed) == hash_event_sequence(source)
    assert "SCENARIO_FACTOR_MISMATCH" in rejection_codes(
        lambda: hash_experiment_config(config, changed)
    )


@pytest.mark.parametrize(
    "field", ["config_hash", "shared_factors_fingerprint", "event_sequence_identity"]
)
def test_wrong_registered_projection_is_rejected_at_its_field(field: str) -> None:
    source = parse_scenario(source_doc())
    doc = dump_experiment_config_v2(finalized_config(source))
    target = doc["scenario"] if field == "event_sequence_identity" else doc
    target[field]["projection_id"] = (
        "shared-factors-r2" if field != "shared_factors_fingerprint" else "experiment-config-r2"
    )
    assert "IDENTITY_PROJECTION_MISMATCH" in rejection_codes(
        lambda: parse_experiment_config_v2(doc)
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("hash_algorithm", "sha-1"),
        ("canonicalization_id", "arbitrary-json"),
        ("projection_id", "unregistered-r1"),
        ("value", "A" * 64),
        ("value", "0" * 63),
        ("reason", "computed form has no reason"),
    ],
)
def test_forged_identity_metadata_is_rejected(field: str, value: object) -> None:
    source = parse_scenario(source_doc())
    doc = dump_experiment_config_v2(finalized_config(source))
    doc["config_hash"][field] = value
    assert rejection_codes(lambda: parse_experiment_config_v2(doc))


def test_unchecked_config_nested_copies_and_non_i_json_settings_are_rejected() -> None:
    source = parse_scenario(source_doc())
    config = finalized_config(source)
    wrong_hash = config.config_hash.model_copy(update={"hash_algorithm": "sha-1"})
    unsafe = config.model_copy(update={"config_hash": wrong_hash})
    assert rejection_codes(lambda: hash_experiment_config(unsafe, source))
    bad_inference = config.common_factors.inference.model_copy(update={"secret": "never discarded"})
    unsafe = config.model_copy(
        update={
            "common_factors": config.common_factors.model_copy(update={"inference": bad_inference})
        }
    )
    assert "extra_forbidden" in rejection_codes(lambda: hash_experiment_config(unsafe, source))
    doc = dump_experiment_config_v2(config)
    doc["common_factors"]["inference"]["settings"]["temperature"] = 1e25
    assert "INVALID_JSON_VALUE" in rejection_codes(
        lambda: hash_experiment_config(parse_experiment_config_v2(doc), source)
    )


def test_origin_timezone_equivalence_normalizes_both_config_hashes() -> None:
    source = parse_scenario(source_doc())
    config = finalized_config(source)
    doc = dump_experiment_config_v2(config)
    doc["common_factors"]["replay"]["replay_origin"] = "2026-10-22T09:00:00+07:00"
    equivalent = parse_experiment_config_v2(doc)
    assert hash_experiment_config(equivalent, source) == config.config_hash
    assert hash_shared_factors(equivalent, source) == config.shared_factors_fingerprint
    actual = ORIGIN.astimezone(timezone(timedelta(hours=7)))
    assert verify_replay_origin(equivalent.common_factors.replay, source, actual).endswith(
        ".000000Z"
    )


@pytest.mark.parametrize(
    ("origin", "code"),
    [
        (None, "INVALID_REPLAY_ORIGIN"),
        ("2026-10-22T02:00:00Z", "INVALID_REPLAY_ORIGIN"),
        (ORIGIN.replace(tzinfo=None), "INVALID_REPLAY_ORIGIN"),
        (ORIGIN + timedelta(microseconds=1), "REPLAY_ORIGIN_MISMATCH"),
        (datetime.min.replace(tzinfo=timezone(timedelta(hours=7))), "TIMESTAMP_OUT_OF_RANGE"),
    ],
)
def test_environment_origin_is_explicit_and_matches_exactly(origin: object, code: str) -> None:
    source = parse_scenario(source_doc())
    config = finalized_config(source)
    assert code in rejection_codes(
        lambda: verify_experiment_identities(config, source, replay_origin=origin)
    )


@pytest.mark.parametrize(
    ("origin", "observed", "received", "allowed", "loc"),
    [
        ("0001-01-01T00:00:00Z", 0, 0, True, ()),
        (
            "0001-01-01T00:00:00Z",
            -1,
            0,
            False,
            ("events", 0, "evidence_input", "observed_offset_ms"),
        ),
        ("9999-12-31T23:59:59.999000Z", 0, 0, True, ()),
        ("9999-12-31T23:59:59.999000Z", 0, 1, False, ("events", 0, "received_offset_ms")),
        ("2026-10-22T02:00:00Z", 0, MAX_SAFE_INTEGER, False, ("events", 0, "received_offset_ms")),
    ],
)
def test_every_planned_offset_must_fit_the_frozen_origin(
    origin: str,
    observed: int,
    received: int,
    allowed: bool,
    loc: tuple[str | int, ...],
) -> None:
    doc = source_doc(single=True)
    doc["events"][0]["received_offset_ms"] = received
    doc["events"][0]["evidence_input"]["observed_offset_ms"] = observed
    source = parse_scenario(doc)
    factor = ReplayFactor(origin_policy="fixed-utc-r1", replay_origin=origin)
    actual = datetime.fromisoformat(origin)
    if allowed:
        assert verify_replay_origin(factor, source, actual) == factor.replay_origin
    else:
        with pytest.raises(ExperimentIdentityError) as caught:
            verify_replay_origin(factor, source, actual)
        assert [(v.code, v.loc) for v in caught.value.violations] == [
            ("TIMESTAMP_OUT_OF_RANGE", loc)
        ]


@pytest.mark.parametrize(
    "change",
    [
        {},
        {"replay_origin": None},
        {"replay_origin": "2026-10-22T02:00:00"},
        {"replay_origin": "2026-10-22T02:00:00.1234567Z"},
        {"replay_origin": "2026-10-22T02:00:00-00:00"},
        {"origin_policy": "use-current-clock"},
    ],
)
def test_replay_factor_requires_both_fields_and_no_clock_fallback(change: Doc) -> None:
    source = parse_scenario(source_doc())
    doc = config_doc(source)
    if change:
        doc["common_factors"]["replay"].update(change)
    else:
        del doc["common_factors"]["replay"]
    assert rejection_codes(lambda: parse_experiment_config_v2(doc))


def test_v2_roundtrip_does_not_change_legacy_readers_or_artifacts() -> None:
    legacy = plan_configs(make_plan(), CATALOG)[0]
    old_config_bytes = legacy.model_dump_json().encode()
    old_run = parse_run_record(run_record_document())
    old_run_bytes = old_run.model_dump_json().encode()
    source = parse_scenario(source_doc())
    config = finalized_config(source)
    new_bytes = json.dumps(dump_experiment_config_v2(config)).encode()
    assert load_experiment_config_v2_json(new_bytes) == config
    assert "UNSUPPORTED_SCHEMA_VERSION" in rejection_codes(
        lambda: load_experiment_config_json(new_bytes)
    )
    assert "UNSUPPORTED_SCHEMA_VERSION" in rejection_codes(
        lambda: load_experiment_config_v2_json(old_config_bytes)
    )
    new_run_doc = run_record_document(schema_version="2.0.0")
    new_run_doc["config_hash"] = config.config_hash.model_dump()
    new_run_doc["shared_factors_fingerprint"] = config.shared_factors_fingerprint.model_dump()
    record = parse_run_record_v2(new_run_doc)
    new_run_bytes = json.dumps(dump_run_record_v2(record)).encode()
    assert load_run_record_v2_json(new_run_bytes) == record
    assert "UNSUPPORTED_SCHEMA_VERSION" in rejection_codes(
        lambda: load_run_record_json(new_run_bytes)
    )
    assert "UNSUPPORTED_SCHEMA_VERSION" in rejection_codes(
        lambda: load_run_record_v2_json(old_run_bytes)
    )
    assert load_experiment_config_json(old_config_bytes) == legacy
    assert load_run_record_json(old_run_bytes) == old_run
    assert legacy.model_dump_json().encode() == old_config_bytes
    assert old_run.model_dump_json().encode() == old_run_bytes
    rewritten_v1 = json.loads(old_config_bytes)
    rewritten_v1["config_hash"] = config.config_hash.model_dump()
    assert rejection_codes(lambda: parse_experiment_config(rewritten_v1))


@pytest.mark.parametrize(
    ("changes", "code"),
    [
        ({"failure_class": "provider_error", "failure_details": {}}, "STATUS_FAILURE_MISMATCH"),
        ({"execution_status": "failed"}, "STATUS_FAILURE_MISMATCH"),
        (
            {"execution_status": "failed", "failure_class": "timeout", "failure_details": {}},
            "STATUS_FAILURE_MISMATCH",
        ),
        (
            {
                "execution_status": "failed",
                "failure_class": "provider_error",
                "failure_details": None,
            },
            "FAILURE_DETAILS_MISMATCH",
        ),
        (
            {
                "execution_status": "cancelled",
                "failure_class": "cancelled",
                "failure_details": {},
                "terminal_outcome": "handoff",
            },
            "TERMINAL_OUTCOME_MISMATCH",
        ),
        ({"terminal_outcome": None}, "TERMINAL_OUTCOME_MISMATCH"),
        ({"seed": 7, "seed_support": "unsupported"}, "UNSUPPORTED_SEED_RECORDED"),
        ({"retry_of_run_id": "run-1"}, "SELF_RETRY"),
    ],
)
def test_v2_preserves_legacy_run_invariants(changes: Doc, code: str) -> None:
    old = run_record_document(**changes)
    new = old | {"schema_version": "2.0.0"}
    assert code in rejection_codes(lambda: parse_run_record(old))
    assert code in rejection_codes(lambda: parse_run_record_v2(new))


@pytest.mark.parametrize("version", [None, 2, "02.0.0", "2.0.1", "2.1.0", "3.0.0"])
def test_exact_v2_readers_validate_envelope_before_fields(version: object) -> None:
    for reader, family in (
        (parse_experiment_config_v2, "experiment_config"),
        (parse_run_record_v2, "run_record"),
    ):
        doc = {"schema_id": family, "schema_version": version}
        assert rejection_codes(partial(reader, doc)) <= {
            "INVALID_SCHEMA_VERSION",
            "UNSUPPORTED_SCHEMA_VERSION",
        }
        assert "MISSING_SCHEMA_VERSION" in rejection_codes(partial(reader, {"schema_id": family}))
        assert "UNKNOWN_SCHEMA_ID" in rejection_codes(
            partial(reader, {"schema_id": "another_family", "schema_version": "2.0.0"})
        )
        assert "NOT_AN_OBJECT" in rejection_codes(partial(reader, []))


def test_v2_json_readers_reject_duplicate_keys_and_unavailable_metadata() -> None:
    assert "DUPLICATE_JSON_KEY" in rejection_codes(
        lambda: load_experiment_config_v2_json(
            '{"schema_version":"2.0.0","schema_version":"2.0.0"}'
        )
    )
    doc = config_doc(parse_scenario(source_doc()))
    doc["config_hash"]["projection_id"] = "experiment-config-r2"
    assert "extra_forbidden" in rejection_codes(lambda: parse_experiment_config_v2(doc))
    doc["config_hash"] = DerivedIdentity.unavailable("pending").model_dump()
    doc["config_hash"]["reason"] = "   "
    assert "BLANK_TEXT" in rejection_codes(lambda: parse_experiment_config_v2(doc))


@pytest.mark.parametrize("field", ["config_hash", "shared_factors_fingerprint"])
def test_run_v2_rejects_wrong_field_projection_and_revalidates_dump(field: str) -> None:
    source = parse_scenario(source_doc())
    config = finalized_config(source)
    doc = run_record_document(schema_version="2.0.0")
    doc[field] = hash_event_sequence(source).model_dump()
    assert "IDENTITY_PROJECTION_MISMATCH" in rejection_codes(lambda: parse_run_record_v2(doc))
    doc[field] = getattr(config, field).model_dump()
    record = parse_run_record_v2(doc)
    unsafe = record.model_copy(update={"execution_status": "invented"})
    assert "literal_error" in rejection_codes(lambda: dump_run_record_v2(unsafe))
    unsafe = record.model_copy(update={"unregistered": "must-not-vanish"})
    assert "extra_forbidden" in rejection_codes(lambda: dump_run_record_v2(unsafe))
    retry = record.model_copy(
        update={"run_id": "run-retry", "retry_of_run_id": "run-1", "trace_id": "another-trace"}
    )
    assert dump_run_record_v2(retry)[field] == dump_run_record_v2(record)[field]


def test_cyclic_and_overdeep_unchecked_evidence_are_structured_rejections() -> None:
    source = parse_scenario(source_doc(single=True))
    cyclic: Doc = {}
    cyclic["self"] = cyclic
    deep: Doc = {}
    at = deep
    for _ in range(65):
        at["next"] = {}
        at = at["next"]
    for payload in (cyclic, deep):
        unsafe_evidence = source.events[0].evidence_input.model_copy(update={"payload": payload})
        unsafe_event = source.events[0].model_copy(update={"evidence_input": unsafe_evidence})
        unsafe = source.model_copy(update={"events": (unsafe_event,)})
        assert "INVALID_JSON_VALUE" in rejection_codes(partial(hash_event_sequence, unsafe))


def test_origin_with_invalid_timezone_raises_structured_error() -> None:
    class BrokenTimezone(tzinfo):
        def utcoffset(self, dt: datetime | None) -> timedelta | None:
            raise TypeError("invalid external timezone")

    source = parse_scenario(source_doc())
    config = finalized_config(source)
    origin = ORIGIN.replace(tzinfo=BrokenTimezone())
    assert "INVALID_REPLAY_ORIGIN" in rejection_codes(
        lambda: verify_replay_origin(config.common_factors.replay, source, origin)
    )


def test_unchecked_replay_factor_is_validated_before_offset_arithmetic() -> None:
    source = parse_scenario(source_doc())
    factor = ReplayFactor(origin_policy="fixed-utc-r1", replay_origin=ORIGIN.isoformat())
    unsafe = factor.model_copy(update={"replay_origin": "not-a-timestamp"})
    assert "INVALID_TIMESTAMP" in rejection_codes(
        lambda: verify_replay_origin(unsafe, source, ORIGIN)
    )
    unsafe = factor.model_copy(update={"origin_policy": "clock"})
    assert "literal_error" in rejection_codes(lambda: verify_replay_origin(unsafe, source, ORIGIN))


def test_current_identity_result_fields_are_excluded_from_hash_inputs() -> None:
    source = parse_scenario(source_doc())
    config = finalized_config(source)
    doc = dump_experiment_config_v2(config)
    for field in ("config_hash", "shared_factors_fingerprint"):
        doc[field]["value"] = "0" * 64
    claims = parse_experiment_config_v2(doc)
    assert hash_experiment_config(claims, source) == config.config_hash
    assert hash_shared_factors(claims, source) == config.shared_factors_fingerprint


@pytest.mark.parametrize("wrong_model", [None, {}, "scenario.json", 1])
def test_pure_event_api_requires_a_validatable_scenario_model(wrong_model: object) -> None:
    assert "NOT_A_MODEL" in rejection_codes(
        lambda: hash_event_sequence(cast(ScenarioDefinition, wrong_model))
    )


def test_permissive_model_extras_cannot_be_silently_omitted_by_snapshot() -> None:
    class PermissiveScenario(ScenarioDefinition):
        model_config = ConfigDict(extra="allow", frozen=True)

    source = PermissiveScenario.model_validate(
        source_doc(single=True) | {"gold": "never-export-this-value"}
    )
    with pytest.raises(ExperimentRecordError) as caught:
        hash_event_sequence(source)
    assert [(v.code, v.loc) for v in caught.value.violations] == [("extra_forbidden", ("gold",))]
    assert "never-export-this-value" not in repr(caught.value.to_dict())


def test_v2_config_cannot_put_requested_seed_into_shared_generation_settings() -> None:
    doc = config_doc(parse_scenario(source_doc()))
    doc["common_factors"]["inference"]["settings"]["seed"] = 17
    assert "SHARED_SEED" in rejection_codes(lambda: parse_experiment_config_v2(doc))


def test_identity_rejection_response_is_structured_and_excludes_source_content() -> None:
    source = parse_scenario(source_doc())
    config = finalized_config(source)
    with pytest.raises(ExperimentIdentityError) as caught:
        verify_experiment_identities(config, source, replay_origin=None)
    assert caught.value.to_dict() == {
        "violations": [
            {
                "code": "INVALID_REPLAY_ORIGIN",
                "loc": ["replay_origin"],
                "message": "expected an aware datetime",
            }
        ]
    }


def test_nested_identity_subclass_default_cannot_hide_from_config_verification() -> None:
    class ExtendedIdentity(ComputedIdentity):
        unregistered_policy: str = Field(default="cannot-drop", exclude=True)

    source = parse_scenario(source_doc())
    config = finalized_config(source)
    original = config.config_hash.model_dump()
    extra = ExtendedIdentity.model_validate(original)
    unsafe = config.model_copy(update={"config_hash": extra})
    assert "extra_forbidden" in rejection_codes(lambda: hash_experiment_config(unsafe, source))
    assert config.config_hash.model_dump() == original
    assert "unregistered_policy" not in extra.model_fields_set


def test_unrelated_model_in_identity_or_payload_is_not_coerced_to_json() -> None:
    source = parse_scenario(source_doc(single=True))
    config = finalized_config(source)
    wrong_identity = config.model_copy(update={"config_hash": config.common_factors.replay})
    assert rejection_codes(lambda: hash_experiment_config(wrong_identity, source))
    evidence = source.events[0].evidence_input.model_copy(
        update={"payload": {"unexpected_model": config.common_factors.replay}}
    )
    unsafe = source.model_copy(
        update={"events": (source.events[0].model_copy(update={"evidence_input": evidence}),)}
    )
    assert "INVALID_JSON_VALUE" in rejection_codes(lambda: hash_event_sequence(unsafe))


def test_nested_run_usage_subclass_default_reaches_exact_v2_dump_validation() -> None:
    from incident_platform.experiments.records import RunUsage

    class ExtendedUsage(RunUsage):
        unregistered_policy: str = Field(default="cannot-drop", exclude=True)

    record = parse_run_record_v2(run_record_document(schema_version="2.0.0"))
    usage = ExtendedUsage.model_validate(record.usage.model_dump())
    unsafe = record.model_copy(update={"usage": usage})
    assert "extra_forbidden" in rejection_codes(lambda: dump_run_record_v2(unsafe))


@pytest.mark.parametrize("tamper", ["stored-unset", "present-missing", "missing-unset"])
def test_original_quality_presence_inconsistency_cannot_change_event_identity(tamper: str) -> None:
    doc = source_doc(single=True)
    if tamper == "missing-unset":
        doc["events"][0]["evidence_input"].pop("quality")
    source = parse_scenario(doc)
    expected = hash_event_sequence(source)
    original = source.model_dump(mode="python", exclude_unset=True)
    evidence = source.events[0].evidence_input.model_copy()
    if tamper == "stored-unset":
        evidence.model_fields_set.remove("quality")
    else:
        object.__delattr__(evidence, "quality")
    stored = dict(vars(evidence))
    present = set(evidence.model_fields_set)
    unsafe = source.model_copy(
        update={"events": (source.events[0].model_copy(update={"evidence_input": evidence}),)}
    )
    with pytest.raises(ExperimentRecordError) as caught:
        hash_event_sequence(unsafe)
    field = "__pydantic_fields_set__" if tamper == "present-missing" else "quality"
    assert any(
        v.code == "INVALID_JSON_VALUE" and v.loc == ("events", 0, "evidence_input", field)
        for v in caught.value.violations
    )
    assert vars(evidence) == stored
    assert evidence.model_fields_set == present
    assert source.model_dump(mode="python", exclude_unset=True) == original
    assert hash_event_sequence(source) == expected


def test_genuine_registered_unset_defaults_preserve_optional_presence_and_hashes() -> None:
    doc = source_doc(single=True)
    doc["events"][0]["evidence_input"].pop("quality")
    source = parse_scenario(doc)
    config = finalized_config(source)
    evidence = source.events[0].evidence_input
    inference = config.common_factors.inference
    assert vars(evidence)["quality"] is None and "quality" not in evidence.model_fields_set
    assert (
        vars(inference)["seed_policy"] is None and "seed_policy" not in inference.model_fields_set
    )
    before = (hash_event_sequence(source), hash_experiment_config(config, source))
    projected = json.loads(canonical_event_sequence_bytes(source))
    assert "quality" not in projected["events"][0]["evidence_input"]
    dumped = dump_experiment_config_v2(config)
    assert "seed_policy" not in dumped["common_factors"]["inference"]
    assert (hash_event_sequence(source), hash_experiment_config(config, source)) == before
    assert vars(evidence)["quality"] is None and "quality" not in evidence.model_fields_set
    assert (
        vars(inference)["seed_policy"] is None and "seed_policy" not in inference.model_fields_set
    )
