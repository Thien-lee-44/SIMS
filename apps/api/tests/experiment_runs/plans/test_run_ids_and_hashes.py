"""Check run settings, results and the values used for input hashes."""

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
from test_raw_evidence_runs import CATALOG, ORIGIN, run_record_document

from incident_platform.contracts.envelope import EnvelopeError
from incident_platform.contracts.errors import (
    BLANK_TEXT,
    DUPLICATE_SET_ELEMENT,
    INVALID_JSON_VALUE,
    INVALID_TIMESTAMP,
    NOT_AN_OBJECT,
    NULL_NOT_ALLOWED,
    ArtifactRejectedError,
)
from incident_platform.contracts.strict_json import (
    DUPLICATE_JSON_KEY,
    MAX_SAFE_INTEGER,
    InvalidJsonError,
)
from incident_platform.experiments.inputs.evidence_run_records import (
    EVIDENCE_RUN_RECORD_KIND,
    EVIDENCE_RUN_SETTINGS_KIND,
    ComputedIdentity,
    EvidenceRunSettings,
    ReplayFactor,
    RunInferenceFactor,
    dump_evidence_run_record,
    dump_evidence_run_settings,
    load_evidence_run_record_json,
    load_evidence_run_settings_json,
    parse_evidence_run_record,
    parse_evidence_run_settings,
)
from incident_platform.experiments.inputs.input_hashes import (
    ExperimentIdentityError,
    encode_checked_comparison_fields,
    encode_checked_run_settings,
    encode_planned_events,
    hash_comparison_factors,
    hash_event_sequence,
    hash_experiment_config,
    verify_experiment_identities,
    verify_replay_origin,
)
from incident_platform.experiments.runs.prepare_evidence_batch import build_evidence_run_settings
from incident_platform.experiments.storage.run_records import (
    FAILURE_DETAILS_MISMATCH,
    FINAL_OUTCOME_MISMATCH,
    SCENARIO_FACTOR_MISMATCH,
    SEED_POLICY_MISMATCH,
    SEED_UNSUPPORTED,
    SELF_RETRY,
    SHARED_SEED,
    STATUS_FAILURE_MISMATCH,
    UNSUPPORTED_SEED_RECORDED,
    ExperimentRecordError,
    MissingHash,
)
from incident_platform.scenario.loader import ScenarioValidationError, parse_scenario
from incident_platform.scenario.model import BASE_REPORTS, ScenarioDefinition

# These helpers change nested JSON to check that invalid inputs are rejected.
Doc = dict[str, Any]
SAMPLE_DATA_FILE = Path(__file__).parents[2] / "test_data" / "scenario" / "fire_case_with_duplicate_delivery.json"


def source_doc(*, single: bool = False) -> Doc:
    doc: Doc = json.loads(SAMPLE_DATA_FILE.read_text(encoding="utf-8"))
    if single:
        doc["events"] = doc["events"][:1]
    return doc


def config_doc(source: ScenarioDefinition) -> Doc:
    from test_paired_batch_plans import make_plan_with_replay_start

    doc = build_evidence_run_settings(make_plan_with_replay_start(), CATALOG)[0].model_dump(
        mode="json", exclude_unset=True,
    )
    for field in ("config_hash", "comparison_inputs_hash"):
        doc[field] = MissingHash.unavailable("hash not checked").model_dump()
    doc["common_factors"]["replay"] = {
        "origin_policy": "fixed-utc-start",
        "replay_origin": ORIGIN.isoformat(),
    }
    doc["scenario"] = {
        field: getattr(source, field)
        for field in ("scenario_id", "scenario_input_id", "scenario_instance_id", "evidence_variant")
    } | {"event_sequence_identity": hash_event_sequence(source).model_dump()}
    return doc


def finalized_config(source: ScenarioDefinition) -> EvidenceRunSettings:
    doc = config_doc(source)
    initial = parse_evidence_run_settings(doc)
    doc["config_hash"] = hash_experiment_config(initial, source).model_dump()
    doc["comparison_inputs_hash"] = hash_comparison_factors(initial, source).model_dump()
    return parse_evidence_run_settings(doc)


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


def test_event_json_matches_the_rfc8785_example() -> None:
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
        '{"entity_refs":["room-a","room-b"],"evidence_id":"smoke_sensor_report",'
        '"modality":"sensor","observed_offset_ms":0,"payload":'
        '{"array":[0,null,"unknown"],"reading":1,"text":"café\u2028\\"line\\""},'
        '"processing_steps":[{"operation":"recognition","producer":"test-recognizer"}],'
        '"raw_ref":"raw:sensor-smoke-a/current_smoke","source_id":"sensor-smoke-a"},'
        '"received_offset_ms":500}],"hash_fields":"case-event-order",'
        '"scenario_schema_id":"scenario_definition"}'
    ).encode("utf-8")
    scenario = parse_scenario(doc)
    assert encode_planned_events(scenario) == expected
    assert hash_event_sequence(scenario).value == sha256(expected).hexdigest()
    # A pinned digest makes byte/normalization drift visible independently of the hasher.
    assert (
        hash_event_sequence(scenario).value
        == "ed9c5f9742e587acbfd36c5b0fa7068d929b1af44faeacd925dbb85cc671f921"
    )


def test_event_hash_input_keeps_all_deliveries_and_optional_fields() -> None:
    scenario = parse_scenario(source_doc())
    projected = json.loads(encode_planned_events(scenario))
    assert set(projected) == {
        "hash_fields",
        "scenario_schema_id",
        "events",
    }
    assert len(projected["events"]) == 3
    assert [event["evidence_input"]["evidence_id"] for event in projected["events"]] == [
        "smoke_sensor_report",
        "staff_report",
        "smoke_sensor_report",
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
        scenario_input_id="renamed_report_set",
        scenario_instance_id="another.clean",
        evidence_variant=BASE_REPORTS,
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
        (("processing_steps",), [{"operation": "recognition", "producer": "another-producer"}]),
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


def test_event_reception_order_count_and_processing_steps_sequence_participate() -> None:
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
    processing_steps = chain["events"][0]["evidence_input"]["processing_steps"]
    processing_steps.append({"operation": "normalization", "producer": "other"})
    first = hash_event_sequence(parse_scenario(chain))
    processing_steps.reverse()
    assert hash_event_sequence(parse_scenario(chain)) != first


def test_unknown_null_absent_quality_and_timestamp_like_strings_remain_distinct() -> None:
    identities = []
    for payload in ({}, {"x": None}, {"x": "unknown"}, {"x": False}, {"x": 0}):
        doc = source_doc(single=True)
        doc["events"][0]["evidence_input"]["payload"] = payload
        identities.append(hash_event_sequence(parse_scenario(doc)).value)
    assert len(set(identities)) == len(identities)
    present = source_doc(single=True)
    without_quality = copy.deepcopy(present)
    del without_quality["events"][0]["evidence_input"]["quality"]
    assert hash_event_sequence(parse_scenario(present)) != hash_event_sequence(
        parse_scenario(without_quality)
    )
    for text in ("2026-10-22T02:00:00Z", "2026-10-22T09:00:00+07:00", "é", "e\u0301"):
        doc = source_doc(single=True)
        doc["events"][0]["evidence_input"]["payload"] = {"text": text}
        identities.append(hash_event_sequence(parse_scenario(doc)).value)
    assert len(set(identities)) == len(identities)


@pytest.mark.parametrize(
    ("path", "value", "code"),
    [
        (("schema_version",), "unexpected_format", "extra_forbidden"),
        (("events", 0, "sequence"), 2, "SEQUENCE_NOT_CONTIGUOUS"),
        (("events", 1, "event_id"), "deliver_smoke_report", "DUPLICATE_EVENT_ID"),
        (("events", 0, "received_offset_ms"), 60001, "EVENTS_OUT_OF_ORDER"),
        (("events", 0, "evidence_input", "observed_offset_ms"), 501, "OBSERVED_AFTER_RECEIVED"),
        (("events", 0, "evidence_input", "quality"), None, NULL_NOT_ALLOWED),
        (("events", 0, "evidence_input", "entity_refs"), ["a", "a"], DUPLICATE_SET_ELEMENT),
        (("events", 0, "evidence_input", "payload"), {"x": float("nan")}, INVALID_JSON_VALUE),
    ],
)
def test_event_hashing_rejects_invalid_source_data_before_selecting_fields(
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
    unknown = source.events[0].evidence_input.model_copy(update={"expected_answer": "must-not-disappear"})
    unsafe = source.model_copy(
        update={"events": (source.events[0].model_copy(update={"evidence_input": unknown}),)}
    )
    assert "extra_forbidden" in rejection_codes(partial(hash_event_sequence, unsafe))
    assert "extra_forbidden" in rejection_codes(
        lambda: hash_event_sequence(source.model_copy(update={"schema_version": "unexpected_format"}))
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


def test_full_and_comparison_hashes_cover_the_expected_fields() -> None:
    source = parse_scenario(source_doc())
    config = finalized_config(source)
    full = json.loads(encode_checked_run_settings(config, source))
    shared = json.loads(encode_checked_comparison_fields(config, source))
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
    assert verified.comparison_inputs_hash == config.comparison_inputs_hash
    assert verified.event_sequence_identity == config.scenario.event_sequence_identity


def test_missing_seed_policy_stays_absent_after_validation() -> None:
    source = parse_scenario(source_doc())
    config = finalized_config(source)
    factor = config.common_factors.inference
    revalidated = RunInferenceFactor.model_validate(factor)
    assert "seed_policy" not in revalidated.model_fields_set
    assert EvidenceRunSettings.model_validate(config) == config
    assert "seed_policy" not in dump_evidence_run_settings(config)["common_factors"]["inference"]
    doc = dump_evidence_run_settings(config)
    doc["common_factors"]["inference"]["seed_policy"] = config.randomness.seed_policy
    explicit = parse_evidence_run_settings(doc)
    assert hash_comparison_factors(explicit, source) == hash_comparison_factors(config, source)
    assert hash_experiment_config(explicit, source) != hash_experiment_config(config, source)
    doc["common_factors"]["inference"]["seed_policy"] = None
    assert NULL_NOT_ALLOWED in rejection_codes(lambda: parse_evidence_run_settings(doc))
    doc["common_factors"]["inference"]["seed_policy"] = "different"
    assert SEED_POLICY_MISMATCH in rejection_codes(lambda: parse_evidence_run_settings(doc))


@pytest.mark.parametrize(
    ("path", "value", "shared_changes"),
    [
        (("config_id",), "another-config", False),
        (("suite_id",), "another-suite", False),
        (("batch_id",), "another-batch", False),
        (("repetition_index",), 2, False),
        (("randomness", "requested_seed"), 22, False),
        (("configuration_specific", "prompt", "instruction_set"), "different-prompt", False),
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
    doc = dump_evidence_run_settings(config)
    set_path(doc, path, value)
    other = parse_evidence_run_settings(doc)
    common = hash_comparison_factors(config, source)
    assert (hash_comparison_factors(other, source) != common) == shared_changes
    is_audit = path in (("config_id",), ("suite_id",), ("batch_id",), ("repetition_index",))
    assert (hash_experiment_config(other, source) != config.config_hash) != is_audit


@pytest.mark.parametrize("field", ["config_hash", "comparison_inputs_hash"])
def test_parsed_forged_digest_never_becomes_verified(field: str) -> None:
    source = parse_scenario(source_doc())
    doc = dump_evidence_run_settings(finalized_config(source))
    doc[field]["value"] = "0" * 64
    parsed = parse_evidence_run_settings(doc)
    assert isinstance(getattr(parsed, field), ComputedIdentity)
    assert "IDENTITY_MISMATCH" in rejection_codes(
        lambda: verify_experiment_identities(parsed, source, replay_origin=ORIGIN)
    )


@pytest.mark.parametrize(
    "field", ["config_hash", "comparison_inputs_hash", "event_sequence_identity"]
)
def test_unavailable_identity_never_proves_verification(field: str) -> None:
    source = parse_scenario(source_doc())
    doc = dump_evidence_run_settings(finalized_config(source))
    target = doc["scenario"] if field == "event_sequence_identity" else doc
    target[field] = MissingHash.unavailable("not resolved").model_dump()
    parsed = parse_evidence_run_settings(doc)
    assert "IDENTITY_UNAVAILABLE" in rejection_codes(
        lambda: verify_experiment_identities(parsed, source, replay_origin=ORIGIN)
    )


@pytest.mark.parametrize(
    "field", ["scenario_id", "scenario_input_id", "scenario_instance_id", "evidence_variant"]
)
def test_source_labels_are_checked_separately_from_event_hash(field: str) -> None:
    doc = source_doc()
    source = parse_scenario(doc)
    config = finalized_config(source)
    doc[field] = BASE_REPORTS if field == "evidence_variant" else "another-id"
    changed = parse_scenario(doc)
    assert hash_event_sequence(changed) == hash_event_sequence(source)
    assert SCENARIO_FACTOR_MISMATCH in rejection_codes(
        lambda: hash_experiment_config(config, changed)
    )


@pytest.mark.parametrize(
    "field", ["config_hash", "comparison_inputs_hash", "event_sequence_identity"]
)
def test_settings_reject_an_identity_for_the_wrong_kind_of_data(field: str) -> None:
    source = parse_scenario(source_doc())
    doc = dump_evidence_run_settings(finalized_config(source))
    target = doc["scenario"] if field == "event_sequence_identity" else doc
    target[field]["hash_fields"] = (
        "shared-run-settings" if field != "comparison_inputs_hash" else "run-settings"
    )
    assert "HASH_FIELDS_MISMATCH" in rejection_codes(
        lambda: parse_evidence_run_settings(doc)
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("hash_algorithm", "sha-1"),
        ("json_format", "arbitrary-json"),
        ("hash_fields", "unregistered_hash_fields"),
        ("value", "A" * 64),
        ("value", "0" * 63),
        ("reason", "computed form has no reason"),
    ],
)
def test_forged_identity_metadata_is_rejected(field: str, value: object) -> None:
    source = parse_scenario(source_doc())
    doc = dump_evidence_run_settings(finalized_config(source))
    doc["config_hash"][field] = value
    assert rejection_codes(lambda: parse_evidence_run_settings(doc))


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
    doc = dump_evidence_run_settings(config)
    doc["common_factors"]["inference"]["settings"]["temperature"] = 1e25
    assert INVALID_JSON_VALUE in rejection_codes(
        lambda: hash_experiment_config(parse_evidence_run_settings(doc), source)
    )


def test_origin_timezone_equivalence_normalizes_both_config_hashes() -> None:
    source = parse_scenario(source_doc())
    config = finalized_config(source)
    doc = dump_evidence_run_settings(config)
    doc["common_factors"]["replay"]["replay_origin"] = "2026-10-22T09:00:00+07:00"
    equivalent = parse_evidence_run_settings(doc)
    assert hash_experiment_config(equivalent, source) == config.config_hash
    assert hash_comparison_factors(equivalent, source) == config.comparison_inputs_hash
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
def test_all_planned_offsets_must_fit_the_start_time(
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
    factor = ReplayFactor(origin_policy="fixed-utc-start", replay_origin=origin)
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
    assert rejection_codes(lambda: parse_evidence_run_settings(doc))


def test_current_settings_and_results_round_trip_and_reject_the_old_format() -> None:
    source = parse_scenario(source_doc())
    settings = finalized_config(source)
    settings_data = dump_evidence_run_settings(settings)
    assert load_evidence_run_settings_json(json.dumps(settings_data)) == settings
    assert "schema_version" not in settings_data
    assert "extra_forbidden" in rejection_codes(
        lambda: parse_evidence_run_settings(settings_data | {"schema_version": "unexpected_format"})
    )

    record_data = run_record_document()
    record_data["config_hash"] = settings.config_hash.model_dump()
    record_data["comparison_inputs_hash"] = settings.comparison_inputs_hash.model_dump()
    record = parse_evidence_run_record(record_data)
    assert load_evidence_run_record_json(json.dumps(dump_evidence_run_record(record))) == record
    assert "extra_forbidden" in rejection_codes(
        lambda: parse_evidence_run_record(record_data | {"schema_version": "unexpected_format"})
    )
    assert "literal_error" in rejection_codes(
        lambda: parse_evidence_run_record(record_data | {"schema_id": "run_record", "schema_version": "unexpected_format"})
    )


@pytest.mark.parametrize(
    ("changes", "code"),
    [
        ({"failure_class": "provider_error", "failure_details": {}}, STATUS_FAILURE_MISMATCH),
        ({"execution_status": "failed"}, STATUS_FAILURE_MISMATCH),
        (
            {"execution_status": "failed", "failure_class": "timeout", "failure_details": {}},
            STATUS_FAILURE_MISMATCH,
        ),
        (
            {
                "execution_status": "failed",
                "failure_class": "provider_error",
                "failure_details": None,
            },
            FAILURE_DETAILS_MISMATCH,
        ),
        (
            {
                "execution_status": "cancelled",
                "failure_class": "cancelled",
                "failure_details": {},
                "final_outcome": "handoff",
            },
            FINAL_OUTCOME_MISMATCH,
        ),
        ({"final_outcome": None}, FINAL_OUTCOME_MISMATCH),
        ({"seed": 7, "seed_support": SEED_UNSUPPORTED}, UNSUPPORTED_SEED_RECORDED),
        ({"retry_of_run_id": "run-1"}, SELF_RETRY),
    ],
)
def test_run_record_rejects_invalid_values(changes: Doc, code: str) -> None:
    document = run_record_document(**changes)
    assert code in rejection_codes(lambda: parse_evidence_run_record(document))


@pytest.mark.parametrize("number", [None, 2, "unexpected_format"])
def test_readers_require_named_record_types_and_no_format_number(number: object) -> None:
    for reader, kind in (
        (parse_evidence_run_settings, EVIDENCE_RUN_SETTINGS_KIND),
        (parse_evidence_run_record, EVIDENCE_RUN_RECORD_KIND),
    ):
        assert "extra_forbidden" in rejection_codes(
            partial(reader, {"schema_id": kind, "schema_version": number})
        )
        assert "literal_error" in rejection_codes(partial(reader, {"schema_id": "case_record"}))
        assert "missing" in rejection_codes(partial(reader, {}))
        assert NOT_AN_OBJECT in rejection_codes(partial(reader, []))


def test_settings_reader_rejects_duplicate_keys_and_unknown_fields() -> None:
    assert DUPLICATE_JSON_KEY in rejection_codes(
        lambda: load_evidence_run_settings_json(
            '{"schema_id":"evidence_run_settings","schema_id":"evidence_run_settings"}'
        )
    )
    doc = config_doc(parse_scenario(source_doc()))
    doc["config_hash"]["hash_fields"] = "run-settings"
    assert "extra_forbidden" in rejection_codes(lambda: parse_evidence_run_settings(doc))
    doc["config_hash"] = MissingHash.unavailable("hash not checked").model_dump()
    doc["config_hash"]["reason"] = "   "
    assert BLANK_TEXT in rejection_codes(lambda: parse_evidence_run_settings(doc))


@pytest.mark.parametrize("field", ["config_hash", "comparison_inputs_hash"])
def test_run_record_rejects_wrong_hash_fields_even_when_saving(field: str) -> None:
    source = parse_scenario(source_doc())
    config = finalized_config(source)
    doc = run_record_document()
    doc[field] = hash_event_sequence(source).model_dump()
    assert "HASH_FIELDS_MISMATCH" in rejection_codes(lambda: parse_evidence_run_record(doc))
    doc[field] = getattr(config, field).model_dump()
    record = parse_evidence_run_record(doc)
    unsafe = record.model_copy(update={"execution_status": "invented"})
    assert "literal_error" in rejection_codes(lambda: dump_evidence_run_record(unsafe))
    unsafe = record.model_copy(update={"unregistered": "must-not-vanish"})
    assert "extra_forbidden" in rejection_codes(lambda: dump_evidence_run_record(unsafe))
    retry = record.model_copy(
        update={"run_id": "run-retry", "retry_of_run_id": "run-1", "trace_id": "another-trace"}
    )
    assert dump_evidence_run_record(retry)[field] == dump_evidence_run_record(record)[field]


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
        assert INVALID_JSON_VALUE in rejection_codes(partial(hash_event_sequence, unsafe))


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
    factor = ReplayFactor(origin_policy="fixed-utc-start", replay_origin=ORIGIN.isoformat())
    unsafe = factor.model_copy(update={"replay_origin": "not-a-timestamp"})
    assert INVALID_TIMESTAMP in rejection_codes(
        lambda: verify_replay_origin(unsafe, source, ORIGIN)
    )
    unsafe = factor.model_copy(update={"origin_policy": "clock"})
    assert "literal_error" in rejection_codes(lambda: verify_replay_origin(unsafe, source, ORIGIN))


def test_current_identity_result_fields_are_excluded_from_hash_inputs() -> None:
    source = parse_scenario(source_doc())
    config = finalized_config(source)
    doc = dump_evidence_run_settings(config)
    for field in ("config_hash", "comparison_inputs_hash"):
        doc[field]["value"] = "0" * 64
    claims = parse_evidence_run_settings(doc)
    assert hash_experiment_config(claims, source) == config.config_hash
    assert hash_comparison_factors(claims, source) == config.comparison_inputs_hash


@pytest.mark.parametrize("wrong_model", [None, {}, "scenario.json", 1])
def test_pure_event_api_requires_a_validatable_scenario_model(wrong_model: object) -> None:
    assert "NOT_A_MODEL" in rejection_codes(
        lambda: hash_event_sequence(cast(ScenarioDefinition, wrong_model))
    )


def test_copying_run_settings_rejects_extra_model_fields() -> None:
    class PermissiveScenario(ScenarioDefinition):
        model_config = ConfigDict(extra="allow", frozen=True)

    source = PermissiveScenario.model_validate(
        source_doc(single=True) | {"expected_answer": "never-export-this-value"}
    )
    with pytest.raises(ExperimentRecordError) as caught:
        hash_event_sequence(source)
    assert [(v.code, v.loc) for v in caught.value.violations] == [("extra_forbidden", ("expected_answer",))]
    assert "never-export-this-value" not in repr(caught.value.to_dict())


def test_matched_run_settings_keep_requested_seed_out_of_shared_settings() -> None:
    doc = config_doc(parse_scenario(source_doc()))
    doc["common_factors"]["inference"]["settings"]["seed"] = 17
    assert SHARED_SEED in rejection_codes(lambda: parse_evidence_run_settings(doc))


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
    assert INVALID_JSON_VALUE in rejection_codes(lambda: hash_event_sequence(unsafe))


def test_run_record_writer_rejects_undeclared_nested_usage_fields() -> None:
    from incident_platform.experiments.storage.run_records import RunUsage

    class ExtendedUsage(RunUsage):
        unregistered_policy: str = Field(default="cannot-drop", exclude=True)

    record = parse_evidence_run_record(run_record_document())
    usage = ExtendedUsage.model_validate(record.usage.model_dump())
    unsafe = record.model_copy(update={"usage": usage})
    assert "extra_forbidden" in rejection_codes(lambda: dump_evidence_run_record(unsafe))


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
        v.code == INVALID_JSON_VALUE and v.loc == ("events", 0, "evidence_input", field)
        for v in caught.value.violations
    )
    assert vars(evidence) == stored
    assert evidence.model_fields_set == present
    assert source.model_dump(mode="python", exclude_unset=True) == original
    assert hash_event_sequence(source) == expected


def test_genuine_registered_unset_defaults_keep_optional_presence_and_hashes() -> None:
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
    projected = json.loads(encode_planned_events(source))
    assert "quality" not in projected["events"][0]["evidence_input"]
    dumped = dump_evidence_run_settings(config)
    assert "seed_policy" not in dumped["common_factors"]["inference"]
    assert (hash_event_sequence(source), hash_experiment_config(config, source)) == before
    assert vars(evidence)["quality"] is None and "quality" not in evidence.model_fields_set
    assert (
        vars(inference)["seed_policy"] is None and "seed_policy" not in inference.model_fields_set
    )
