"""Check scenario inputs, their timeline and how they are saved."""

import copy
import json
import pickle
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from incident_platform.contracts.envelope import EnvelopeError, EnvelopeErrorCode
from incident_platform.contracts.errors import (
    DUPLICATE_SET_ELEMENT,
    INVALID_JSON_VALUE,
    INVALID_UNICODE,
    NOT_AN_OBJECT,
    NULL_NOT_ALLOWED,
)
from incident_platform.contracts.strict_json import (
    DUPLICATE_JSON_KEY,
    JSON_TOO_DEEP,
    MAX_JSON_DEPTH,
    InvalidJsonError,
)
from incident_platform.scenario.loader import (
    ScenarioValidationError,
    dump_scenario,
    load_scenario_json,
    parse_scenario,
)
from incident_platform.scenario.model import (
    EVIDENCE_OBJECT_DOCUMENT_DEPTH,
    EvidenceInput,
    ScenarioDefinition,
)

SAMPLE = Path(__file__).parents[1] / "test_data" / "scenario" / "fire_case_with_duplicate_delivery.json"
# Any: test helpers mutate arbitrary nested JSON test data.
Doc = dict[str, Any]


def valid_doc() -> Doc:
    doc: Doc = json.loads(SAMPLE.read_text(encoding="utf-8"))
    return doc


def first_evidence(doc: Doc) -> Doc:
    evidence: Doc = doc["events"][0]["evidence_input"]
    return evidence


def rejection(doc: object) -> list[tuple[str, tuple[str | int, ...]]]:
    with pytest.raises(ScenarioValidationError) as caught:
        parse_scenario(doc)
    return [(v.code, v.loc) for v in caught.value.violations]


# --- valid scenarios ---------------------------------------------------------------


def test_minimal_scenario_round_trips_exactly() -> None:
    raw = SAMPLE.read_text(encoding="utf-8")
    scenario = load_scenario_json(raw)
    assert dump_scenario(scenario) == json.loads(raw)
    assert parse_scenario(dump_scenario(scenario)) == scenario


def test_absent_quality_stays_absent() -> None:
    dumped = dump_scenario(parse_scenario(valid_doc()))
    assert "quality" not in dumped["events"][1]["evidence_input"]


def test_key_order_does_not_matter() -> None:
    doc = valid_doc()
    reordered = {key: doc[key] for key in reversed(list(doc))}
    assert parse_scenario(reordered) == parse_scenario(doc)


def test_delayed_evidence_keeps_both_times() -> None:
    event = parse_scenario(valid_doc()).events[1]
    assert event.evidence_input.observed_offset_ms == 1000
    assert event.received_offset_ms == 60000


def test_redelivery_and_same_offset_tie_follow_sequence() -> None:
    events = parse_scenario(valid_doc()).events
    assert [e.event_id for e in events] == ["deliver_smoke_report", "deliver_staff_report", "repeat_smoke_report"]
    assert events[1].received_offset_ms == events[2].received_offset_ms
    assert events[0].evidence_input == events[2].evidence_input


def test_only_repeated_evidence_is_serialized_for_comparison(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The test data delivers smoke_sensor_report twice and staff_report once: one comparison
    # serializes the two deliveries of the repeated evidence and nothing else.
    compared: list[str] = []
    original = EvidenceInput.identity_content

    def counting(self: EvidenceInput) -> str:
        compared.append(self.evidence_id)
        return original(self)

    monkeypatch.setattr(EvidenceInput, "identity_content", counting)
    events = parse_scenario(valid_doc()).events
    repeated = events[0].evidence_input.evidence_id
    assert compared == [repeated, repeated]


def test_distinct_ids_with_same_content_are_duplicate_alerts_not_conflicts() -> None:
    doc = valid_doc()
    doc["events"][2]["evidence_input"]["evidence_id"] = "separate_smoke_report"
    scenario = parse_scenario(doc)
    assert scenario.events[0].evidence_input.evidence_id != (
        scenario.events[2].evidence_input.evidence_id
    )


@pytest.mark.parametrize(
    "mutate",
    [
        pytest.param(lambda d: first_evidence(d).update(observed_offset_ms=500), id="observed-eq"),
        pytest.param(
            lambda d: [e["evidence_input"].update(observed_offset_ms=-3_600_000)
                       for e in d["events"]],
            id="stale-negative-observed",
        ),
        pytest.param(
            lambda d: d.update(incident_families=["fire_smoke", "equipment_utility"]),
            id="combined-families",
        ),
        pytest.param(lambda d: d.update(evidence_variant="stale_irrelevant"), id="variant"),
        pytest.param(lambda d: first_evidence(d).update(entity_refs=[]), id="no-entity-refs"),
        pytest.param(lambda d: first_evidence(d).update(evidence_id="a" * 128), id="id-max-length"),
        pytest.param(lambda d: first_evidence(d).update(raw_ref="https://x.test/a?b=1#" + "c" * 491),
                     id="raw-ref-uri-max-length"),
        pytest.param(lambda d: d["events"][2].update(received_offset_ms=2**53 - 1),
                     id="received-max-safe"),
    ],
)
def test_accepts(mutate: Callable[[Doc], object]) -> None:
    doc = valid_doc()
    mutate(doc)
    if doc["events"][0]["evidence_input"] != doc["events"][2]["evidence_input"]:
        doc["events"][2]["evidence_input"] = copy.deepcopy(first_evidence(doc))
    parse_scenario(doc)


# --- field-level rejections --------------------------------------------------------


def _set(path: tuple[str | int, ...], value: object) -> Callable[[Doc], None]:
    def mutate(doc: Doc) -> None:
        target: Any = doc
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value

    return mutate


def _drop(path: tuple[str | int, ...]) -> Callable[[Doc], None]:
    def mutate(doc: Doc) -> None:
        target: Any = doc
        for key in path[:-1]:
            target = target[key]
        del target[path[-1]]

    return mutate


EV = ("events", 1, "evidence_input")  # second event: not redelivered, so no conflict side effect

FIELD_CASES: list[tuple[str, Callable[[Doc], None], str, tuple[str | int, ...]]] = [
    ("missing-scenario-input-id", _drop(("scenario_input_id",)), "missing", ("scenario_input_id",)),
    ("unknown-variant", _set(("evidence_variant",), "simultaneous"), "literal_error",
     ("evidence_variant",)),
    ("variant-case", _set(("evidence_variant",), "Clean"), "literal_error", ("evidence_variant",)),
    ("variant-split-stale", _set(("evidence_variant",), "stale"), "literal_error",
     ("evidence_variant",)),
    ("variant-split-irrelevant", _set(("evidence_variant",), "irrelevant"), "literal_error",
     ("evidence_variant",)),
    ("family-case", _set(("incident_families",), ["fire_smoke", "Equipment_Utility"]),
     "literal_error", ("incident_families", 1)),
    ("no-family", _set(("incident_families",), []), "too_short", ("incident_families",)),
    ("duplicate-family", _set(("incident_families",), ["fire_smoke", "fire_smoke"]),
     DUPLICATE_SET_ELEMENT, ("incident_families",)),
    ("unknown-difficulty", _set(("difficulty",), "hard"), "literal_error", ("difficulty",)),
    ("unknown-split", _set(("split",), "test"), "literal_error", ("split",)),
    ("no-events", _set(("events",), []), "too_short", ("events",)),
    ("expected_actions_in_scenario", _set(("expected_actions",), []), "extra_forbidden", ("expected_actions",)),
    ("irrelevance_label_in_event", _set(("events", 1, "is_irrelevant"), True), "extra_forbidden",
     ("events", 1, "is_irrelevant")),
    ("incident-id-on-evidence", _set((*EV, "incident_id"), "inc-1"), "extra_forbidden",
     (*EV, "incident_id")),
    ("received-at-on-evidence", _set((*EV, "received_offset_ms"), 1), "extra_forbidden",
     (*EV, "received_offset_ms")),
    ("unknown-event-type", _set(("events", 1, "event_type"), "operator_note"), "literal_error",
     ("events", 1, "event_type")),
    ("sequence-string", _set(("events", 1, "sequence"), "2"), "int_type",
     ("events", 1, "sequence")),
    ("sequence-bool", _set(("events", 0, "sequence"), True), "int_type",
     ("events", 0, "sequence")),
    ("sequence-zero", _set(("events", 0, "sequence"), 0), "greater_than_equal",
     ("events", 0, "sequence")),
    ("received-negative", _set(("events", 0, "received_offset_ms"), -1), "greater_than_equal",
     ("events", 0, "received_offset_ms")),
    ("received-float", _set(("events", 1, "received_offset_ms"), 60000.0), "int_type",
     ("events", 1, "received_offset_ms")),
    ("observed-missing", _drop((*EV, "observed_offset_ms")), "missing",
     (*EV, "observed_offset_ms")),
    ("observed-unsafe", _set((*EV, "observed_offset_ms"), -(2**53)), "greater_than_equal",
     (*EV, "observed_offset_ms")),
    ("unknown-modality", _set((*EV, "modality"), "video"), "literal_error", (*EV, "modality")),
    ("id-whitespace", _set((*EV, "evidence_id"), " staff_report"), "string_pattern_mismatch",
     (*EV, "evidence_id")),
    ("id-empty", _set((*EV, "source_id"), ""), "string_pattern_mismatch", (*EV, "source_id")),
    ("id-trailing-newline", _set((*EV, "evidence_id"), "staff_report\n"),
     "string_pattern_mismatch", (*EV, "evidence_id")),
    ("id-non-ascii", _set((*EV, "evidence_id"), "phòng-a"), "string_pattern_mismatch",
     (*EV, "evidence_id")),
    ("id-too-long", _set((*EV, "evidence_id"), "a" * 129), "string_pattern_mismatch",
     (*EV, "evidence_id")),
    ("received-above-safe", _set(("events", 2, "received_offset_ms"), 2**53),
     "less_than_equal", ("events", 2, "received_offset_ms")),
    ("quality-not-object", _set((*EV, "quality"), [1]), "dict_type", (*EV, "quality")),
    ("payload-lone-surrogate", _set((*EV, "payload"), {"t": "\ud800"}), INVALID_JSON_VALUE,
     (*EV, "payload")),
    ("payload-key-lone-surrogate", _set((*EV, "payload"), {"\udc00": 1}),
     INVALID_JSON_VALUE, (*EV, "payload")),
    ("duplicate-entity-ref", _set((*EV, "entity_refs"), ["room-a", "room-a"]),
     DUPLICATE_SET_ELEMENT, (*EV, "entity_refs")),
    ("payload-not-object", _set((*EV, "payload"), ["x"]), "dict_type", (*EV, "payload")),
    ("payload-nan", _set((*EV, "payload"), {"v": float("nan")}), INVALID_JSON_VALUE,
     (*EV, "payload")),
    ("payload-unsafe-int", _set((*EV, "payload"), {"v": [2**60]}), INVALID_JSON_VALUE,
     (*EV, "payload")),
    ("quality-null", _set((*EV, "quality"), None), NULL_NOT_ALLOWED, (*EV, "quality")),
    ("raw-ref-missing", _drop((*EV, "raw_ref")), "missing", (*EV, "raw_ref")),
    ("raw-ref-empty", _set((*EV, "raw_ref"), ""), "string_pattern_mismatch", (*EV, "raw_ref")),
    ("raw-ref-whitespace", _set((*EV, "raw_ref"), "raw:report 1"), "string_pattern_mismatch",
     (*EV, "raw_ref")),
    ("raw-ref-too-long", _set((*EV, "raw_ref"), "r" * 513), "string_pattern_mismatch",
     (*EV, "raw_ref")),
    ("raw-ref-null", _set((*EV, "raw_ref"), None), "string_type", (*EV, "raw_ref")),
    ("processing_steps-empty", _set((*EV, "processing_steps"), []), "too_short", (*EV, "processing_steps")),
    ("processing_steps-missing", _drop((*EV, "processing_steps")), "missing", (*EV, "processing_steps")),
]


# --- timeline invariants -------------------------------------------------------------


TIMELINE_CASES: list[tuple[str, Callable[[Doc], None], str, tuple[str | int, ...]]] = [
    ("sequence-gap", _set(("events", 2, "sequence"), 4), "SEQUENCE_NOT_CONTIGUOUS",
     ("events", 2, "sequence")),
    ("duplicate-event-id", _set(("events", 2, "event_id"), "deliver_smoke_report"), "DUPLICATE_EVENT_ID",
     ("events", 2, "event_id")),
    ("received-decreases", _set(("events", 2, "received_offset_ms"), 59999),
     "EVENTS_OUT_OF_ORDER", ("events", 2, "received_offset_ms")),
    ("observed-after-received", _set((*EV, "observed_offset_ms"), 60001),
     "OBSERVED_AFTER_RECEIVED", (*EV, "observed_offset_ms")),
    ("evidence-id-reused-new-payload", _set(("events", 2, "evidence_input", "payload"), {}),
     "EVIDENCE_ID_CONFLICT", ("events", 2, "evidence_input")),
    ("evidence-id-reused-quality-dropped", _drop(("events", 2, "evidence_input", "quality")),
     "EVIDENCE_ID_CONFLICT", ("events", 2, "evidence_input")),
    ("evidence-id-reused-new-source", _set(("events", 1, "evidence_input", "evidence_id"),
                                           "smoke_sensor_report"),
     "EVIDENCE_ID_CONFLICT", ("events", 1, "evidence_input")),
]


@pytest.mark.parametrize(
    ("mutate", "code", "loc"),
    [pytest.param(m, c, loc, id=name) for name, m, c, loc in FIELD_CASES + TIMELINE_CASES],
)
def test_invalid_scenario_reports_the_error_and_field(
    mutate: Callable[[Doc], None], code: str, loc: tuple[str | int, ...]
) -> None:
    doc = valid_doc()
    mutate(doc)
    assert rejection(doc) == [(code, loc)]


STEP_A = {"operation": "recognition", "producer": "test-recognizer"}
STEP_B = {"operation": "normalization", "producer": "test-normalizer"}

# (first delivery fields, re-delivery fields, same evidence?)
REDELIVERY_CASES: list[tuple[str, Doc, Doc, bool]] = [
    ("payload-key-order", {"payload": {"a": 1, "b": 2}}, {"payload": {"b": 2, "a": 1}}, True),
    ("entity-refs-are-a-set", {"entity_refs": ["room-a", "room-b"]},
     {"entity_refs": ["room-b", "room-a"]}, True),
    ("processing_steps-is-a-sequence", {"processing_steps": [STEP_A, STEP_B]},
     {"processing_steps": [STEP_B, STEP_A]}, False),
    ("one-is-not-true", {"payload": {"flag": 1}}, {"payload": {"flag": True}}, False),
    # Compare numbers by value. Booleans stay a separate type.
    ("one-is-one-point-zero", {"payload": {"v": 1}}, {"payload": {"v": 1.0}}, True),
    ("zero-is-negative-zero", {"payload": {"v": 0.0}}, {"payload": {"v": -0.0}}, True),
    ("nested-numbers", {"payload": {"a": [1, {"b": 2.0}]}}, {"payload": {"a": [1.0, {"b": 2}]}},
     True),
    ("fractions-differ", {"payload": {"v": 0.5}}, {"payload": {"v": 0.25}}, False),
    ("zero-is-not-false", {"payload": {"v": 0}}, {"payload": {"v": False}}, False),
    ("no-unicode-normalization", {"payload": {"t": "é"}}, {"payload": {"t": "é"}},
     False),
    ("different-raw-data", {"raw_ref": "raw:a/1"}, {"raw_ref": "raw:a/2"}, False),
]


@pytest.mark.parametrize(
    ("first", "again", "same"),
    [pytest.param(f, a, s, id=name) for name, f, a, s in REDELIVERY_CASES],
)
def test_redelivery_identity(first: Doc, again: Doc, same: bool) -> None:
    doc = valid_doc()
    doc["events"][0]["evidence_input"].update(first)
    doc["events"][2]["evidence_input"].update(again)
    if same:
        parse_scenario(doc)
    else:
        assert rejection(doc) == [("EVIDENCE_ID_CONFLICT", ("events", 2, "evidence_input"))]


def test_reports_every_timeline_violation_machine_readably() -> None:
    doc = valid_doc()
    doc["events"][1]["sequence"] = 5
    doc["events"][2]["event_id"] = "deliver_smoke_report"
    with pytest.raises(ScenarioValidationError) as caught:
        parse_scenario(doc)
    assert caught.value.to_dict() == {
        "schema_id": "scenario_definition",
        "violations": [
            {"code": "SEQUENCE_NOT_CONTIGUOUS", "loc": ["events", 1, "sequence"],
             "message": "expected sequence 2, got 5"},
            {"code": "DUPLICATE_EVENT_ID", "loc": ["events", 2, "event_id"],
             "message": "duplicate 'deliver_smoke_report'"},
        ],
    }


def test_direct_model_construction_cannot_bypass_invariants() -> None:
    doc = valid_doc()
    doc["events"][2]["received_offset_ms"] = 0
    with pytest.raises(ValidationError):
        ScenarioDefinition.model_validate(doc)


def test_scenario_is_immutable() -> None:
    scenario = parse_scenario(valid_doc())
    with pytest.raises(ValidationError):
        scenario.events[0].evidence_input.observed_offset_ms = 5


# Inputs the loader rejects.


def test_rejects_non_object_document() -> None:
    assert rejection([valid_doc()]) == [(NOT_AN_OBJECT, ())]


def test_envelope_is_checked_before_fields() -> None:
    doc = valid_doc()
    doc["schema_id"] = "evidence_record"
    del doc["events"]
    with pytest.raises(EnvelopeError) as caught:
        parse_scenario(doc)
    assert caught.value.code is EnvelopeErrorCode.UNKNOWN_SCHEMA_ID


def test_json_loader_rejects_duplicate_keys_before_validation() -> None:
    raw = SAMPLE.read_text(encoding="utf-8").replace(
        '"split": "sample",', '"split": "sample", "split": "evaluation",'
    )
    with pytest.raises(InvalidJsonError) as caught:
        load_scenario_json(raw)
    assert caught.value.code == DUPLICATE_JSON_KEY


def test_json_loader_rejects_lone_surrogate() -> None:
    raw = SAMPLE.read_text(encoding="utf-8").replace('"test-report"', '"\\ud800"')
    with pytest.raises(InvalidJsonError) as caught:
        load_scenario_json(raw)
    assert caught.value.code == INVALID_UNICODE


def test_nested_payload_and_quality_cannot_be_mutated() -> None:
    doc = valid_doc()
    doc["events"][0]["evidence_input"]["payload"] = {"reading": "x", "series": [1, {"k": 2}]}
    doc["events"][2]["evidence_input"]["payload"] = {"reading": "x", "series": [1, {"k": 2}]}
    evidence = parse_scenario(doc).events[0].evidence_input
    with pytest.raises(TypeError):
        evidence.payload["injected"] = "x"  # read-only mapping
    with pytest.raises(AttributeError):
        evidence.payload["series"].append(3)  # arrays are tuples
    with pytest.raises(TypeError):
        evidence.payload["series"][1]["k"] = 3
    assert evidence.quality is not None
    with pytest.raises(TypeError):
        evidence.quality["note"] = "changed"


def test_dumps_are_independent_mutable_copies() -> None:
    scenario = parse_scenario(valid_doc())
    dumped = dump_scenario(scenario)
    dumped["events"][0]["evidence_input"]["payload"]["reading"] = "changed"
    assert scenario.events[0].evidence_input.payload["reading"] == "test-value"
    assert dump_scenario(scenario) == valid_doc()


def _bypassed(change: Callable[[ScenarioDefinition], ScenarioDefinition]) -> ScenarioDefinition:
    return change(parse_scenario(valid_doc()))


def _nested_payload(scenario: ScenarioDefinition, payload: object) -> ScenarioDefinition:
    event = scenario.events[0]
    evidence = event.evidence_input.model_copy(update={"payload": payload})
    first = event.model_copy(update={"evidence_input": evidence})
    return scenario.model_copy(update={"events": (first, *scenario.events[1:])})


@pytest.mark.parametrize(("change", "code", "loc"), [
    pytest.param(lambda s: s.model_copy(update={"events": ()}), "too_short", ("events",),
                 id="empty-timeline-via-model-copy"),
    pytest.param(lambda s: _nested_payload(s, {"reading": float("nan")}), INVALID_JSON_VALUE,
                 ("events", 0, "evidence_input", "payload"), id="non-finite-nested-payload"),
    pytest.param(lambda s: ScenarioDefinition.model_construct(**{**dict(s), "events": ()}),
                 "too_short", ("events",), id="empty-timeline-via-model-construct"),
])
def test_dump_never_emits_an_artifact_the_reader_rejects(
    change: Callable[[ScenarioDefinition], ScenarioDefinition], code: str,
    loc: tuple[str | int, ...],
) -> None:
    with pytest.raises(ScenarioValidationError) as caught:
        dump_scenario(_bypassed(change))
    assert (code, loc) in [(v.code, v.loc) for v in caught.value.violations]


def test_dump_needs_a_scenario_instance() -> None:
    with pytest.raises(TypeError):
        dump_scenario(valid_doc())  # a plain document, not a validated instance


def test_scenario_reader_and_writer_reject_the_removed_format_field() -> None:
    doc = valid_doc() | {"schema_version": "unexpected_format"}
    assert rejection(doc) == [("extra_forbidden", ("schema_version",))]
    scenario = _bypassed(lambda s: s.model_copy(update={"schema_version": "unexpected_format"}))
    with pytest.raises(ScenarioValidationError) as caught:
        dump_scenario(scenario)
    assert [(violation.code, violation.loc) for violation in caught.value.violations] == [
        ("extra_forbidden", ("schema_version",))
    ]


def test_dump_of_a_self_containing_payload_is_a_structured_rejection() -> None:
    cyclic: dict[str, object] = {}
    cyclic["self"] = cyclic
    with pytest.raises(ScenarioValidationError) as caught:
        dump_scenario(_bypassed(lambda s: _nested_payload(s, cyclic)))
    assert [v.code for v in caught.value.violations] == [INVALID_JSON_VALUE]


def test_input_dicts_are_not_aliased_by_the_model() -> None:
    doc = valid_doc()
    payload = doc["events"][1]["evidence_input"]["payload"]
    scenario = parse_scenario(doc)
    payload["text"] = "changed after validation"
    assert scenario.events[1].evidence_input.payload["text"] == "test-report"


def test_too_deep_python_payload_is_a_structured_rejection() -> None:
    doc = valid_doc()
    deep: object = "leaf"
    for _ in range(200):
        deep = [deep]
    doc["events"][1]["evidence_input"]["payload"] = {"deep": deep}
    assert rejection(doc) == [(INVALID_JSON_VALUE, ("events", 1, "evidence_input", "payload"))]


def test_validated_scenarios_can_be_copied_and_pickled() -> None:
    # Regression: read-only payloads built on MappingProxyType made deepcopy and
    # dataclasses.asdict fail with "cannot pickle 'mappingproxy' object".
    scenario = parse_scenario(valid_doc())
    for duplicate in (
        copy.copy(scenario),
        copy.deepcopy(scenario),
        scenario.model_copy(deep=True),
        pickle.loads(pickle.dumps(scenario)),
    ):
        assert duplicate == scenario
        assert dump_scenario(duplicate) == valid_doc()
        with pytest.raises(TypeError):
            duplicate.events[0].evidence_input.payload["injected"] = "x"


def test_read_only_payload_can_be_read_and_copied() -> None:
    payload = parse_scenario(valid_doc()).events[0].evidence_input.payload
    assert len(payload) == 1 and dict(payload) == {"reading": "test-value"}
    assert copy.copy(payload) is payload and copy.deepcopy(payload) is payload
    assert repr(payload) == "ReadOnlyJsonObject({'reading': 'test-value'})"
    with pytest.raises(TypeError):
        hash(payload)  # mappings compare by content, so they are unhashable


def _payload_with_arrays(levels: int) -> dict[str, object]:
    deep: object = 0
    for _ in range(levels):
        deep = [deep]
    return {"deep": deep}


# Regression: the model checked payload depth from 1, the loader the whole document,
# so a scenario could validate and dump yet fail to load. The payload object sits at
# document level 5, leaving 59 nested arrays below it within the limit of 64.
DEEPEST_PAYLOAD_ARRAYS = MAX_JSON_DEPTH - EVIDENCE_OBJECT_DOCUMENT_DEPTH


@pytest.mark.parametrize("field", ["payload", "quality"])
def test_deepest_valid_evidence_object_round_trips(field: str) -> None:
    doc = valid_doc()
    doc["events"][1]["evidence_input"][field] = _payload_with_arrays(DEEPEST_PAYLOAD_ARRAYS)
    scenario = parse_scenario(doc)
    restored = load_scenario_json(json.dumps(dump_scenario(scenario)))
    assert restored == scenario


@pytest.mark.parametrize("field", ["payload", "quality"])
def test_evidence_object_too_deep_for_the_document_is_rejected_at_validation(field: str) -> None:
    doc = valid_doc()
    doc["events"][1]["evidence_input"][field] = _payload_with_arrays(DEEPEST_PAYLOAD_ARRAYS + 1)
    assert rejection(doc) == [(INVALID_JSON_VALUE, ("events", 1, "evidence_input", field))]
    with pytest.raises(InvalidJsonError) as caught:
        load_scenario_json(json.dumps(doc))
    assert caught.value.code == JSON_TOO_DEEP  # both paths reject the same document
