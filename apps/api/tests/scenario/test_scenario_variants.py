"""Check the six report conditions and the rules each one uses."""

import copy
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from incident_platform.contracts.envelope import EnvelopeError, EnvelopeErrorCode
from incident_platform.contracts.errors import DUPLICATE_SET_ELEMENT
from incident_platform.contracts.strict_json import (
    DUPLICATE_JSON_KEY,
    MAX_JSON_DEPTH,
    InvalidJsonError,
)
from incident_platform.scenario.loader import (
    ScenarioValidationError,
    dump_scenario,
    load_scenario_base_json,
    load_scenario_json,
    parse_scenario,
    parse_scenario_base,
)
from incident_platform.scenario.model import (
    BASE_REPORTS,
    EVIDENCE_OBJECT_DOCUMENT_DEPTH,
    EvidenceVariant,
)
from incident_platform.scenario.variants import (
    EVIDENCE_VARIANTS,
    ExpectedEvidenceChanges,
    GeneratedVariant,
    ScenarioWithRepeatRule,
    generate_variant,
)

SAMPLE = Path(__file__).parents[1] / "test_data" / "scenario" / "fire_case_variant_inputs.json"
# Any: test helpers mutate arbitrary nested JSON test data.
Doc = dict[str, Any]


def base_doc() -> Doc:
    doc: Doc = json.loads(SAMPLE.read_text(encoding="utf-8"))
    return doc


@pytest.fixture(scope="module")
def base() -> ScenarioWithRepeatRule:
    return load_scenario_base_json(SAMPLE.read_text(encoding="utf-8"))


def generated(base: ScenarioWithRepeatRule, condition: EvidenceVariant) -> GeneratedVariant:
    return generate_variant(base, condition)


def timeline(variant: GeneratedVariant) -> list[tuple[str, int, str]]:
    return [
        (e.event_id, e.received_offset_ms, e.evidence_input.evidence_id)
        for e in variant.instance.events
    ]


# --- the six conditions ------------------------------------------------------------


def test_exactly_the_six_sdp_conditions() -> None:
    assert EVIDENCE_VARIANTS == (
        BASE_REPORTS, "missing", "delayed", "duplicate", "conflicting", "stale_irrelevant"
    )


@pytest.mark.parametrize("condition", EVIDENCE_VARIANTS)
def test_every_instance_is_a_valid_scenario_sharing_base_identity(
    base: ScenarioWithRepeatRule, condition: EvidenceVariant
) -> None:
    instance = generated(base, condition).instance
    assert parse_scenario(dump_scenario(instance)) == instance
    assert instance.scenario_instance_id == f"test-fire-base.{condition}"
    assert instance.evidence_variant == condition
    assert (instance.scenario_id, instance.scenario_input_id) == ("test-fire-base", "sample-fire-timeline")
    assert (instance.split, instance.difficulty, instance.incident_families) == (
        base.split, base.difficulty, base.incident_families
    )
    assert [e.sequence for e in instance.events] == list(range(1, len(instance.events) + 1))


@pytest.mark.parametrize("condition", EVIDENCE_VARIANTS)
def test_same_scenario_and_condition_give_same_instance(base: ScenarioWithRepeatRule, condition: EvidenceVariant) -> None:
    again = load_scenario_base_json(SAMPLE.read_text(encoding="utf-8"))
    first, second = generated(base, condition), generated(again, condition)
    assert dump_scenario(first.instance) == dump_scenario(second.instance)
    assert first.expected_changes == second.expected_changes


@pytest.mark.parametrize("condition", EVIDENCE_VARIANTS)
def test_evidence_content_and_processing_steps_are_copied_not_invented(
    base: ScenarioWithRepeatRule, condition: EvidenceVariant
) -> None:
    authored = {e.evidence_input.evidence_id: e.evidence_input for e in base.events}
    authored |= {e.evidence_id: e for e in base.reserve_evidence}
    for event in generated(base, condition).instance.events:
        source = authored[event.evidence_input.evidence_id]
        assert event.evidence_input.identity_content() == source.identity_content()


@pytest.mark.parametrize("condition", EVIDENCE_VARIANTS)
def test_generated_scenario_excludes_answer_labels(base: ScenarioWithRepeatRule, condition: EvidenceVariant) -> None:
    text = json.dumps(dump_scenario(generated(base, condition).instance))
    for label in ("conflicts_with", "flag", "leave_out", "redeliver", "reserve", "stale\"", "delay_ms"):
        assert label not in text


def test_clean_is_the_authored_timeline(base: ScenarioWithRepeatRule) -> None:
    variant = generated(base, BASE_REPORTS)
    assert variant.instance.events == base.events
    assert variant.expected_changes == ExpectedEvidenceChanges(BASE_REPORTS)


def test_missing_condition_removes_reports_without_adding_any(base: ScenarioWithRepeatRule) -> None:
    variant = generated(base, "missing")
    assert timeline(variant) == [
        ("deliver_smoke_report", 500, "smoke_sensor_report"),
        ("deliver_staff_report", 60000, "staff_report"),
    ]
    assert variant.expected_changes == ExpectedEvidenceChanges("missing", missing_evidence_ids=("high_heat_report",))


def test_delayed_moves_reception_only_and_reorders(base: ScenarioWithRepeatRule) -> None:
    variant = generated(base, "delayed")
    assert timeline(variant) == [
        ("deliver_heat_report", 1500, "high_heat_report"),
        ("deliver_staff_report", 60000, "staff_report"),
        ("deliver_smoke_report", 90500, "smoke_sensor_report"),
    ]
    smoke = variant.instance.events[2].evidence_input
    assert smoke.observed_offset_ms == 0
    assert variant.expected_changes == ExpectedEvidenceChanges("delayed", delayed_evidence=(("smoke_sensor_report", 90000),))


def test_duplicate_redelivers_same_identity_after_original_on_ties(base: ScenarioWithRepeatRule) -> None:
    variant = generated(base, "duplicate")
    assert timeline(variant) == [
        ("deliver_smoke_report", 500, "smoke_sensor_report"),
        ("deliver_smoke_report.repeat_1", 500, "smoke_sensor_report"),
        ("deliver_heat_report", 1500, "high_heat_report"),
        ("deliver_smoke_report.repeat_2", 30500, "smoke_sensor_report"),
        ("deliver_staff_report", 60000, "staff_report"),
    ]
    events = variant.instance.events
    assert events[0].evidence_input == events[1].evidence_input == events[3].evidence_input
    assert variant.expected_changes == ExpectedEvidenceChanges(
        "duplicate",
        redelivery_events=(("deliver_smoke_report.repeat_1", "smoke_sensor_report"), ("deliver_smoke_report.repeat_2", "smoke_sensor_report")),
    )


def test_conflicting_keeps_both_claims_unresolved(base: ScenarioWithRepeatRule) -> None:
    variant = generated(base, "conflicting")
    assert timeline(variant) == [
        ("deliver_smoke_report", 500, "smoke_sensor_report"),
        ("deliver_heat_report", 1500, "high_heat_report"),
        ("deliver_normal_heat_report", 1500, "normal_heat_report"),
        ("deliver_staff_report", 60000, "staff_report"),
    ]
    assert variant.expected_changes == ExpectedEvidenceChanges(
        "conflicting", unresolved_conflicts=(("normal_heat_report", ("high_heat_report",)),)
    )


def test_old_and_unrelated_evidence_adds_flagged_reports(base: ScenarioWithRepeatRule) -> None:
    variant = generated(base, "stale_irrelevant")
    assert timeline(variant) == [
        ("deliver_smoke_report", 500, "smoke_sensor_report"),
        ("deliver_earlier_alarm", 700, "earlier_smoke_alarm"),
        ("deliver_heat_report", 1500, "high_heat_report"),
        ("deliver_other_room_alarm", 2500, "other_room_alarm"),
        ("deliver_staff_report", 60000, "staff_report"),
    ]
    assert variant.instance.events[1].evidence_input.observed_offset_ms == -3_600_000
    assert variant.expected_changes == ExpectedEvidenceChanges(
        "stale_irrelevant",
        flagged_evidence=(("earlier_smoke_alarm", "stale"), ("other_room_alarm", "irrelevant")),
    )


# --- base rejections -----------------------------------------------------------------


def _at(doc: Doc, path: tuple[str | int, ...]) -> Any:
    target: Any = doc
    for key in path:
        target = target[key]
    return target


def _set(path: tuple[str | int, ...], value: object) -> Callable[[Doc], None]:
    def mutate(doc: Doc) -> None:
        _at(doc, path[:-1])[path[-1]] = copy.deepcopy(value)

    return mutate


def _drop(path: tuple[str | int, ...]) -> Callable[[Doc], None]:
    def mutate(doc: Doc) -> None:
        del _at(doc, path[:-1])[path[-1]]

    return mutate


def _append_reserve(evidence_id: str) -> Callable[[Doc], None]:
    def mutate(doc: Doc) -> None:
        extra = copy.deepcopy(doc["reserve_evidence"][0])
        extra["evidence_id"] = evidence_id
        doc["reserve_evidence"].append(extra)

    return mutate


def _redeliver_in_clean(doc: Doc) -> None:
    again = copy.deepcopy(doc["events"][0])
    again.update(event_id="repeat_smoke_report", sequence=4, received_offset_ms=60000)
    doc["events"].append(again)


def _redeliver_changed_in_clean(doc: Doc) -> None:
    _redeliver_in_clean(doc)
    doc["events"][3]["evidence_input"]["payload"] = {"reading": "changed"}


V = ("variants",)
CONFLICT = (*V, "conflicting", "inject", 0)
STALE = (*V, "stale_irrelevant", "inject")

CASES: list[tuple[str, Callable[[Doc], None], list[tuple[str, tuple[str | int, ...]]]]] = [
    ("condition-missing", _drop((*V, "stale_irrelevant")),
     [("missing", (*V, "stale_irrelevant"))]),
    ("split-condition-name", _set((*V, "irrelevant"), {}), [("extra_forbidden", (*V, "irrelevant"))]),
    ("clean-has-operation", _set((*V, BASE_REPORTS, "leave_out"), ["high_heat_report"]),
     [("extra_forbidden", (*V, BASE_REPORTS, "leave_out"))]),
    ("clean-redelivery", _redeliver_in_clean,
     [("CLEAN_REDELIVERY", ("events", 3, "evidence_input", "evidence_id"))]),
    ("reserve-shadows-timeline", _append_reserve("smoke_sensor_report"),
     [("RESERVE_SHADOWS_TIMELINE", ("reserve_evidence", 3, "evidence_id"))]),
    ("reserve-duplicate", _append_reserve("normal_heat_report"),
     [("DUPLICATE_RESERVE_EVIDENCE", ("reserve_evidence", 3, "evidence_id"))]),
    ("reserve-unused", _append_reserve("unused_spare_report"),
     [("UNUSED_RESERVE_EVIDENCE", ("reserve_evidence", 3))]),
    ("unknown_evidence", _set((*V, "missing", "leave_out"), ["report_not_in_case"]),
     [("UNKNOWN_EVIDENCE_REF", (*V, "missing", "leave_out", 0))]),
    ("spare_evidence", _set((*V, "missing", "leave_out"), ["normal_heat_report"]),
     [("UNKNOWN_EVIDENCE_REF", (*V, "missing", "leave_out", 0))]),
    ("empty_evidence_list", _set((*V, "missing", "leave_out"), []), [("too_short", (*V, "missing", "leave_out"))]),
    ("repeated_evidence_id", _set((*V, "missing", "leave_out"), ["high_heat_report", "high_heat_report"]),
     [(DUPLICATE_SET_ELEMENT, (*V, "missing", "leave_out"))]),
    ("all_evidence_removed", _set((*V, "missing", "leave_out"), ["smoke_sensor_report", "high_heat_report", "staff_report"]),
     [("too_short", (*V, "missing", "generated", "events"))]),
    ("delay-unknown", _set((*V, "delayed", "delay", 0, "evidence_id"), "report_not_in_case"),
     [("UNKNOWN_EVIDENCE_REF", (*V, "delayed", "delay", 0, "evidence_id"))]),
    ("delay-zero", _set((*V, "delayed", "delay", 0, "delay_ms"), 0),
     [("greater_than_equal", (*V, "delayed", "delay", 0, "delay_ms")),
      ("too_short", (*V, "delayed", "delay"))]),
    ("delay-twice", _set((*V, "delayed", "delay"), [
        {"evidence_id": "high_heat_report", "delay_ms": 1}, {"evidence_id": "high_heat_report", "delay_ms": 2}]),
     [("DUPLICATE_RULE_TARGET", (*V, "delayed", "delay", 1, "evidence_id"))]),
    ("delay-overflows", _set((*V, "delayed", "delay", 0, "delay_ms"), 2**53 - 1),
     [("less_than_equal", (*V, "delayed", "generated", "events", 2, "received_offset_ms"))]),
    ("redeliver-reserve", _set((*V, "duplicate", "redeliver", 0, "evidence_id"), "earlier_smoke_alarm"),
     [("UNKNOWN_EVIDENCE_REF", (*V, "duplicate", "redeliver", 0, "evidence_id"))]),
    ("redeliver-negative", _set((*V, "duplicate", "redeliver", 0, "after_ms"), -1),
     [("greater_than_equal", (*V, "duplicate", "redeliver", 0, "after_ms"))]),
    ("authored-id-uses-reserved-suffix", _set(("events", 2, "event_id"), "deliver_smoke_report.repeat_2"),
     [("RESERVED_ID_SUFFIX", ("events", 2, "event_id"))]),
    ("injected-id-uses-reserved-suffix", _set((*CONFLICT, "event_id"), "deliver_normal_heat_report.repeat_1"),
     [("RESERVED_ID_SUFFIX", (*CONFLICT, "event_id"))]),
    ("inject-timeline-evidence", _set((*CONFLICT, "evidence_id"), "smoke_sensor_report"),
     [("UNKNOWN_EVIDENCE_REF", (*CONFLICT, "evidence_id")),
      ("UNUSED_RESERVE_EVIDENCE", ("reserve_evidence", 0))]),
    ("inject-twice", _set((*STALE, 1, "evidence_id"), "earlier_smoke_alarm"),
     [("DUPLICATE_RULE_TARGET", (*STALE, 1, "evidence_id")),
      ("UNUSED_RESERVE_EVIDENCE", ("reserve_evidence", 2))]),
    ("conflict-with-self", _set((*CONFLICT, "conflicts_with"), ["normal_heat_report"]),
     [("SELF_CONFLICT", (*CONFLICT, "conflicts_with", 0))]),
    ("conflict-with-absent", _set((*CONFLICT, "conflicts_with"), ["earlier_smoke_alarm"]),
     [("UNKNOWN_EVIDENCE_REF", (*CONFLICT, "conflicts_with", 0))]),
    ("conflict-with-nothing", _set((*CONFLICT, "conflicts_with"), []),
     [("too_short", (*CONFLICT, "conflicts_with")),
      ("too_short", (*V, "conflicting", "inject"))]),
    ("inject-before-observed", _set((*CONFLICT, "received_offset_ms"), 1000),
     [("OBSERVED_AFTER_RECEIVED",
       (*V, "conflicting", "generated", "events", 1, "evidence_input", "observed_offset_ms"))]),
    ("inject-event-id-collides", _set((*CONFLICT, "event_id"), "deliver_heat_report"),
     [("DUPLICATE_EVENT_ID", (*V, "conflicting", "generated", "events", 2, "event_id"))]),
    ("unknown-flag", _set((*STALE, 0, "flag"), "outdated"),
     [("literal_error", (*STALE, 0, "flag"))]),
    ("no-stale-or-irrelevant", _set((*STALE,), []), [("too_short", STALE)]),
    ("base-out-of-order", _set(("events", 0, "received_offset_ms"), 1600),
     [("EVENTS_OUT_OF_ORDER", ("events", 1, "received_offset_ms"))]),
    ("base-sequence-gap", _set(("events", 2, "sequence"), 7),
     [("SEQUENCE_NOT_CONTIGUOUS", ("events", 2, "sequence"))]),
    ("base-duplicate-event-id", _set(("events", 2, "event_id"), "deliver_smoke_report"),
     [("DUPLICATE_EVENT_ID", ("events", 2, "event_id"))]),
    ("base-observed-after-received",
     _set(("events", 0, "evidence_input", "observed_offset_ms"), 501),
     [("OBSERVED_AFTER_RECEIVED", ("events", 0, "evidence_input", "observed_offset_ms"))]),
    ("clean-reuses-id-with-new-content", _redeliver_changed_in_clean,
     [("EVIDENCE_ID_CONFLICT", ("events", 3, "evidence_input"))]),
    ("inject-event-ids-collide-within-rule", _set((*STALE, 1, "event_id"), "deliver_earlier_alarm"),
     [("DUPLICATE_EVENT_ID", (*V, "stale_irrelevant", "generated", "events", 3, "event_id"))]),
]


@pytest.mark.parametrize(
    ("mutate", "expected"), [pytest.param(m, e, id=name) for name, m, e in CASES]
)
def test_rejects_base(
    mutate: Callable[[Doc], None], expected: list[tuple[str, tuple[str | int, ...]]]
) -> None:
    doc = base_doc()
    mutate(doc)
    with pytest.raises(ScenarioValidationError) as caught:
        parse_scenario_base(doc)
    assert caught.value.schema_id == "scenario_base"
    assert [(v.code, v.loc) for v in caught.value.violations] == expected


LONGEST_CONDITION = max(EVIDENCE_VARIANTS, key=len)  # "stale_irrelevant"


@pytest.mark.parametrize(
    ("length", "expected"),
    [
        pytest.param(128 - len(LONGEST_CONDITION) - 1, [], id="longest-instance-id-fits"),
        pytest.param(128 - len(LONGEST_CONDITION), [("GENERATED_ID_TOO_LONG", ("scenario_id",))],
                     id="one-character-too-long"),
        pytest.param(128, [("GENERATED_ID_TOO_LONG", ("scenario_id",))],
                     id="id_does_not_match_generated_case"),
    ],
)
def test_scenario_id_must_leave_room_for_instance_ids(
    length: int, expected: list[tuple[str, tuple[str | int, ...]]]
) -> None:
    doc = base_doc()
    doc["scenario_id"] = "s" * length
    if not expected:
        base = parse_scenario_base(doc)
        ids = [generate_variant(base, c).instance.scenario_instance_id for c in EVIDENCE_VARIANTS]
        assert max(len(i) for i in ids) == 128
        assert len(set(ids)) == 6
        return
    with pytest.raises(ScenarioValidationError) as caught:
        parse_scenario_base(doc)
    assert [(v.code, v.loc) for v in caught.value.violations] == expected


@pytest.mark.parametrize(
    ("redeliveries", "length", "fits"),
    [
        pytest.param(2, 128 - len(".repeat_2"), True, id="second_repeat_fits"),
        pytest.param(2, 128 - len(".repeat_2") + 1, False, id="second_repeat_is_too_long"),
        pytest.param(10, 128 - len(".repeat_10"), True, id="tenth_repeat_fits"),
        pytest.param(10, 128 - len(".repeat_9"), False, id="tenth_repeat_needs_one_more_character"),
    ],
)
def test_redelivered_event_id_must_leave_room_for_its_suffix(
    redeliveries: int, length: int, fits: bool
) -> None:
    doc = base_doc()
    doc["events"][0]["event_id"] = "e" * length
    doc["variants"]["duplicate"] = {"redeliver": [
        {"evidence_id": "smoke_sensor_report", "after_ms": n} for n in range(redeliveries)
    ]}
    if fits:
        events = generate_variant(parse_scenario_base(doc), "duplicate").instance.events
        ids = [e.event_id for e in events]
        assert len(ids) == len(set(ids))
        assert max(len(i) for i in ids) <= 128
        assert ids[1] == "e" * length + ".repeat_1"
        return
    with pytest.raises(ScenarioValidationError) as caught:
        parse_scenario_base(doc)
    assert [(v.code, v.loc) for v in caught.value.violations] == [
        ("GENERATED_ID_TOO_LONG", ("events", 0, "event_id"))
    ]


def test_long_event_id_is_fine_when_never_redelivered() -> None:
    doc = base_doc()
    doc["events"][1]["event_id"] = "e" * 128  # high_heat_report is not re-delivered
    parse_scenario_base(doc)


@pytest.mark.parametrize("event_id", ["report.repeat", "report.repeat_extra", "report.repeat_1_extra", "repeat_1", "report_repeat_1"])
def test_only_the_exact_redelivery_suffix_is_reserved(event_id: str) -> None:
    doc = base_doc()
    doc["events"][1]["event_id"] = event_id
    parse_scenario_base(doc)


def test_base_reader_rejects_another_schema_envelope() -> None:
    doc = base_doc()
    doc["schema_id"] = "scenario_definition"
    with pytest.raises(EnvelopeError) as caught:
        parse_scenario_base(doc)
    assert caught.value.code is EnvelopeErrorCode.UNKNOWN_SCHEMA_ID


def test_case_reader_rejects_an_old_format_field() -> None:
    doc = base_doc()
    doc["schema_version"] = "unexpected_format"
    with pytest.raises(ScenarioValidationError) as caught:
        parse_scenario_base(doc)
    assert any(v.code == "extra_forbidden" and v.loc == ("schema_version",) for v in caught.value.violations)


def test_condition_written_twice_is_rejected_not_overwritten() -> None:
    raw = SAMPLE.read_text(encoding="utf-8").replace(
        '"missing": {"leave_out": ["high_heat_report"]},',
        '"missing": {"leave_out": ["high_heat_report"]}, "missing": {"leave_out": ["staff_report"]},',
    )
    with pytest.raises(InvalidJsonError) as caught:
        load_scenario_base_json(raw)
    assert caught.value.code == DUPLICATE_JSON_KEY


def test_base_key_order_does_not_matter(base: ScenarioWithRepeatRule) -> None:
    doc = base_doc()
    reordered = {key: doc[key] for key in reversed(list(doc))}
    reordered["variants"] = {k: doc["variants"][k] for k in reversed(list(doc["variants"]))}
    assert parse_scenario_base(reordered) == base


def test_base_is_immutable(base: ScenarioWithRepeatRule) -> None:
    with pytest.raises(ValidationError):
        base.split = "evaluation"


@pytest.mark.parametrize("condition", EVIDENCE_VARIANTS)
def test_absent_quality_stays_absent_in_every_instance(
    base: ScenarioWithRepeatRule, condition: EvidenceVariant
) -> None:
    for event in dump_scenario(generated(base, condition).instance)["events"]:
        evidence = event["evidence_input"]
        assert ("quality" in evidence) == (evidence["evidence_id"] == "smoke_sensor_report")


# --- ordering and rule edge cases ----------------------------------------------------


def with_rule(condition: str, rule: Doc, mutate: Callable[[Doc], None] | None = None) -> Doc:
    doc = base_doc()
    doc["variants"][condition] = rule
    if mutate is not None:
        mutate(doc)
    return doc


def test_delayed_evidence_tied_with_later_event_keeps_clean_sequence() -> None:
    doc = with_rule("delayed", {"delay": [{"evidence_id": "smoke_sensor_report", "delay_ms": 59500}]})
    variant = generate_variant(parse_scenario_base(doc), "delayed")
    assert timeline(variant) == [
        ("deliver_heat_report", 1500, "high_heat_report"),
        ("deliver_smoke_report", 60000, "smoke_sensor_report"),
        ("deliver_staff_report", 60000, "staff_report"),
    ]


def test_several_delays_can_cross_each_other() -> None:
    doc = with_rule("delayed", {"delay": [
        {"evidence_id": "smoke_sensor_report", "delay_ms": 2000},
        {"evidence_id": "high_heat_report", "delay_ms": 500},
    ]})
    variant = generate_variant(parse_scenario_base(doc), "delayed")
    assert timeline(variant) == [
        ("deliver_heat_report", 2000, "high_heat_report"),
        ("deliver_smoke_report", 2500, "smoke_sensor_report"),
        ("deliver_staff_report", 60000, "staff_report"),
    ]
    assert variant.expected_changes.delayed_evidence == (("smoke_sensor_report", 2000), ("high_heat_report", 500))


def test_redelivery_numbers_follow_arrival_not_rule_order() -> None:
    doc = with_rule("duplicate", {"redeliver": [
        {"evidence_id": "smoke_sensor_report", "after_ms": 30000},
        {"evidence_id": "high_heat_report", "after_ms": 0},
        {"evidence_id": "smoke_sensor_report", "after_ms": 0},
    ]})
    variant = generate_variant(parse_scenario_base(doc), "duplicate")
    assert timeline(variant) == [
        ("deliver_smoke_report", 500, "smoke_sensor_report"),
        ("deliver_smoke_report.repeat_1", 500, "smoke_sensor_report"),
        ("deliver_heat_report", 1500, "high_heat_report"),
        ("deliver_heat_report.repeat_1", 1500, "high_heat_report"),
        ("deliver_smoke_report.repeat_2", 30500, "smoke_sensor_report"),
        ("deliver_staff_report", 60000, "staff_report"),
    ]
    assert variant.expected_changes.redelivery_events == (
        ("deliver_heat_report.repeat_1", "high_heat_report"),
        ("deliver_smoke_report.repeat_1", "smoke_sensor_report"),
        ("deliver_smoke_report.repeat_2", "smoke_sensor_report"),
    )


def _second_heat_normal(doc: Doc) -> None:
    extra = copy.deepcopy(doc["reserve_evidence"][0])
    extra.update(evidence_id="second_sensor_normal_heat", source_id="sensor-heat-c")
    doc["reserve_evidence"].append(extra)


def test_conflict_may_be_between_two_injected_claims() -> None:
    doc = with_rule("conflicting", {"inject": [
        {"event_id": "deliver_normal_heat_report", "evidence_id": "normal_heat_report", "received_offset_ms": 1500,
         "conflicts_with": ["high_heat_report"]},
        {"event_id": "deliver_second_normal_heat_report", "evidence_id": "second_sensor_normal_heat", "received_offset_ms": 1600,
         "conflicts_with": ["normal_heat_report"]},
    ]}, _second_heat_normal)
    variant = generate_variant(parse_scenario_base(doc), "conflicting")
    assert [event_id for event_id, _, _ in timeline(variant)] == [
        "deliver_smoke_report", "deliver_heat_report", "deliver_normal_heat_report", "deliver_second_normal_heat_report", "deliver_staff_report"
    ]
    assert variant.expected_changes.unresolved_conflicts == (
        ("normal_heat_report", ("high_heat_report",)),
        ("second_sensor_normal_heat", ("normal_heat_report",)),
    )


def test_reserve_evidence_may_serve_two_conditions() -> None:
    doc = base_doc()
    doc["variants"]["conflicting"]["inject"].append(
        {"event_id": "deliver_second_normal_heat_report", "evidence_id": "earlier_smoke_alarm", "received_offset_ms": 700,
         "conflicts_with": ["smoke_sensor_report"]}
    )
    base = parse_scenario_base(doc)
    conflicting = generate_variant(base, "conflicting").instance
    stale = generate_variant(base, "stale_irrelevant").instance
    assert conflicting.events[1].evidence_input == stale.events[1].evidence_input


@pytest.mark.parametrize("where", ["timeline", "reserve"])
def test_instances_with_the_deepest_valid_payload_reload(where: str) -> None:
    # A reserve payload sits one level shallower in the base than in the generated
    # instance, so the model checks evidence objects at their instance level.
    deep: object = 0
    for _ in range(MAX_JSON_DEPTH - EVIDENCE_OBJECT_DOCUMENT_DEPTH):
        deep = [deep]
    doc = base_doc()
    target = doc["events"][1]["evidence_input"] if where == "timeline" else doc["reserve_evidence"][0]
    target["payload"] = {"deep": deep}
    base = parse_scenario_base(doc)
    for condition in EVIDENCE_VARIANTS:
        instance = generate_variant(base, condition).instance
        assert load_scenario_json(json.dumps(dump_scenario(instance))) == instance
