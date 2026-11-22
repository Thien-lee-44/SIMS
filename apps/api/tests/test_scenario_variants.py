"""Contract tests for `scenario_base@1.0.0` and the six evidence conditions (#31, S1)."""

import copy
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from incident_platform.contracts.envelope import EnvelopeError, EnvelopeErrorCode
from incident_platform.contracts.strict_json import MAX_JSON_DEPTH, InvalidJsonError
from incident_platform.scenario.loader import (
    ScenarioValidationError,
    dump_scenario,
    load_scenario_base_json,
    load_scenario_json,
    parse_scenario,
    parse_scenario_base,
)
from incident_platform.scenario.model import EVIDENCE_OBJECT_DOCUMENT_DEPTH, EvidenceVariant
from incident_platform.scenario.variants import (
    EVIDENCE_VARIANTS,
    GeneratedVariant,
    ScenarioBase,
    VariantOracle,
    generate_variant,
)

FIXTURE = Path(__file__).parent / "fixtures" / "scenario" / "base_minimal.json"
# Any: test helpers mutate arbitrary nested JSON fixture structures.
Doc = dict[str, Any]


def base_doc() -> Doc:
    doc: Doc = json.loads(FIXTURE.read_text(encoding="utf-8"))
    return doc


@pytest.fixture(scope="module")
def base() -> ScenarioBase:
    return load_scenario_base_json(FIXTURE.read_text(encoding="utf-8"))


def generated(base: ScenarioBase, condition: EvidenceVariant) -> GeneratedVariant:
    return generate_variant(base, condition)


def timeline(variant: GeneratedVariant) -> list[tuple[str, int, str]]:
    return [
        (e.event_id, e.received_offset_ms, e.evidence_input.evidence_id)
        for e in variant.instance.events
    ]


# --- the six conditions ------------------------------------------------------------


def test_exactly_the_six_sdp_conditions() -> None:
    assert EVIDENCE_VARIANTS == (
        "clean", "missing", "delayed", "duplicate", "conflicting", "stale_irrelevant"
    )


@pytest.mark.parametrize("condition", EVIDENCE_VARIANTS)
def test_every_instance_is_a_valid_scenario_sharing_base_identity(
    base: ScenarioBase, condition: EvidenceVariant
) -> None:
    instance = generated(base, condition).instance
    assert parse_scenario(dump_scenario(instance)) == instance
    assert instance.scenario_instance_id == f"test-fire-base.{condition}"
    assert instance.evidence_variant == condition
    assert (instance.scenario_id, instance.scenario_version) == ("test-fire-base", "test-r1")
    assert (instance.split, instance.difficulty, instance.incident_families) == (
        base.split, base.difficulty, base.incident_families
    )
    assert [e.sequence for e in instance.events] == list(range(1, len(instance.events) + 1))


@pytest.mark.parametrize("condition", EVIDENCE_VARIANTS)
def test_generation_is_deterministic(base: ScenarioBase, condition: EvidenceVariant) -> None:
    again = load_scenario_base_json(FIXTURE.read_text(encoding="utf-8"))
    first, second = generated(base, condition), generated(again, condition)
    assert dump_scenario(first.instance) == dump_scenario(second.instance)
    assert first.oracle == second.oracle


@pytest.mark.parametrize("condition", EVIDENCE_VARIANTS)
def test_evidence_content_and_provenance_are_copied_not_invented(
    base: ScenarioBase, condition: EvidenceVariant
) -> None:
    authored = {e.evidence_input.evidence_id: e.evidence_input for e in base.events}
    authored |= {e.evidence_id: e for e in base.reserve_evidence}
    for event in generated(base, condition).instance.events:
        source = authored[event.evidence_input.evidence_id]
        assert event.evidence_input.identity_content() == source.identity_content()


@pytest.mark.parametrize("condition", EVIDENCE_VARIANTS)
def test_instances_carry_no_oracle_labels(base: ScenarioBase, condition: EvidenceVariant) -> None:
    text = json.dumps(dump_scenario(generated(base, condition).instance))
    for label in ("conflicts_with", "flag", "omit", "redeliver", "reserve", "stale\"", "delay_ms"):
        assert label not in text


def test_clean_is_the_authored_timeline(base: ScenarioBase) -> None:
    variant = generated(base, "clean")
    assert variant.instance.events == base.events
    assert variant.oracle == VariantOracle("clean")


def test_missing_omits_without_synthesizing(base: ScenarioBase) -> None:
    variant = generated(base, "missing")
    assert timeline(variant) == [
        ("evt-001", 500, "ev-smoke-01"),
        ("evt-003", 60000, "ev-report-01"),
    ]
    assert variant.oracle == VariantOracle("missing", omitted_evidence_ids=("ev-heat-01",))


def test_delayed_moves_reception_only_and_reorders(base: ScenarioBase) -> None:
    variant = generated(base, "delayed")
    assert timeline(variant) == [
        ("evt-002", 1500, "ev-heat-01"),
        ("evt-003", 60000, "ev-report-01"),
        ("evt-001", 90500, "ev-smoke-01"),
    ]
    smoke = variant.instance.events[2].evidence_input
    assert smoke.observed_offset_ms == 0
    assert variant.oracle == VariantOracle("delayed", delayed_evidence=(("ev-smoke-01", 90000),))


def test_duplicate_redelivers_same_identity_after_original_on_ties(base: ScenarioBase) -> None:
    variant = generated(base, "duplicate")
    assert timeline(variant) == [
        ("evt-001", 500, "ev-smoke-01"),
        ("evt-001.dup1", 500, "ev-smoke-01"),
        ("evt-002", 1500, "ev-heat-01"),
        ("evt-001.dup2", 30500, "ev-smoke-01"),
        ("evt-003", 60000, "ev-report-01"),
    ]
    events = variant.instance.events
    assert events[0].evidence_input == events[1].evidence_input == events[3].evidence_input
    assert variant.oracle == VariantOracle(
        "duplicate",
        redelivery_events=(("evt-001.dup1", "ev-smoke-01"), ("evt-001.dup2", "ev-smoke-01")),
    )


def test_conflicting_keeps_both_claims_unresolved(base: ScenarioBase) -> None:
    variant = generated(base, "conflicting")
    assert timeline(variant) == [
        ("evt-001", 500, "ev-smoke-01"),
        ("evt-002", 1500, "ev-heat-01"),
        ("evt-c01", 1500, "ev-heat-normal-01"),
        ("evt-003", 60000, "ev-report-01"),
    ]
    assert variant.oracle == VariantOracle(
        "conflicting", unresolved_conflicts=(("ev-heat-normal-01", ("ev-heat-01",)),)
    )


def test_stale_irrelevant_injects_flagged_reserve(base: ScenarioBase) -> None:
    variant = generated(base, "stale_irrelevant")
    assert timeline(variant) == [
        ("evt-001", 500, "ev-smoke-01"),
        ("evt-s01", 700, "ev-old-alarm-01"),
        ("evt-002", 1500, "ev-heat-01"),
        ("evt-s02", 2500, "ev-other-room-01"),
        ("evt-003", 60000, "ev-report-01"),
    ]
    assert variant.instance.events[1].evidence_input.observed_offset_ms == -3_600_000
    assert variant.oracle == VariantOracle(
        "stale_irrelevant",
        flagged_evidence=(("ev-old-alarm-01", "stale"), ("ev-other-room-01", "irrelevant")),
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
    again.update(event_id="evt-004", sequence=4, received_offset_ms=60000)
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
    ("clean-has-operation", _set((*V, "clean", "omit"), ["ev-heat-01"]),
     [("extra_forbidden", (*V, "clean", "omit"))]),
    ("clean-redelivery", _redeliver_in_clean,
     [("CLEAN_REDELIVERY", ("events", 3, "evidence_input", "evidence_id"))]),
    ("reserve-shadows-timeline", _append_reserve("ev-smoke-01"),
     [("RESERVE_SHADOWS_TIMELINE", ("reserve_evidence", 3, "evidence_id"))]),
    ("reserve-duplicate", _append_reserve("ev-heat-normal-01"),
     [("DUPLICATE_RESERVE_EVIDENCE", ("reserve_evidence", 3, "evidence_id"))]),
    ("reserve-unused", _append_reserve("ev-unused-01"),
     [("UNUSED_RESERVE_EVIDENCE", ("reserve_evidence", 3))]),
    ("omit-unknown", _set((*V, "missing", "omit"), ["ev-nope"]),
     [("UNKNOWN_EVIDENCE_REF", (*V, "missing", "omit", 0))]),
    ("omit-reserve", _set((*V, "missing", "omit"), ["ev-heat-normal-01"]),
     [("UNKNOWN_EVIDENCE_REF", (*V, "missing", "omit", 0))]),
    ("omit-empty", _set((*V, "missing", "omit"), []), [("too_short", (*V, "missing", "omit"))]),
    ("omit-twice", _set((*V, "missing", "omit"), ["ev-heat-01", "ev-heat-01"]),
     [("DUPLICATE_SET_ELEMENT", (*V, "missing", "omit"))]),
    ("omit-everything", _set((*V, "missing", "omit"), ["ev-smoke-01", "ev-heat-01", "ev-report-01"]),
     [("too_short", (*V, "missing", "generated", "events"))]),
    ("delay-unknown", _set((*V, "delayed", "delay", 0, "evidence_id"), "ev-nope"),
     [("UNKNOWN_EVIDENCE_REF", (*V, "delayed", "delay", 0, "evidence_id"))]),
    ("delay-zero", _set((*V, "delayed", "delay", 0, "delay_ms"), 0),
     [("greater_than_equal", (*V, "delayed", "delay", 0, "delay_ms")),
      ("too_short", (*V, "delayed", "delay"))]),
    ("delay-twice", _set((*V, "delayed", "delay"), [
        {"evidence_id": "ev-heat-01", "delay_ms": 1}, {"evidence_id": "ev-heat-01", "delay_ms": 2}]),
     [("DUPLICATE_RULE_TARGET", (*V, "delayed", "delay", 1, "evidence_id"))]),
    ("delay-overflows", _set((*V, "delayed", "delay", 0, "delay_ms"), 2**53 - 1),
     [("less_than_equal", (*V, "delayed", "generated", "events", 2, "received_offset_ms"))]),
    ("redeliver-reserve", _set((*V, "duplicate", "redeliver", 0, "evidence_id"), "ev-old-alarm-01"),
     [("UNKNOWN_EVIDENCE_REF", (*V, "duplicate", "redeliver", 0, "evidence_id"))]),
    ("redeliver-negative", _set((*V, "duplicate", "redeliver", 0, "after_ms"), -1),
     [("greater_than_equal", (*V, "duplicate", "redeliver", 0, "after_ms"))]),
    ("authored-id-uses-reserved-suffix", _set(("events", 2, "event_id"), "evt-001.dup2"),
     [("RESERVED_ID_SUFFIX", ("events", 2, "event_id"))]),
    ("injected-id-uses-reserved-suffix", _set((*CONFLICT, "event_id"), "evt-c01.dup1"),
     [("RESERVED_ID_SUFFIX", (*CONFLICT, "event_id"))]),
    ("inject-timeline-evidence", _set((*CONFLICT, "evidence_id"), "ev-smoke-01"),
     [("UNKNOWN_EVIDENCE_REF", (*CONFLICT, "evidence_id")),
      ("UNUSED_RESERVE_EVIDENCE", ("reserve_evidence", 0))]),
    ("inject-twice", _set((*STALE, 1, "evidence_id"), "ev-old-alarm-01"),
     [("DUPLICATE_RULE_TARGET", (*STALE, 1, "evidence_id")),
      ("UNUSED_RESERVE_EVIDENCE", ("reserve_evidence", 2))]),
    ("conflict-with-self", _set((*CONFLICT, "conflicts_with"), ["ev-heat-normal-01"]),
     [("SELF_CONFLICT", (*CONFLICT, "conflicts_with", 0))]),
    ("conflict-with-absent", _set((*CONFLICT, "conflicts_with"), ["ev-old-alarm-01"]),
     [("UNKNOWN_EVIDENCE_REF", (*CONFLICT, "conflicts_with", 0))]),
    ("conflict-with-nothing", _set((*CONFLICT, "conflicts_with"), []),
     [("too_short", (*CONFLICT, "conflicts_with")),
      ("too_short", (*V, "conflicting", "inject"))]),
    ("inject-before-observed", _set((*CONFLICT, "received_offset_ms"), 1000),
     [("OBSERVED_AFTER_RECEIVED",
       (*V, "conflicting", "generated", "events", 1, "evidence_input", "observed_offset_ms"))]),
    ("inject-event-id-collides", _set((*CONFLICT, "event_id"), "evt-002"),
     [("DUPLICATE_EVENT_ID", (*V, "conflicting", "generated", "events", 2, "event_id"))]),
    ("unknown-flag", _set((*STALE, 0, "flag"), "outdated"),
     [("literal_error", (*STALE, 0, "flag"))]),
    ("no-stale-or-irrelevant", _set((*STALE,), []), [("too_short", STALE)]),
    ("base-out-of-order", _set(("events", 0, "received_offset_ms"), 1600),
     [("EVENTS_OUT_OF_ORDER", ("events", 1, "received_offset_ms"))]),
    ("base-sequence-gap", _set(("events", 2, "sequence"), 7),
     [("SEQUENCE_NOT_CONTIGUOUS", ("events", 2, "sequence"))]),
    ("base-duplicate-event-id", _set(("events", 2, "event_id"), "evt-001"),
     [("DUPLICATE_EVENT_ID", ("events", 2, "event_id"))]),
    ("base-observed-after-received",
     _set(("events", 0, "evidence_input", "observed_offset_ms"), 501),
     [("OBSERVED_AFTER_RECEIVED", ("events", 0, "evidence_input", "observed_offset_ms"))]),
    ("clean-reuses-id-with-new-content", _redeliver_changed_in_clean,
     [("EVIDENCE_ID_CONFLICT", ("events", 3, "evidence_input"))]),
    ("inject-event-ids-collide-within-rule", _set((*STALE, 1, "event_id"), "evt-s01"),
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
        pytest.param(128 - len(LONGEST_CONDITION), [("DERIVED_ID_TOO_LONG", ("scenario_id",))],
                     id="one-character-too-long"),
        pytest.param(128, [("DERIVED_ID_TOO_LONG", ("scenario_id",))],
                     id="valid-stable-id-but-not-derivable"),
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
        pytest.param(2, 128 - len(".dup2"), True, id="dup2-fits"),
        pytest.param(2, 128 - len(".dup2") + 1, False, id="dup2-one-too-long"),
        pytest.param(10, 128 - len(".dup10"), True, id="dup10-fits"),
        pytest.param(10, 128 - len(".dup9"), False, id="dup10-needs-one-more-char"),
    ],
)
def test_redelivered_event_id_must_leave_room_for_its_suffix(
    redeliveries: int, length: int, fits: bool
) -> None:
    doc = base_doc()
    doc["events"][0]["event_id"] = "e" * length
    doc["variants"]["duplicate"] = {"redeliver": [
        {"evidence_id": "ev-smoke-01", "after_ms": n} for n in range(redeliveries)
    ]}
    if fits:
        events = generate_variant(parse_scenario_base(doc), "duplicate").instance.events
        ids = [e.event_id for e in events]
        assert len(ids) == len(set(ids))
        assert max(len(i) for i in ids) <= 128
        assert ids[1] == "e" * length + ".dup1"
        return
    with pytest.raises(ScenarioValidationError) as caught:
        parse_scenario_base(doc)
    assert [(v.code, v.loc) for v in caught.value.violations] == [
        ("DERIVED_ID_TOO_LONG", ("events", 0, "event_id"))
    ]


def test_long_event_id_is_fine_when_never_redelivered() -> None:
    doc = base_doc()
    doc["events"][1]["event_id"] = "e" * 128  # ev-heat-01 is not re-delivered
    parse_scenario_base(doc)


@pytest.mark.parametrize("event_id", ["evt.dup", "evt.dupx", "evt.dup1x", "dup1", "evt-dup1"])
def test_only_the_exact_redelivery_suffix_is_reserved(event_id: str) -> None:
    doc = base_doc()
    doc["events"][1]["event_id"] = event_id
    parse_scenario_base(doc)


def test_base_reader_checks_its_own_envelope() -> None:
    doc = base_doc()
    doc["schema_id"] = "scenario_definition"
    with pytest.raises(EnvelopeError) as caught:
        parse_scenario_base(doc)
    assert caught.value.code is EnvelopeErrorCode.UNKNOWN_SCHEMA_ID


def test_base_reader_rejects_unsupported_version() -> None:
    doc = base_doc()
    doc["schema_version"] = "1.1.0"
    with pytest.raises(EnvelopeError) as caught:
        parse_scenario_base(doc)
    assert caught.value.to_dict() == {
        "code": "UNSUPPORTED_SCHEMA_VERSION",
        "schema_id": "scenario_base",
        "received_schema_version": "1.1.0",
        "supported_schema_versions": ["1.0.0", "2.0.0"],
    }


def test_condition_written_twice_is_rejected_not_overwritten() -> None:
    raw = FIXTURE.read_text(encoding="utf-8").replace(
        '"missing": {"omit": ["ev-heat-01"]},',
        '"missing": {"omit": ["ev-heat-01"]}, "missing": {"omit": ["ev-report-01"]},',
    )
    with pytest.raises(InvalidJsonError) as caught:
        load_scenario_base_json(raw)
    assert caught.value.code == "DUPLICATE_JSON_KEY"


def test_base_key_order_does_not_matter(base: ScenarioBase) -> None:
    doc = base_doc()
    reordered = {key: doc[key] for key in reversed(list(doc))}
    reordered["variants"] = {k: doc["variants"][k] for k in reversed(list(doc["variants"]))}
    assert parse_scenario_base(reordered) == base


def test_base_is_immutable(base: ScenarioBase) -> None:
    with pytest.raises(ValidationError):
        base.split = "evaluation"


@pytest.mark.parametrize("condition", EVIDENCE_VARIANTS)
def test_absent_quality_stays_absent_in_every_instance(
    base: ScenarioBase, condition: EvidenceVariant
) -> None:
    for event in dump_scenario(generated(base, condition).instance)["events"]:
        evidence = event["evidence_input"]
        assert ("quality" in evidence) == (evidence["evidence_id"] == "ev-smoke-01")


# --- ordering and rule edge cases ----------------------------------------------------


def with_rule(condition: str, rule: Doc, mutate: Callable[[Doc], None] | None = None) -> Doc:
    doc = base_doc()
    doc["variants"][condition] = rule
    if mutate is not None:
        mutate(doc)
    return doc


def test_delayed_evidence_tied_with_later_event_keeps_clean_sequence() -> None:
    doc = with_rule("delayed", {"delay": [{"evidence_id": "ev-smoke-01", "delay_ms": 59500}]})
    variant = generate_variant(parse_scenario_base(doc), "delayed")
    assert timeline(variant) == [
        ("evt-002", 1500, "ev-heat-01"),
        ("evt-001", 60000, "ev-smoke-01"),
        ("evt-003", 60000, "ev-report-01"),
    ]


def test_several_delays_can_cross_each_other() -> None:
    doc = with_rule("delayed", {"delay": [
        {"evidence_id": "ev-smoke-01", "delay_ms": 2000},
        {"evidence_id": "ev-heat-01", "delay_ms": 500},
    ]})
    variant = generate_variant(parse_scenario_base(doc), "delayed")
    assert timeline(variant) == [
        ("evt-002", 2000, "ev-heat-01"),
        ("evt-001", 2500, "ev-smoke-01"),
        ("evt-003", 60000, "ev-report-01"),
    ]
    assert variant.oracle.delayed_evidence == (("ev-smoke-01", 2000), ("ev-heat-01", 500))


def test_redelivery_numbers_follow_arrival_not_rule_order() -> None:
    doc = with_rule("duplicate", {"redeliver": [
        {"evidence_id": "ev-smoke-01", "after_ms": 30000},
        {"evidence_id": "ev-heat-01", "after_ms": 0},
        {"evidence_id": "ev-smoke-01", "after_ms": 0},
    ]})
    variant = generate_variant(parse_scenario_base(doc), "duplicate")
    assert timeline(variant) == [
        ("evt-001", 500, "ev-smoke-01"),
        ("evt-001.dup1", 500, "ev-smoke-01"),
        ("evt-002", 1500, "ev-heat-01"),
        ("evt-002.dup1", 1500, "ev-heat-01"),
        ("evt-001.dup2", 30500, "ev-smoke-01"),
        ("evt-003", 60000, "ev-report-01"),
    ]
    assert variant.oracle.redelivery_events == (
        ("evt-002.dup1", "ev-heat-01"),
        ("evt-001.dup1", "ev-smoke-01"),
        ("evt-001.dup2", "ev-smoke-01"),
    )


def _second_heat_normal(doc: Doc) -> None:
    extra = copy.deepcopy(doc["reserve_evidence"][0])
    extra.update(evidence_id="ev-heat-normal-02", source_id="sensor-heat-c")
    doc["reserve_evidence"].append(extra)


def test_conflict_may_be_between_two_injected_claims() -> None:
    doc = with_rule("conflicting", {"inject": [
        {"event_id": "evt-c01", "evidence_id": "ev-heat-normal-01", "received_offset_ms": 1500,
         "conflicts_with": ["ev-heat-01"]},
        {"event_id": "evt-c02", "evidence_id": "ev-heat-normal-02", "received_offset_ms": 1600,
         "conflicts_with": ["ev-heat-normal-01"]},
    ]}, _second_heat_normal)
    variant = generate_variant(parse_scenario_base(doc), "conflicting")
    assert [event_id for event_id, _, _ in timeline(variant)] == [
        "evt-001", "evt-002", "evt-c01", "evt-c02", "evt-003"
    ]
    assert variant.oracle.unresolved_conflicts == (
        ("ev-heat-normal-01", ("ev-heat-01",)),
        ("ev-heat-normal-02", ("ev-heat-normal-01",)),
    )


def test_reserve_evidence_may_serve_two_conditions() -> None:
    doc = base_doc()
    doc["variants"]["conflicting"]["inject"].append(
        {"event_id": "evt-c02", "evidence_id": "ev-old-alarm-01", "received_offset_ms": 700,
         "conflicts_with": ["ev-smoke-01"]}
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
