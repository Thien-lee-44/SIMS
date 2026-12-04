"""Check the source, quality and parent records saved with evidence."""

import copy
import json
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from incident_platform.contracts.errors import (
    DUPLICATE_SET_ELEMENT,
    INVALID_JSON_VALUE,
    NULL_NOT_ALLOWED,
)
from incident_platform.contracts.strict_json import MAX_JSON_DEPTH
from incident_platform.evidence.loader import (
    EvidenceValidationError,
    dump_evidence,
    load_evidence_json,
    parse_evidence,
)
from incident_platform.evidence.model import EvidenceKind, EvidenceRecord, EvidenceWithSource
from incident_platform.evidence.payload import EVIDENCE_OBJECT_DOCUMENT_DEPTH
from incident_platform.scenario.case_sets import AIR_HANDLER_FAN_FAULT, SMOKE_IN_ROOM
from incident_platform.scenario.run import load_scenario_run
from incident_platform.scenario.scheduler import ReplayConfig, build_submissions
from incident_platform.scenario.variants import EVIDENCE_VARIANTS

# Any permits intentionally heterogeneous decoded JSON test data.
Doc = dict[str, Any]
Mutate = Callable[[Doc], None]
ROOT = Path(__file__).resolve().parents[4] / "scenarios"
ORIGIN = datetime(2026, 10, 18, tzinfo=UTC)


def valid_evidence_with_processing_steps() -> Doc:
    return {
        "schema_id": EvidenceKind.WITH_SOURCE,
        "evidence_id": "smoke_from_image",
        "source_id": "smoke_sensor",
        "modality": "sensor",
        "payload": {"reading": 0.8, "unit": "ratio"},
        "entity_refs": ["room-201", "smoke_sensor"],
        "observed_at": "2026-10-18T03:00:00.000000Z",
        "received_at": "2026-10-18T03:00:01.000000Z",
        "raw_ref": "raw:smoke_sensor/alarm_message",
        "processing_steps": [
            {"operation": "recognition", "producer": "sample_image_reader"},
            {"operation": "normalization", "producer": "sample_report_cleaner"},
        ],
        "quality": {"source_confidence": 0.8},
        "parent_evidence_ids": ["original_smoke_alarm"],
    }


def violations(document: object) -> list[tuple[str, tuple[str | int, ...]]]:
    with pytest.raises(EvidenceValidationError) as caught:
        parse_evidence(document)
    return [(violation.code, violation.loc) for violation in caught.value.violations]


def test_evidence_reader_selects_the_declared_format() -> None:
    earlier_evidence = valid_evidence_with_processing_steps()
    earlier_evidence["schema_id"] = EvidenceKind.RECORD
    for field in ("raw_ref", "processing_steps", "quality", "parent_evidence_ids"):
        del earlier_evidence[field]
    assert isinstance(parse_evidence(earlier_evidence), EvidenceRecord)
    assert isinstance(parse_evidence(valid_evidence_with_processing_steps()), EvidenceWithSource)


@pytest.mark.parametrize("kind", list(EvidenceKind))
def test_readers_check_all_fields_and_keep_full_error_details(
    kind: EvidenceKind,
) -> None:
    document = valid_evidence_with_processing_steps()
    document["schema_id"] = kind
    if kind is EvidenceKind.RECORD:
        for field in ("raw_ref", "processing_steps", "quality", "parent_evidence_ids"):
            del document[field]
    document["entity_refs"] = [f"bad ref {index}" for index in range(300)]

    with pytest.raises(EvidenceValidationError) as parsed:
        parse_evidence(document)
    with pytest.raises(EvidenceValidationError) as loaded:
        load_evidence_json(json.dumps(document))

    assert len(parsed.value.violations) == 300
    assert loaded.value.violations == parsed.value.violations
    with pytest.raises(EvidenceValidationError) as limited_error:
        parse_evidence(document, max_violations=2)
    assert limited_error.value.violations == parsed.value.violations[:2]

    document["entity_refs"] = [f"valid-{index}" for index in range(300)] + ["bad ref"]
    with pytest.raises(EvidenceValidationError) as late:
        parse_evidence(document, max_violations=1)
    assert [violation.loc for violation in late.value.violations] == [("entity_refs", 300)]


def test_evidence_round_trip_keeps_quality_absent() -> None:
    with_quality = valid_evidence_with_processing_steps()
    assert dump_evidence(parse_evidence(with_quality)) == with_quality

    without_quality = valid_evidence_with_processing_steps()
    del without_quality["quality"]
    assert "quality" not in dump_evidence(parse_evidence(without_quality))


def test_evidence_quality_rejects_null() -> None:
    schema = EvidenceWithSource.model_json_schema()
    assert "quality" not in schema["required"]
    assert schema["properties"]["quality"]["type"] == "object"
    assert "default" not in schema["properties"]["quality"]


@pytest.mark.parametrize("field", ["raw_ref", "processing_steps", "parent_evidence_ids"])
def test_evidence_record_rejects_missing_required_source_details(field: str) -> None:
    document = valid_evidence_with_processing_steps()
    del document[field]
    assert ("missing", (field,)) in violations(document)


@pytest.mark.parametrize(
    ("mutate", "code", "loc"),
    [
        pytest.param(lambda d: d.update(raw_ref="raw source"), "string_pattern_mismatch", ("raw_ref",), id="raw-ref-whitespace"),
        pytest.param(lambda d: d.update(processing_steps=[]), "too_short", ("processing_steps",), id="empty-processing_steps"),
        pytest.param(lambda d: d["processing_steps"][0].update(operation="unknown operation"), "string_pattern_mismatch", ("processing_steps", 0, "operation"), id="invalid-operation"),
        pytest.param(lambda d: d.update(quality=None), NULL_NOT_ALLOWED, ("quality",), id="null-quality"),
        pytest.param(lambda d: d.update(quality=[]), "dict_type", ("quality",), id="quality-not-object"),
        pytest.param(lambda d: d.update(parent_evidence_ids=[]), None, (), id="empty-lineage"),
        pytest.param(lambda d: d.update(parent_evidence_ids=["ev-source", "ev-source"]), DUPLICATE_SET_ELEMENT, ("parent_evidence_ids",), id="duplicate-lineage"),
        pytest.param(lambda d: d.update(parent_evidence_ids=[d["evidence_id"]]), "SELF_REFERENTIAL_LINEAGE", ("parent_evidence_ids",), id="self-lineage"),
    ],
)
def test_evidence_reader_checks_quality_and_parent_evidence_ids(
    mutate: Mutate, code: str | None, loc: tuple[str | int, ...]
) -> None:
    document = valid_evidence_with_processing_steps()
    mutate(document)
    if code is None:
        assert parse_evidence(document).parent_evidence_ids == ()
    else:
        assert (code, loc) in violations(document)


def test_lineage_reference_is_traceability_not_semantic_support() -> None:
    document = valid_evidence_with_processing_steps()
    document["parent_evidence_ids"] = ["ev-not-loaded-anywhere"]
    assert dump_evidence(parse_evidence(document))["parent_evidence_ids"] == [
        "ev-not-loaded-anywhere"
    ]


def test_evidence_source_details_are_read_only_and_exports_are_copies() -> None:
    record = parse_evidence(valid_evidence_with_processing_steps())
    assert isinstance(record, EvidenceWithSource)
    exported = dump_evidence(record)
    exported["quality"]["source_confidence"] = 0.1
    exported["processing_steps"][0]["operation"] = "tampered"
    assert record.quality is not None
    assert record.quality.to_dict() == {"source_confidence": 0.8}
    assert record.processing_steps[0].operation == "recognition"


def _nested_arrays(levels: int) -> object:
    value: object = "leaf"
    for _ in range(levels):
        value = [value]
    return value


def test_quality_depth_is_valid_for_the_submission_envelope() -> None:
    document = valid_evidence_with_processing_steps()
    allowed_arrays = MAX_JSON_DEPTH - EVIDENCE_OBJECT_DOCUMENT_DEPTH
    document["quality"] = {"nested": _nested_arrays(allowed_arrays)}
    record = parse_evidence(document)
    assert dump_evidence(record) == document

    document["quality"] = {"nested": _nested_arrays(allowed_arrays + 1)}
    assert violations(document) == [(INVALID_JSON_VALUE, ("quality",))]


def test_evidence_export_rechecks_changed_source_details() -> None:
    record = parse_evidence(valid_evidence_with_processing_steps())
    assert isinstance(record, EvidenceWithSource)
    invalid = record.model_copy(update={"quality": None})
    with pytest.raises(EvidenceValidationError) as caught:
        dump_evidence(invalid)
    assert (NULL_NOT_ALLOWED, ("quality",)) in [
        (violation.code, violation.loc) for violation in caught.value.violations
    ]


@pytest.mark.parametrize("scenario_id", [SMOKE_IN_ROOM, AIR_HANDLER_FAN_FAULT])
@pytest.mark.parametrize("condition", EVIDENCE_VARIANTS)
def test_scenarios_keep_source_and_quality_details(
    scenario_id: str, condition: str
) -> None:
    loaded = load_scenario_run(ROOT, scenario_id, "sensor_and_staff_reports", condition)
    submissions = build_submissions(loaded, ReplayConfig(ORIGIN, "unpaced"), "run-processing_steps")
    for submission in submissions:
        evidence = submission.evidence_input
        document: Doc = {
            "schema_id": EvidenceKind.WITH_SOURCE,
            "evidence_id": evidence.evidence_id,
            "source_id": evidence.source_id,
            "modality": evidence.modality,
            "payload": copy.deepcopy(evidence.payload),
            "entity_refs": list(evidence.entity_refs),
            "observed_at": submission.observed_at,
            "received_at": submission.received_at,
            "raw_ref": evidence.raw_ref,
            "processing_steps": [step.model_dump(mode="json") for step in evidence.processing_steps],
            "parent_evidence_ids": [],
        }
        if evidence.quality is not None:
            document["quality"] = copy.deepcopy(evidence.quality)
        exported = dump_evidence(parse_evidence(document))
        assert exported == document
        assert json.loads(json.dumps(exported)) == document
