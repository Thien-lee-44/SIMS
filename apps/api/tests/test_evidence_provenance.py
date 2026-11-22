"""DATA-01B provenance/quality acceptance for `evidence_record@2.0.0`."""

import copy
import json
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from incident_platform.contracts.strict_json import MAX_JSON_DEPTH
from incident_platform.evidence.loader import (
    EvidenceValidationError,
    dump_evidence,
    load_evidence_json,
    parse_evidence,
)
from incident_platform.evidence.model import EvidenceRecord, EvidenceRecordV2
from incident_platform.evidence.payload import EVIDENCE_OBJECT_DOCUMENT_DEPTH
from incident_platform.scenario.run import load_scenario_run
from incident_platform.scenario.scheduler import ReplayConfig, build_submissions
from incident_platform.scenario.variants import EVIDENCE_VARIANTS

# Any permits intentionally heterogeneous decoded JSON fixtures.
Doc = dict[str, Any]
Mutate = Callable[[Doc], None]
ROOT = Path(__file__).resolve().parents[3] / "scenarios"
ORIGIN = datetime(2026, 10, 18, tzinfo=UTC)


def valid_v2_doc() -> Doc:
    return {
        "schema_id": "evidence_record",
        "schema_version": "2.0.0",
        "evidence_id": "ev-derived-smoke-01",
        "source_id": "sensor-01",
        "modality": "sensor",
        "payload": {"reading": 0.8, "unit": "ratio"},
        "entity_refs": ["room-201", "sensor-01"],
        "observed_at": "2026-10-18T03:00:00.000000Z",
        "received_at": "2026-10-18T03:00:01.000000Z",
        "raw_ref": "raw:sensor-smoke-01/msg-0001",
        "provenance": [
            {"operation": "recognition", "producer": "recognizer-v1"},
            {"operation": "normalization", "producer": "data-normalizer-v1"},
        ],
        "quality": {"source_confidence": 0.8},
        "derived_from_evidence_ids": ["ev-source-smoke-01"],
    }


def violations(document: object) -> list[tuple[str, tuple[str | int, ...]]]:
    with pytest.raises(EvidenceValidationError) as caught:
        parse_evidence(document)
    return [(violation.code, violation.loc) for violation in caught.value.violations]


def test_v1_and_v2_are_dispatched_by_exact_version() -> None:
    v1 = valid_v2_doc()
    v1["schema_version"] = "1.0.0"
    for field in ("raw_ref", "provenance", "quality", "derived_from_evidence_ids"):
        del v1[field]
    assert isinstance(parse_evidence(v1), EvidenceRecord)
    assert isinstance(parse_evidence(valid_v2_doc()), EvidenceRecordV2)


@pytest.mark.parametrize("version", ["1.0.0", "2.0.0"])
def test_domain_readers_keep_full_diagnostics_and_validate_beyond_a_diagnostic_limit(
    version: str,
) -> None:
    document = valid_v2_doc()
    document["schema_version"] = version
    if version == "1.0.0":
        for field in ("raw_ref", "provenance", "quality", "derived_from_evidence_ids"):
            del document[field]
    document["entity_refs"] = [f"bad ref {index}" for index in range(300)]

    with pytest.raises(EvidenceValidationError) as parsed:
        parse_evidence(document)
    with pytest.raises(EvidenceValidationError) as loaded:
        load_evidence_json(json.dumps(document))

    assert len(parsed.value.violations) == 300
    assert loaded.value.violations == parsed.value.violations
    with pytest.raises(EvidenceValidationError) as bounded:
        parse_evidence(document, max_violations=2)
    assert bounded.value.violations == parsed.value.violations[:2]

    document["entity_refs"] = [f"valid-{index}" for index in range(300)] + ["bad ref"]
    with pytest.raises(EvidenceValidationError) as late:
        parse_evidence(document, max_violations=1)
    assert [violation.loc for violation in late.value.violations] == [("entity_refs", 300)]


def test_v2_round_trips_and_quality_omission_stays_absent() -> None:
    with_quality = valid_v2_doc()
    assert dump_evidence(parse_evidence(with_quality)) == with_quality

    without_quality = valid_v2_doc()
    del without_quality["quality"]
    assert "quality" not in dump_evidence(parse_evidence(without_quality))


def test_v2_json_schema_marks_quality_as_optional_but_not_nullable() -> None:
    schema = EvidenceRecordV2.model_json_schema()
    assert "quality" not in schema["required"]
    assert schema["properties"]["quality"]["type"] == "object"
    assert "default" not in schema["properties"]["quality"]


@pytest.mark.parametrize("field", ["raw_ref", "provenance", "derived_from_evidence_ids"])
def test_v2_required_provenance_fields_cannot_be_omitted(field: str) -> None:
    document = valid_v2_doc()
    del document[field]
    assert ("missing", (field,)) in violations(document)


@pytest.mark.parametrize(
    ("mutate", "code", "loc"),
    [
        pytest.param(lambda d: d.update(raw_ref="raw source"), "string_pattern_mismatch", ("raw_ref",), id="raw-ref-whitespace"),
        pytest.param(lambda d: d.update(provenance=[]), "too_short", ("provenance",), id="empty-provenance"),
        pytest.param(lambda d: d["provenance"][0].update(operation="unknown operation"), "string_pattern_mismatch", ("provenance", 0, "operation"), id="invalid-operation"),
        pytest.param(lambda d: d.update(quality=None), "NULL_NOT_ALLOWED", ("quality",), id="null-quality"),
        pytest.param(lambda d: d.update(quality=[]), "dict_type", ("quality",), id="quality-not-object"),
        pytest.param(lambda d: d.update(derived_from_evidence_ids=[]), None, (), id="empty-lineage"),
        pytest.param(lambda d: d.update(derived_from_evidence_ids=["ev-source", "ev-source"]), "DUPLICATE_SET_ELEMENT", ("derived_from_evidence_ids",), id="duplicate-lineage"),
        pytest.param(lambda d: d.update(derived_from_evidence_ids=[d["evidence_id"]]), "SELF_REFERENTIAL_LINEAGE", ("derived_from_evidence_ids",), id="self-lineage"),
    ],
)
def test_v2_provenance_quality_and_lineage_validation(
    mutate: Mutate, code: str | None, loc: tuple[str | int, ...]
) -> None:
    document = valid_v2_doc()
    mutate(document)
    if code is None:
        assert parse_evidence(document).derived_from_evidence_ids == ()
    else:
        assert (code, loc) in violations(document)


def test_lineage_reference_is_traceability_not_semantic_support() -> None:
    document = valid_v2_doc()
    document["derived_from_evidence_ids"] = ["ev-not-loaded-anywhere"]
    assert dump_evidence(parse_evidence(document))["derived_from_evidence_ids"] == [
        "ev-not-loaded-anywhere"
    ]


def test_v2_metadata_is_immutable_and_export_is_detached() -> None:
    record = parse_evidence(valid_v2_doc())
    assert isinstance(record, EvidenceRecordV2)
    exported = dump_evidence(record)
    exported["quality"]["source_confidence"] = 0.1
    exported["provenance"][0]["operation"] = "tampered"
    assert record.quality is not None
    assert record.quality.to_dict() == {"source_confidence": 0.8}
    assert record.provenance[0].operation == "recognition"


def _nested_arrays(levels: int) -> object:
    value: object = "leaf"
    for _ in range(levels):
        value = [value]
    return value


def test_quality_depth_is_valid_for_the_submission_envelope() -> None:
    document = valid_v2_doc()
    allowed_arrays = MAX_JSON_DEPTH - EVIDENCE_OBJECT_DOCUMENT_DEPTH
    document["quality"] = {"nested": _nested_arrays(allowed_arrays)}
    record = parse_evidence(document)
    assert dump_evidence(record) == document

    document["quality"] = {"nested": _nested_arrays(allowed_arrays + 1)}
    assert violations(document) == [("INVALID_JSON_VALUE", ("quality",))]


def test_v2_export_revalidates_an_unsafe_model_copy() -> None:
    record = parse_evidence(valid_v2_doc())
    assert isinstance(record, EvidenceRecordV2)
    invalid = record.model_copy(update={"quality": None})
    with pytest.raises(EvidenceValidationError) as caught:
        dump_evidence(invalid)
    assert ("NULL_NOT_ALLOWED", ("quality",)) in [
        (violation.code, violation.loc) for violation in caught.value.violations
    ]


@pytest.mark.parametrize("scenario_id", ["fire-smoke-room-01", "equipment-ahu-fan-fault-01"])
@pytest.mark.parametrize("condition", EVIDENCE_VARIANTS)
def test_all_scenario_cells_project_provenance_and_quality_losslessly(
    scenario_id: str, condition: str
) -> None:
    loaded = load_scenario_run(ROOT, scenario_id, "r1", condition)
    submissions = build_submissions(loaded, ReplayConfig(ORIGIN, "unpaced"), "run-provenance")
    for submission in submissions:
        evidence = submission.evidence_input
        document: Doc = {
            "schema_id": "evidence_record",
            "schema_version": "2.0.0",
            "evidence_id": evidence.evidence_id,
            "source_id": evidence.source_id,
            "modality": evidence.modality,
            "payload": copy.deepcopy(evidence.payload),
            "entity_refs": list(evidence.entity_refs),
            "observed_at": submission.observed_at,
            "received_at": submission.received_at,
            "raw_ref": evidence.raw_ref,
            "provenance": [step.model_dump(mode="json") for step in evidence.provenance],
            "derived_from_evidence_ids": [],
        }
        if evidence.quality is not None:
            document["quality"] = copy.deepcopy(evidence.quality)
        exported = dump_evidence(parse_evidence(document))
        assert exported == document
        assert json.loads(json.dumps(exported)) == document
