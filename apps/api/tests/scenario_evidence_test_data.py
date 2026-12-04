"""Build evidence test data from scenario files.

Keep delivery information separate from the evidence record.
"""

import copy
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path

from incident_platform.contracts.errors import (
    DUPLICATE_SET_ELEMENT,
    INVALID_JSON_VALUE,
    NOT_AN_OBJECT,
    NULL_NOT_ALLOWED,
)
from incident_platform.contracts.strict_json import MAX_JSON_DEPTH
from incident_platform.evidence.model import EvidenceKind
from incident_platform.evidence.payload import EVIDENCE_OBJECT_DOCUMENT_DEPTH
from incident_platform.scenario.case_sets import AIR_HANDLER_FAN_FAULT, SMOKE_IN_ROOM
from incident_platform.scenario.catalog import load_seed_catalog, select_scenario_inputs
from incident_platform.scenario.model import (
    BASE_REPORTS,
    EvidenceInput,
    EvidenceVariant,
    IncidentFamily,
)
from incident_platform.scenario.run import load_scenario_run
from incident_platform.scenario.scheduler import EvidenceSubmission, ReplayConfig, build_submissions
from incident_platform.scenario.variants import ExpectedEvidenceChanges, generate_variant

SCENARIO_ROOT = Path(__file__).resolve().parents[3] / "scenarios"
CASE_START_TIME = datetime(2026, 10, 15, 10, 0, tzinfo=UTC)


@dataclass(frozen=True)
class EvidenceDeliveryCase:
    """One scenario condition and its evidence documents."""

    scenario_id: str
    incident_families: tuple[IncidentFamily, ...]
    condition: EvidenceVariant
    expected_changes: ExpectedEvidenceChanges
    submissions: tuple[EvidenceSubmission, ...]
    documents: tuple[dict[str, object], ...]


@dataclass(frozen=True)
class InvalidEvidenceCase:
    """An invalid evidence document and its expected error codes."""

    name: str
    document: object
    expected_codes: tuple[str, ...]


def evidence_document_with_source(submission: EvidenceSubmission) -> dict[str, object]:
    """Turn one delivery into an evidence record for tests."""
    evidence = submission.evidence_input
    serialized = evidence.model_dump(mode="json", exclude_unset=True)
    document: dict[str, object] = {
        "schema_id": EvidenceKind.WITH_SOURCE,
        "evidence_id": evidence.evidence_id,
        "source_id": evidence.source_id,
        "modality": evidence.modality,
        "payload": serialized["payload"],
        "entity_refs": list(evidence.entity_refs),
        "observed_at": submission.observed_at,
        "received_at": submission.received_at,
        "raw_ref": evidence.raw_ref,
        "processing_steps": serialized["processing_steps"],
        # This scenario has no parent evidence records.
        "parent_evidence_ids": [],
    }
    if "quality" in serialized:
        document["quality"] = serialized["quality"]
    return document


def array_evidence_submission() -> EvidenceSubmission:
    """A validated Scenario delivery whose payload and quality both contain arrays."""
    base = evidence_delivery_cases()[0].submissions[0]
    source = base.evidence_input.model_dump(mode="json", exclude_unset=True)
    source["payload"] = {"samples": [0.1, {"labels": ["smoke", "visual"]}]}
    source["quality"] = {"checks": [{"name": "range", "passed": True}]}
    return replace(base, evidence_input=EvidenceInput.model_validate(source))


def evidence_at_and_above_the_depth_limit() -> tuple[dict[str, object], dict[str, object]]:
    """Build case reports at the evidence depth limit and one level beyond it."""
    valid = evidence_document_with_source(evidence_delivery_cases()[0].submissions[0])
    nested: object = "leaf"
    for _ in range(MAX_JSON_DEPTH - EVIDENCE_OBJECT_DOCUMENT_DEPTH):
        nested = [nested]
    valid["payload"] = {"nested": nested}
    invalid = copy.deepcopy(valid)
    invalid["payload"] = {"nested": [nested]}
    return valid, invalid


def repeated_run_submissions() -> tuple[tuple[EvidenceSubmission, ...], ...]:
    """Replay one clean Scenario under distinct run IDs for shared-service tests."""
    loaded = load_scenario_run(
        SCENARIO_ROOT, SMOKE_IN_ROOM, "sensor_and_staff_reports", BASE_REPORTS
    )
    return tuple(
        build_submissions(loaded, ReplayConfig(CASE_START_TIME, "unpaced"), run_id)
        for run_id in ("original-case-run", "repeated-case-run")
    )


def evidence_delivery_cases(root: Path = SCENARIO_ROOT) -> tuple[EvidenceDeliveryCase, ...]:
    """Build both sample cases in each evidence condition with a fixed start time."""
    runs: list[EvidenceDeliveryCase] = []
    catalog = load_seed_catalog(root)
    release = select_scenario_inputs(catalog, (
        (SMOKE_IN_ROOM, "sensor_and_staff_reports"), (AIR_HANDLER_FAN_FAULT, "sensor_and_staff_reports"),
    ))
    for seed in release:
        for condition in ("clean", "missing", "delayed", "duplicate", "conflicting", "stale_irrelevant"):
            generated = generate_variant(seed.base, condition)
            loaded = load_scenario_run(root, seed.base.scenario_id, seed.base.scenario_input_id, condition)
            expected_context = {
                "scenario_id": generated.instance.scenario_id,
                "scenario_input_id": generated.instance.scenario_input_id,
                "scenario_instance_id": generated.instance.scenario_instance_id,
                "evidence_variant": generated.instance.evidence_variant,
                "source_path": seed.path,
            }
            if (
                loaded.events != generated.instance.events
                or loaded.context.to_dict() != expected_context
            ):
                raise AssertionError(
                    "loaded evidence differs from the generated case"
                )
            submissions = build_submissions(
                loaded,
                ReplayConfig(CASE_START_TIME, "unpaced"),
                f"case-{generated.instance.scenario_instance_id}",
            )
            runs.append(
                EvidenceDeliveryCase(
                    scenario_id=seed.base.scenario_id,
                    incident_families=seed.base.incident_families,
                    condition=condition,
                    expected_changes=generated.expected_changes,
                    submissions=submissions,
                    documents=tuple(evidence_document_with_source(submission) for submission in submissions),
                )
            )
    return tuple(runs)


def invalid_evidence_cases() -> tuple[InvalidEvidenceCase, ...]:
    """Build invalid records for the evidence reader tests."""
    normal = evidence_delivery_cases()[0].documents[0]

    def changed(**updates: object) -> dict[str, object]:
        document = dict(normal)
        document.update(updates)
        return document

    _, too_deep = evidence_at_and_above_the_depth_limit()
    return (
        InvalidEvidenceCase(
            "observed-after-received",
            changed(observed_at="2026-10-15T10:10:00.000000Z"),
            ("OBSERVED_AFTER_RECEIVED",),
        ),
        InvalidEvidenceCase("raw-ref-whitespace", changed(raw_ref="raw: source"), ("string_pattern_mismatch",)),
        InvalidEvidenceCase("empty-processing_steps", changed(processing_steps=[]), ("too_short",)),
        InvalidEvidenceCase("quality-null", changed(quality=None), (NULL_NOT_ALLOWED,)),
        InvalidEvidenceCase("payload-too-deep", too_deep, (INVALID_JSON_VALUE,)),
        InvalidEvidenceCase(
            "duplicate-lineage",
            changed(parent_evidence_ids=["ev-parent-1", "ev-parent-1"]),
            (DUPLICATE_SET_ELEMENT,),
        ),
        InvalidEvidenceCase(
            "self-referential-lineage",
            changed(parent_evidence_ids=[str(normal["evidence_id"])]),
            ("SELF_REFERENTIAL_LINEAGE",),
        ),
        InvalidEvidenceCase("not-an-object", [], (NOT_AN_OBJECT,)),
    )
