"""Make scenario evidence from checked simulation readings."""

from typing import Annotated, Final, Self

from pydantic import Field, JsonValue, ValidationError, model_validator
from pydantic_core import PydanticCustomError

from incident_platform.buildings.design.components import DesignRecord
from incident_platform.buildings.design.scene import BuildingHash
from incident_platform.buildings.simulation.telemetry import (
    Second,
    TelemetryRun,
    measurement_payload,
)
from incident_platform.common.content_hash import hash_bytes
from incident_platform.common.json_bytes import write_stable_json
from incident_platform.contracts.errors import ArtifactRejectedError
from incident_platform.contracts.fields import StableId, reject_duplicates
from incident_platform.contracts.strict_json import InvalidJsonError, strict_json_loads
from incident_platform.scenario.loader import parse_scenario, parse_scenario_base
from incident_platform.scenario.model import (
    BASE_REPORTS,
    SAMPLE_CASE_GROUP,
    SCENARIO_SCHEMA_ID,
    Difficulty,
    Split,
)
from incident_platform.scenario.variants import (
    SCENARIO_BASE_SCHEMA_ID,
    CaseRulesWithCopies,
    CaseRulesWithRepeats,
    NonNegativeMs,
    instance_id,
)

READINGS_CHANGED: Final = "READINGS_CHANGED"
INVALID_READINGS: Final = "INVALID_READINGS"
REPORT_READING_MISSING: Final = "REPORT_READING_MISSING"

_MILLISECONDS_IN_SECOND: Final = 1000


class ReadingSelection(DesignRecord):
    evidence_id: StableId
    time_seconds: Second
    point: StableId


class ReportSelection(ReadingSelection):
    event_id: StableId
    received_offset_ms: NonNegativeMs


class ScenarioExportPolicy(DesignRecord):
    readings_checksum: BuildingHash
    scenario_id: StableId
    scenario_input_id: StableId
    reports: Annotated[tuple[ReportSelection, ...], Field(min_length=1)]
    difficulty: Difficulty = "simple"
    split: Split = SAMPLE_CASE_GROUP
    reserve_reports: tuple[ReadingSelection, ...] = ()
    variants: CaseRulesWithCopies | CaseRulesWithRepeats | None = None

    @model_validator(mode="after")
    def check_selection(self) -> Self:
        reject_duplicates(
            tuple(report.evidence_id for report in (*self.reports, *self.reserve_reports))
        )
        reject_duplicates(tuple((report.time_seconds, report.point) for report in self.reports))
        if self.reserve_reports and self.variants is None:
            raise PydanticCustomError(
                "RESERVE_REPORTS_NEED_RULES", "Choose rules for the reserve reports."
            )
        return self


class ScenarioExportError(ArtifactRejectedError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code

    def to_dict(self) -> dict[str, object]:
        return {"code": self.code, "message": str(self)}


def _evidence_for_reading(
    run: TelemetryRun,
    report: ReadingSelection,
    points: dict[str, int],
    readings_checksum: str,
) -> dict[str, JsonValue]:
    frame_index, remainder = divmod(report.time_seconds, run.step_seconds)
    reading_index = points.get(report.point)
    if remainder or frame_index >= len(run.frames) or reading_index is None:
        raise ScenarioExportError(
            REPORT_READING_MISSING, "A selected report has no reading at the given time and point."
        )
    frame = run.frames[frame_index]
    reading = frame.readings[reading_index]
    return {
        "evidence_id": report.evidence_id,
        "source_id": reading.entity_id,
        "modality": "sensor",
        "observed_offset_ms": frame.time_seconds * _MILLISECONDS_IN_SECOND,
        "entity_refs": [reading.entity_id],
        "payload": measurement_payload(reading.quantity, reading.value, reading.unit),
        "raw_ref": f"sha256:{readings_checksum}#/frames/{frame_index}/readings/{reading_index}",
        "processing_steps": [
            {"operation": "read_simulation_signal", "producer": "building_simulation"}
        ],
    }


def export_scenario(readings: bytes, policy: ScenarioExportPolicy) -> bytes:
    """Write a clean scenario, or a catalog source with explicitly selected variants."""
    policy = ScenarioExportPolicy.model_validate(policy.model_dump(mode="python"))
    checksum = hash_bytes(readings)
    if checksum != policy.readings_checksum:
        raise ScenarioExportError(
            READINGS_CHANGED, "The saved readings differ from the report selection."
        )
    try:
        run = TelemetryRun.model_validate(strict_json_loads(readings))
    except (InvalidJsonError, ValidationError):
        raise ScenarioExportError(
            INVALID_READINGS, "Use a readings file with valid measurements."
        ) from None
    points = {reading.point: index for index, reading in enumerate(run.frames[0].readings)}

    events = [
        {
            "event_id": report.event_id,
            "sequence": sequence,
            "event_type": "evidence_injection",
            "received_offset_ms": report.received_offset_ms,
            "evidence_input": _evidence_for_reading(run, report, points, checksum),
        }
        for sequence, report in enumerate(policy.reports, start=1)
    ]
    common = {
        "scenario_id": policy.scenario_id,
        "scenario_input_id": policy.scenario_input_id,
        "incident_families": ["equipment_utility"],
        "difficulty": policy.difficulty,
        "split": policy.split,
        "events": events,
    }
    if policy.variants is None:
        scenario = parse_scenario(
            {
                **common,
                "schema_id": SCENARIO_SCHEMA_ID,
                "scenario_instance_id": instance_id(policy.scenario_id, BASE_REPORTS),
                "evidence_variant": BASE_REPORTS,
            }
        )
        return write_stable_json(scenario.model_dump(mode="json", exclude_unset=True))

    base = parse_scenario_base(
        {
            **common,
            "schema_id": SCENARIO_BASE_SCHEMA_ID,
            "reserve_evidence": [
                _evidence_for_reading(run, report, points, checksum)
                for report in policy.reserve_reports
            ],
            "variants": policy.variants.model_dump(mode="python", exclude_unset=True),
        }
    )
    return write_stable_json(base.model_dump(mode="json", exclude_unset=True))
