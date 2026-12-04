"""Define the starting information for a scenario.

Expected answers are stored separately so the run only receives its inputs."""

import json
from collections.abc import Mapping
from typing import Annotated, Final, Literal, Self, cast

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    PlainSerializer,
    StrictInt,
    field_validator,
    model_validator,
)
from pydantic_core import PydanticCustomError

from incident_platform.contracts.errors import (
    EVIDENCE_ID_CONFLICT,
    INVALID_JSON_VALUE,
    NULL_NOT_ALLOWED,
    OBSERVED_AFTER_RECEIVED,
    ContractViolation,
    raise_violations,
)
from incident_platform.contracts.evidence_sources import ProcessingStep, RawRef
from incident_platform.contracts.fields import (
    Modality,
    StableId,
    reject_duplicates,
)
from incident_platform.contracts.json_values import (
    ReadOnlyJsonObject,
    check_and_copy_json_object,
    copy_plain_json,
)
from incident_platform.contracts.strict_json import MAX_SAFE_INTEGER

__all__ = [
    "EVIDENCE_OBJECT_DOCUMENT_DEPTH",
    "SCENARIO_SCHEMA_ID",
    "Difficulty",
    "EvidenceInjectionEvent",
    "EvidenceInput",
    "EvidenceVariant",
    "IncidentFamilies",
    "IncidentFamily",
    "JsonObject",
    "Modality",
    "ProcessingStep",
    "RawRef",
    "SafeInt",
    "ScenarioDefinition",
    "ScenarioRecord",
    "Split",
    "StableId",
    "find_timeline_violations",
    "reject_duplicates",
]

SCENARIO_SCHEMA_ID = "scenario_definition"

IncidentFamily = Literal["fire_smoke", "equipment_utility"]
# The six evidence conditions include stale and irrelevant
# evidence form one condition.
BASE_REPORTS: Final = "clean"
EvidenceVariant = Literal[
    "clean", "missing", "delayed", "duplicate", "conflicting", "stale_irrelevant"
]
Difficulty = Literal["simple", "medium", "complex"]
SAMPLE_CASE_GROUP: Final = "sample"
Split = Literal["sample", "evaluation"]
SafeInt = Annotated[StrictInt, Field(ge=-MAX_SAFE_INTEGER, le=MAX_SAFE_INTEGER)]


# Root object -> events -> event -> evidence_input -> payload/quality.
EVIDENCE_OBJECT_DOCUMENT_DEPTH = 5


def _keep_json_read_only(value: Mapping[str, object]) -> Mapping[str, object]:
    try:
        return check_and_copy_json_object(
            value,
            document_depth=EVIDENCE_OBJECT_DOCUMENT_DEPTH,
            reject_raw_tuples=False,
        )
    except (TypeError, ValueError) as exc:
        raise PydanticCustomError(INVALID_JSON_VALUE, "{problem}", {"problem": str(exc)}) from exc


def _thaw_object(value: Mapping[str, object]) -> dict[str, JsonValue]:
    return cast(dict[str, JsonValue], copy_plain_json(cast(ReadOnlyJsonObject, value)))


JsonObject = Annotated[
    Mapping[str, object],
    AfterValidator(_keep_json_read_only),
    PlainSerializer(_thaw_object),
]


IncidentFamilies = Annotated[
    tuple[IncidentFamily, ...], Field(min_length=1), AfterValidator(reject_duplicates)
]


def _numbers_for_identity(value: object) -> object:
    """Compare whole numbers such as 1 and 1.0 by value, and treat -0.0 as zero.

    Booleans stay distinct from numbers (true is not 1).
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, Mapping):
        return {key: _numbers_for_identity(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_numbers_for_identity(item) for item in value]
    return value


class ScenarioRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class EvidenceInput(ScenarioRecord):
    """EvidenceRecord-compatible input declared by a scenario, not an EvidenceRecord.

    `received_at` is not here: it belongs to the delivering event, so a re-delivery
    of the same evidence carries an identical EvidenceInput at a later offset.
    """

    evidence_id: StableId
    source_id: StableId
    modality: Modality
    observed_offset_ms: SafeInt
    entity_refs: Annotated[tuple[StableId, ...], AfterValidator(reject_duplicates)]
    payload: JsonObject
    # Absent means the source supplied no quality metadata; explicit null is rejected
    # so absence is never confused with a value.
    quality: JsonObject | None = None
    raw_ref: RawRef
    processing_steps: Annotated[tuple[ProcessingStep, ...], Field(min_length=1)]

    @field_validator("quality", mode="before")
    @classmethod
    def _quality_not_null(cls, value: object) -> object:
        if value is None:
            raise PydanticCustomError(
                NULL_NOT_ALLOWED, "Leave out quality if the source gives no value."
            )
        return value

    def identity_content(self, *, include_evidence_id: bool = True) -> str:
        """Comparable content for evidence-identity checks.

        Numbers compare by value (1 equals 1.0, and -0.0 equals 0),
        but true is not 1, which Python equality would conflate. Set-declared
        `entity_refs` are compared without order; `processing_steps` stays a sequence.
        copy validation excludes only evidence_id; ordinary identity checks
        keep it. Optional-field presence is kept in both comparisons.
        """
        dumped = self.model_dump(mode="json", exclude_unset=True)
        if not include_evidence_id:
            del dumped["evidence_id"]
        dumped["entity_refs"] = sorted(dumped["entity_refs"])
        return json.dumps(_numbers_for_identity(dumped), sort_keys=True, ensure_ascii=False)


class EvidenceInjectionEvent(ScenarioRecord):
    event_id: StableId
    sequence: Annotated[StrictInt, Field(ge=1, le=MAX_SAFE_INTEGER)]
    event_type: Literal["evidence_injection"]
    received_offset_ms: Annotated[StrictInt, Field(ge=0, le=MAX_SAFE_INTEGER)]
    evidence_input: EvidenceInput


def find_timeline_violations(
    events: tuple[EvidenceInjectionEvent, ...],
) -> list[ContractViolation]:
    """Delivery order is the array order: sequence 1..n and non-decreasing received offset."""
    violations: list[ContractViolation] = []
    seen_event_ids: set[str] = set()
    first_delivery: dict[str, EvidenceInput] = {}
    previous_received = 0
    for index, event in enumerate(events):
        loc: tuple[str | int, ...] = ("events", index)
        if event.sequence != index + 1:
            violations.append(
                ContractViolation(
                    "SEQUENCE_NOT_CONTIGUOUS",
                    (*loc, "sequence"),
                    f"expected sequence {index + 1}, got {event.sequence}",
                )
            )
        if event.event_id in seen_event_ids:
            violations.append(
                ContractViolation(
                    "DUPLICATE_EVENT_ID", (*loc, "event_id"), f"duplicate {event.event_id!r}"
                )
            )
        seen_event_ids.add(event.event_id)
        if event.received_offset_ms < previous_received:
            violations.append(
                ContractViolation(
                    "EVENTS_OUT_OF_ORDER",
                    (*loc, "received_offset_ms"),
                    f"{event.received_offset_ms} is earlier than {previous_received}",
                )
            )
        previous_received = max(previous_received, event.received_offset_ms)
        evidence = event.evidence_input
        if evidence.observed_offset_ms > event.received_offset_ms:
            violations.append(
                ContractViolation(
                    OBSERVED_AFTER_RECEIVED,
                    (*loc, "evidence_input", "observed_offset_ms"),
                    "evidence cannot be received before it is observed",
                )
            )
        # Content is serialized only for a repeated evidence_id: most evidence is
        # delivered once, and this check runs for every generated instance.
        known = first_delivery.setdefault(evidence.evidence_id, evidence)
        if known is not evidence and known.identity_content() != evidence.identity_content():
            violations.append(
                ContractViolation(
                    EVIDENCE_ID_CONFLICT,
                    (*loc, "evidence_input"),
                    f"{evidence.evidence_id!r} was already delivered with different content",
                )
            )
    return violations


class ScenarioDefinition(ScenarioRecord):
    schema_id: Literal["scenario_definition"]
    scenario_id: StableId
    # This value identifies the scenario data read for the run.
    scenario_input_id: StableId
    scenario_instance_id: StableId
    evidence_variant: EvidenceVariant
    incident_families: IncidentFamilies
    difficulty: Difficulty
    split: Split
    events: Annotated[tuple[EvidenceInjectionEvent, ...], Field(min_length=1)]

    @model_validator(mode="after")
    def _check_timeline(self) -> Self:
        raise_violations(find_timeline_violations(self.events))
        return self
