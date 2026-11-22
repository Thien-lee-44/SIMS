"""`scenario_definition@1.0.0`: inputs of one executable scenario instance.

A scenario carries inputs only. Incident membership of evidence, degradation labels
and expected outcomes belong to the separate gold package, so extra fields are
forbidden rather than ignored (docs/architecture/scenario-contract.md §4).
"""

import json
from collections.abc import Mapping
from typing import Annotated, Literal, Self, cast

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

from incident_platform.contracts.errors import ContractViolation, raise_violations
from incident_platform.contracts.fields import (
    MAX_STABLE_ID_LENGTH,
    Modality,
    StableId,
    reject_duplicates,
)
from incident_platform.contracts.json_values import (
    FrozenJsonObject,
    thaw_json_value,
    validate_and_freeze_json_object,
)
from incident_platform.contracts.provenance import ProvenanceStep, RawRef
from incident_platform.contracts.strict_json import MAX_SAFE_INTEGER

# Preserve the S0 public imports while sharing their definitions with Evidence.
__all__ = [
    "EVIDENCE_OBJECT_DOCUMENT_DEPTH",
    "MAX_STABLE_ID_LENGTH",
    "SCENARIO_SCHEMA_ID",
    "SCENARIO_SCHEMA_VERSION",
    "SUPPORTED_SCENARIO_SCHEMA_VERSIONS",
    "Difficulty",
    "EvidenceInjectionEvent",
    "EvidenceInput",
    "EvidenceVariant",
    "FrozenContract",
    "IncidentFamilies",
    "IncidentFamily",
    "JsonObject",
    "Modality",
    "ProvenanceStep",
    "RawRef",
    "SafeInt",
    "ScenarioDefinition",
    "Split",
    "StableId",
    "find_timeline_violations",
    "reject_duplicates",
]

SCENARIO_SCHEMA_ID = "scenario_definition"
SCENARIO_SCHEMA_VERSION = "1.0.0"
SUPPORTED_SCENARIO_SCHEMA_VERSIONS = frozenset({SCENARIO_SCHEMA_VERSION})

IncidentFamily = Literal["fire_smoke", "equipment_utility"]
# The six SDP v1.1 evidence conditions (WP10 criterion 2); stale and irrelevant
# evidence form one condition.
EvidenceVariant = Literal[
    "clean", "missing", "delayed", "duplicate", "conflicting", "stale_irrelevant"
]
Difficulty = Literal["simple", "medium", "complex"]
Split = Literal["development", "evaluation"]
SafeInt = Annotated[StrictInt, Field(ge=-MAX_SAFE_INTEGER, le=MAX_SAFE_INTEGER)]


# Root object -> events -> event -> evidence_input -> payload/quality.
EVIDENCE_OBJECT_DOCUMENT_DEPTH = 5


def _frozen_json_object(value: Mapping[str, object]) -> Mapping[str, object]:
    try:
        return validate_and_freeze_json_object(
            value,
            document_depth=EVIDENCE_OBJECT_DOCUMENT_DEPTH,
            reject_raw_tuples=False,
        )
    except (TypeError, ValueError) as exc:
        raise PydanticCustomError("INVALID_JSON_VALUE", "{problem}", {"problem": str(exc)}) from exc


def _thaw_object(value: Mapping[str, object]) -> dict[str, JsonValue]:
    return cast(dict[str, JsonValue], thaw_json_value(cast(FrozenJsonObject, value)))


JsonObject = Annotated[
    Mapping[str, object],
    AfterValidator(_frozen_json_object),
    PlainSerializer(_thaw_object),
]


IncidentFamilies = Annotated[
    tuple[IncidentFamily, ...], Field(min_length=1), AfterValidator(reject_duplicates)
]


def _canonical_numbers(value: object) -> object:
    """Numbers as PLAN-04 canonical JSON compares them: 1 == 1.0 and -0.0 == 0.

    Booleans stay distinct from numbers (true is not 1).
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, Mapping):
        return {key: _canonical_numbers(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_canonical_numbers(item) for item in value]
    return value


class FrozenContract(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class EvidenceInput(FrozenContract):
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
    provenance: Annotated[tuple[ProvenanceStep, ...], Field(min_length=1)]

    @field_validator("quality", mode="before")
    @classmethod
    def _quality_not_null(cls, value: object) -> object:
        if value is None:
            raise PydanticCustomError(
                "NULL_NOT_ALLOWED", "omit quality when the source supplies none"
            )
        return value

    def identity_content(self, *, include_evidence_id: bool = True) -> str:
        """Comparable content for evidence-identity checks.

        Numbers compare by value as in PLAN-04 canonical JSON (1 == 1.0, -0.0 == 0),
        but true is not 1, which Python equality would conflate. Set-declared
        `entity_refs` are compared without order; `provenance` stays a sequence.
        ADR 0011 copy validation excludes only evidence_id; ordinary identity checks
        retain it. Optional-field presence is preserved in both comparisons.
        """
        dumped = self.model_dump(mode="json", exclude_unset=True)
        if not include_evidence_id:
            del dumped["evidence_id"]
        dumped["entity_refs"] = sorted(dumped["entity_refs"])
        return json.dumps(_canonical_numbers(dumped), sort_keys=True, ensure_ascii=False)


class EvidenceInjectionEvent(FrozenContract):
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
                    "OBSERVED_AFTER_RECEIVED",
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
                    "EVIDENCE_ID_CONFLICT",
                    (*loc, "evidence_input"),
                    f"{evidence.evidence_id!r} was already delivered with different content",
                )
            )
    return violations


class ScenarioDefinition(FrozenContract):
    schema_id: Literal["scenario_definition"]
    schema_version: Literal["1.0.0"]
    scenario_id: StableId
    # Scenario data version: a data revision, never the schema_version (PLAN-04 §1).
    scenario_version: StableId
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
