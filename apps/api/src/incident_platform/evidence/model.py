"""Define the evidence fields that intake checks and saves."""

from enum import StrEnum
from typing import Annotated, Literal, Self

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, WithJsonSchema, model_validator

from incident_platform.contracts.errors import (
    NULL_NOT_ALLOWED,
    OBSERVED_AFTER_RECEIVED,
    ContractViolation,
    raise_violations,
)
from incident_platform.contracts.evidence_sources import ProcessingStep, RawRef
from incident_platform.contracts.fields import Modality, StableId, reject_duplicates
from incident_platform.contracts.timestamps import UtcTimestamp
from incident_platform.evidence.payload import ReadOnlyJsonObject


class EvidenceKind(StrEnum):
    RECORD = "evidence_record"
    WITH_SOURCE = "evidence_with_source"


class _EvidenceRecordBase(BaseModel):
    """Fields checked for both kinds of evidence."""

    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")

    evidence_id: StableId
    source_id: StableId
    modality: Modality
    payload: ReadOnlyJsonObject
    entity_refs: Annotated[tuple[StableId, ...], AfterValidator(reject_duplicates)]
    observed_at: UtcTimestamp
    received_at: UtcTimestamp

    @model_validator(mode="after")
    def _check_chronology(self) -> Self:
        # Normalized UTC, fixed-width timestamps compare in chronological order.
        if self.observed_at > self.received_at:
            raise_violations(
                [ContractViolation(
                    OBSERVED_AFTER_RECEIVED,
                    ("received_at",),
                    "evidence cannot be received before it is observed",
                )]
            )
        return self


class EvidenceRecord(_EvidenceRecordBase):
    """Basic evidence fields used by the scenario sender."""

    schema_id: Literal[EvidenceKind.RECORD]


class EvidenceWithSource(_EvidenceRecordBase):
    """Evidence with its original record, source details and quality."""

    schema_id: Literal[EvidenceKind.WITH_SOURCE]
    raw_ref: RawRef
    processing_steps: Annotated[tuple[ProcessingStep, ...], Field(min_length=1)]
    quality: Annotated[
        ReadOnlyJsonObject | None,
        WithJsonSchema({"type": "object"}),
    ] = Field(default_factory=lambda: None)
    parent_evidence_ids: Annotated[tuple[StableId, ...], AfterValidator(reject_duplicates)]

    @model_validator(mode="after")
    def _check_lineage(self) -> Self:
        if "quality" in self.model_fields_set and self.quality is None:
            raise_violations(
                [ContractViolation(
                    NULL_NOT_ALLOWED,
                    ("quality",),
                    "Leave out quality if the source gives no value.",
                )]
            )
        if self.evidence_id in self.parent_evidence_ids:
            raise_violations(
                [ContractViolation(
                    "SELF_REFERENTIAL_LINEAGE",
                    ("parent_evidence_ids",),
                    "evidence cannot name itself as a parent",
                )]
            )
        return self


AnyEvidenceRecord = EvidenceRecord | EvidenceWithSource
