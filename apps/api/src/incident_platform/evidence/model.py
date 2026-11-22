"""EvidenceRecord core; see docs/architecture/evidence-contract.md for scope."""

from typing import Annotated, Literal, Self

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, WithJsonSchema, model_validator

from incident_platform.contracts.errors import ContractViolation, raise_violations
from incident_platform.contracts.fields import Modality, StableId, reject_duplicates
from incident_platform.contracts.provenance import ProvenanceStep, RawRef
from incident_platform.contracts.timestamps import UtcTimestamp
from incident_platform.evidence.payload import FrozenJsonObject

EVIDENCE_SCHEMA_ID = "evidence_record"
EVIDENCE_SCHEMA_VERSION = "1.0.0"
EVIDENCE_PROVENANCE_SCHEMA_VERSION = "2.0.0"
SUPPORTED_EVIDENCE_SCHEMA_VERSIONS = frozenset(
    {EVIDENCE_SCHEMA_VERSION, EVIDENCE_PROVENANCE_SCHEMA_VERSION}
)


class _EvidenceRecordBase(BaseModel):
    """Fields common to every registered EvidenceRecord schema version."""

    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")

    evidence_id: StableId
    source_id: StableId
    modality: Modality
    payload: FrozenJsonObject
    entity_refs: Annotated[tuple[StableId, ...], AfterValidator(reject_duplicates)]
    observed_at: UtcTimestamp
    received_at: UtcTimestamp

    @model_validator(mode="after")
    def _check_chronology(self) -> Self:
        # Normalized UTC, fixed-width timestamps compare in chronological order.
        if self.observed_at > self.received_at:
            raise_violations(
                [ContractViolation(
                    "OBSERVED_AFTER_RECEIVED",
                    ("received_at",),
                    "evidence cannot be received before it is observed",
                )]
            )
        return self


class EvidenceRecord(_EvidenceRecordBase):
    """`evidence_record@1.0.0`, retained unchanged for existing artifacts."""

    schema_id: Literal["evidence_record"]
    schema_version: Literal["1.0.0"]


class EvidenceRecordV2(_EvidenceRecordBase):
    """`evidence_record@2.0.0` with raw provenance, quality and lineage metadata."""

    schema_id: Literal["evidence_record"]
    schema_version: Literal["2.0.0"]
    raw_ref: RawRef
    provenance: Annotated[tuple[ProvenanceStep, ...], Field(min_length=1)]
    quality: Annotated[
        FrozenJsonObject | None,
        WithJsonSchema({"type": "object"}),
    ] = Field(default_factory=lambda: None)
    derived_from_evidence_ids: Annotated[tuple[StableId, ...], AfterValidator(reject_duplicates)]

    @model_validator(mode="after")
    def _check_lineage(self) -> Self:
        if "quality" in self.model_fields_set and self.quality is None:
            raise_violations(
                [ContractViolation(
                    "NULL_NOT_ALLOWED",
                    ("quality",),
                    "omit quality when the source supplies none",
                )]
            )
        if self.evidence_id in self.derived_from_evidence_ids:
            raise_violations(
                [ContractViolation(
                    "SELF_REFERENTIAL_LINEAGE",
                    ("derived_from_evidence_ids",),
                    "evidence cannot name itself as a derived source",
                )]
            )
        return self


AnyEvidenceRecord = EvidenceRecord | EvidenceRecordV2
