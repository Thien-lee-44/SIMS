"""Neutral artifact identity/reference wire claims; no source trust is conveyed."""

from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, StrictStr, StringConstraints, model_validator

from incident_platform.contracts.errors import ContractViolation, raise_violations
from incident_platform.contracts.fields import StableId

_Sha256Digest = Annotated[
    StrictStr, StringConstraints(min_length=64, max_length=64, pattern=r"^[0-9a-f]{64}$")
]


class _ArtifactReferenceModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")


class ArtifactHash(_ArtifactReferenceModel):
    value: _Sha256Digest
    hash_algorithm: Literal["sha-256"]
    canonicalization_id: Literal["plan04-jcs-rfc8785-v1"]
    projection_id: StableId


class _ArtifactRef(_ArtifactReferenceModel):
    schema_id: Literal["sop_definition", "dt_snapshot", "dt_context", "sop_evaluation"]
    schema_version: Literal["1.0.0"]
    artifact_hash: ArtifactHash

    @model_validator(mode="after")
    def _exact_projection(self) -> Self:
        expected = {
            "sop_definition": "sop-definition-document-r1",
            "dt_snapshot": "dt-snapshot-document-r1",
            "dt_context": "dt-context-document-r1",
            "sop_evaluation": "sop-evaluation-document-r1",
        }[self.schema_id]
        if self.artifact_hash.projection_id != expected:
            raise_violations(
                [
                    ContractViolation(
                        "INPUT_IDENTITY_MISMATCH",
                        ("artifact_hash", "projection_id"),
                        "artifact projection does not match the referenced schema family",
                    )
                ]
            )
        return self


class SopSourceRef(_ArtifactRef):
    schema_id: Literal["sop_definition"]
    schema_version: Literal["1.0.0"]
    sop_id: StableId
    sop_data_version: StableId


class DtSnapshotRef(_ArtifactRef):
    schema_id: Literal["dt_snapshot"]
    schema_version: Literal["1.0.0"]
    dt_snapshot_id: StableId
    dt_snapshot_version: StableId


class DtContextArtifactRef(_ArtifactRef):
    schema_id: Literal["dt_context"]
    schema_version: Literal["1.0.0"]
    context_id: StableId


class EvaluationRef(_ArtifactRef):
    schema_id: Literal["sop_evaluation"]
    schema_version: Literal["1.0.0"]
    evaluation_id: StableId
