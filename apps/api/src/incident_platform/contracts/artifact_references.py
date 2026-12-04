"""Hash claims for saved records and the sources they refer to."""

from typing import Annotated, Final, Literal, Self

from pydantic import BaseModel, ConfigDict, StrictStr, StringConstraints, model_validator

from incident_platform.contracts.errors import (
    INPUT_IDENTITY_MISMATCH,
    ContractViolation,
    raise_violations,
)
from incident_platform.contracts.fields import StableId

Sha256Algorithm = Literal["sha-256"]
JsonFormat = Literal["rfc8785"]
SHA256_ALGORITHM: Final = "sha-256"
# Saved records use this exact name for RFC 8785 JSON.
JSON_FORMAT_RFC8785: Final = "rfc8785"

# Saved references distinguish which fields the digest covers.
DT_MAP_HASH_FIELDS_ID: Final = "building_map"
DT_CONTEXT_HASH_FIELDS_ID: Final = "context_record"
SOP_DEFINITION_HASH_FIELDS_ID: Final = "procedure_definition"
SOP_EVALUATION_HASH_FIELDS_ID: Final = "procedure_check"

_Sha256Digest = Annotated[
    StrictStr, StringConstraints(min_length=64, max_length=64, pattern=r"^[0-9a-f]{64}$")
]


class _ArtifactReferenceModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")


class ArtifactHash(_ArtifactReferenceModel):
    value: _Sha256Digest
    hash_algorithm: Sha256Algorithm
    json_format: JsonFormat
    hash_fields: StableId


class _ArtifactRef(_ArtifactReferenceModel):
    schema_id: Literal["sop_definition", "building_map", "dt_context", "sop_evaluation"]
    artifact_hash: ArtifactHash

    @model_validator(mode="after")
    def _check_hash_rule(self) -> Self:
        expected = {
            "sop_definition": SOP_DEFINITION_HASH_FIELDS_ID,
            "building_map": DT_MAP_HASH_FIELDS_ID,
            "dt_context": DT_CONTEXT_HASH_FIELDS_ID,
            "sop_evaluation": SOP_EVALUATION_HASH_FIELDS_ID,
        }[self.schema_id]
        if self.artifact_hash.hash_fields != expected:
            raise_violations(
                [
                    ContractViolation(
                        INPUT_IDENTITY_MISMATCH,
                        ("artifact_hash", "hash_fields"),
                        "The hash covers different fields from those required for this record.",
                    )
                ]
            )
        return self


class SopSourceRef(_ArtifactRef):
    schema_id: Literal["sop_definition"]
    sop_id: StableId
    step_set: StableId


class MapReference(_ArtifactRef):
    schema_id: Literal["building_map"]
    map_id: StableId
    map_revision: StableId


class DtContextArtifactRef(_ArtifactRef):
    schema_id: Literal["dt_context"]
    context_id: StableId


class EvaluationRef(_ArtifactRef):
    schema_id: Literal["sop_evaluation"]
    evaluation_id: StableId
