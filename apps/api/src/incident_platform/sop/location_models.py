"""Record facts found when checking a case procedure."""

from typing import Annotated, Literal, Self

from pydantic import AfterValidator, Field, StrictBool, model_validator
from pydantic_core import PydanticCustomError

from incident_platform.contracts.artifact_references import (
    DtContextArtifactRef,
    JsonFormat,
    Sha256Algorithm,
)
from incident_platform.contracts.fields import StableId, reject_duplicates
from incident_platform.contracts.map_check_codes import CONTEXT_UNUSABLE
from incident_platform.contracts.procedure_check_codes import (
    KNOWN_VALUE,
    SOURCE_CONFLICT,
    SOURCE_EXPLICIT_UNKNOWN,
    SOURCE_MISSING,
    SOURCE_POLICY_UNAVAILABLE,
)
from incident_platform.contracts.raw_evidence import Digest, RawEvidenceScope, RawRecord
from incident_platform.contracts.text import NonBlankText
from incident_platform.digital_twin.query_model import GraphQuery
from incident_platform.digital_twin.raw_context import RawDtContextRef
from incident_platform.sop.evaluation_sources import (
    SOURCE_FACT_UNKNOWN,
    DtAttributeRef,
    EvidenceFieldRef,
    EvidenceSourceRef,
    Truth,
)
from incident_platform.sop.location_definition import CaseProcedureRef
from incident_platform.sop.raw_evaluation import RawFactSource, SopCheckHashFields, SopCheckKind
from incident_platform.state.binding import StateBinding

Ids = Annotated[tuple[StableId, ...], AfterValidator(reject_duplicates)]
StepIds = Annotated[tuple[StableId, ...], Field(min_length=1), AfterValidator(reject_duplicates)]


class RawCaseContextClaim(RawRecord):
    context: RawDtContextRef
    query: GraphQuery


class StateCaseContextClaim(RawRecord):
    context: DtContextArtifactRef
    query: GraphQuery


class RawCaseSourceSelection(RawRecord):
    scope: RawEvidenceScope
    sop: CaseProcedureRef
    step_ids: StepIds
    contexts: tuple[RawCaseContextClaim, ...]


class StateCaseSourceSelection(RawRecord):
    state: StateBinding
    sop: CaseProcedureRef
    step_ids: StepIds
    evidence_sources: tuple[EvidenceSourceRef, ...]
    contexts: tuple[StateCaseContextClaim, ...]


class LocationSourceRef(RawRecord):
    kind: Literal["dt_location"]
    context: DtContextArtifactRef | RawDtContextRef
    entity_id: StableId
    result_path: Literal["location.entity_id"]
    proof_relation_ids: Ids
    candidate_entity_ids: Ids


class CaseFactFinding(RawRecord):
    requirement_id: StableId
    status: Literal["known", "unknown", "missing", "conflicted"]
    value: StrictBool | NonBlankText | None
    source_refs: tuple[EvidenceFieldRef | DtAttributeRef | RawFactSource | LocationSourceRef, ...]
    conflict_refs: Ids
    reason_code: Literal[
        "KNOWN_VALUE",
        "SOURCE_EXPLICIT_UNKNOWN",
        "SOURCE_MISSING",
        "SOURCE_CONFLICT",
        "CONTEXT_UNUSABLE",
        "SOURCE_POLICY_UNAVAILABLE",
    ]

    @model_validator(mode="after")
    def _shape(self) -> Self:
        if (self.status == "known") != (self.value is not None):
            raise ValueError("only a known fact carries a value")
        if self.status == "known" and (not self.source_refs or self.conflict_refs):
            raise ValueError("known requires sources and no unresolved State conflict")
        reasons = {
            "known": {KNOWN_VALUE},
            "missing": {SOURCE_MISSING},
            "conflicted": {SOURCE_CONFLICT},
            SOURCE_FACT_UNKNOWN: {SOURCE_EXPLICIT_UNKNOWN, CONTEXT_UNUSABLE, SOURCE_POLICY_UNAVAILABLE},
        }
        if self.reason_code not in reasons[self.status]:
            raise ValueError("fact status and reason disagree")
        return self


class CaseStepFinding(RawRecord):
    step_id: StableId
    requirements: tuple[CaseFactFinding, ...]
    predicate_result: Truth
    mandatory_unknown: Ids
    applicability: Literal["applicable", "not_applicable", "unknown"]
    transition_results: tuple[tuple[StableId, Truth], ...]


class RawCaseSopEvaluation(RawRecord):
    schema_id: Literal[SopCheckKind.EVIDENCE_LOCATION]
    evaluation_id: StableId
    selection: RawCaseSourceSelection
    steps: tuple[CaseStepFinding, ...]

    @model_validator(mode="after")
    def _raw_only(self) -> Self:
        for step in self.steps:
            for fact in step.requirements:
                if fact.conflict_refs:
                    raise ValueError("raw findings cannot contain State conflict identities")
                for source in fact.source_refs:
                    if isinstance(source, DtAttributeRef) or (
                        isinstance(source, LocationSourceRef)
                        and isinstance(source.context, DtContextArtifactRef)
                    ):
                        raise PydanticCustomError(
                            "SOURCE_REPRESENTATION_MISMATCH",
                            "raw findings cannot contain State context references",
                        )
        return self


class StateCaseSopEvaluation(RawRecord):
    schema_id: Literal[SopCheckKind.STATE_LOCATION]
    evaluation_id: StableId
    selection: StateCaseSourceSelection
    steps: tuple[CaseStepFinding, ...]

    @model_validator(mode="after")
    def _state_only(self) -> Self:
        for step in self.steps:
            for fact in step.requirements:
                for source in fact.source_refs:
                    if isinstance(source, RawFactSource) or (
                        isinstance(source, LocationSourceRef)
                        and isinstance(source.context, RawDtContextRef)
                    ):
                        raise PydanticCustomError(
                            "SOURCE_REPRESENTATION_MISMATCH",
                            "State findings cannot contain raw context references",
                        )
        return self


class RawCaseEvaluationRef(RawRecord):
    schema_id: Literal[SopCheckKind.EVIDENCE_LOCATION]
    evaluation_id: StableId
    artifact_sha256: Digest
    hash_algorithm: Sha256Algorithm
    json_format: JsonFormat
    hash_fields: Literal[SopCheckHashFields.DOCUMENT]


class StateCaseEvaluationRef(RawRecord):
    schema_id: Literal[SopCheckKind.STATE_LOCATION]
    evaluation_id: StableId
    artifact_sha256: Digest
    hash_algorithm: Sha256Algorithm
    json_format: JsonFormat
    hash_fields: Literal[SopCheckHashFields.DOCUMENT]
