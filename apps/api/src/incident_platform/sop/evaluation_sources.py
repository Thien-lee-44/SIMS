"""Shared evaluation-source wire claims; these records confer no source trust."""

from typing import Annotated, Literal, Self

from pydantic import AfterValidator, Field, StrictBool, model_validator

from incident_platform.contracts import artifact_references as _artifact_references
from incident_platform.contracts.errors import ContractViolation, raise_violations
from incident_platform.contracts.fields import StableId, StateVersion, reject_duplicates
from incident_platform.contracts.text import NonBlankText
from incident_platform.sop.model import PayloadPath, RequirementRef, _FrozenModel
from incident_platform.state.binding import StateBinding
from incident_platform.state.model import SopStepReference as StepRef

# Preserve legacy imports as the exact neutral class objects.
ArtifactHash = _artifact_references.ArtifactHash
_ArtifactRef = _artifact_references._ArtifactRef
SopSourceRef = _artifact_references.SopSourceRef
DtSnapshotRef = _artifact_references.DtSnapshotRef
DtContextArtifactRef = _artifact_references.DtContextArtifactRef
EvaluationRef = _artifact_references.EvaluationRef

Truth = Literal["true", "false", "unknown"]


class EvidenceSourceRef(_FrozenModel):
    schema_id: Literal["evidence_record"]
    schema_version: Literal["1.0.0", "2.0.0"]
    run_id: StableId
    evidence_id: StableId


class OperatorSourceRef(_FrozenModel):
    operator_decision_id: StableId
    authority_id: StableId
    policy_id: StableId
    policy_version: StableId


class EvidenceFieldRef(_FrozenModel):
    kind: Literal["evidence_field"]
    run_id: StableId
    evidence_id: StableId
    payload_path: PayloadPath
    value_encoding: Literal["scalar", "tagged_fact"]


class DtAttributeRef(_FrozenModel):
    kind: Literal["dt_attribute"]
    context: DtContextArtifactRef
    entity_id: StableId
    attribute_id: StableId


class OperatorGrantRef(_FrozenModel):
    kind: Literal["operator_grant"]
    operator_decision_id: StableId
    authority_id: StableId
    policy_id: StableId
    policy_version: StableId


SourceRef = Annotated[
    EvidenceFieldRef | DtAttributeRef | OperatorGrantRef, Field(discriminator="kind")
]
SourceRefs = Annotated[tuple[SourceRef, ...], AfterValidator(reject_duplicates)]
RequirementRefs = Annotated[tuple[RequirementRef, ...], AfterValidator(reject_duplicates)]


class StepTarget(_FrozenModel):
    kind: Literal["step"]
    step_ref: StepRef


class RequirementTarget(_FrozenModel):
    kind: Literal["requirement"]
    requirement_ref: RequirementRef


Target = Annotated[StepTarget | RequirementTarget, Field(discriminator="kind")]


class ProposedItemBinding(_FrozenModel):
    requirement_ref: RequirementRef
    missing_information_id: StableId
    kind: Literal["proposed"]


class ExistingItemBinding(_FrozenModel):
    requirement_ref: RequirementRef
    missing_information_id: StableId
    kind: Literal["existing"]
    prior_evaluation: EvaluationRef


ItemBinding = Annotated[ProposedItemBinding | ExistingItemBinding, Field(discriminator="kind")]


class EvaluationInput(_FrozenModel):
    state: StateBinding
    resolver_id: StableId
    resolver_rules_version: StableId
    evidence_sources: Annotated[tuple[EvidenceSourceRef, ...], AfterValidator(reject_duplicates)]
    sop_sources: Annotated[tuple[SopSourceRef, ...], AfterValidator(reject_duplicates)]
    dt_snapshots: Annotated[
        tuple[DtSnapshotRef, ...], Field(max_length=1), AfterValidator(reject_duplicates)
    ]
    dt_contexts: Annotated[tuple[DtContextArtifactRef, ...], AfterValidator(reject_duplicates)]
    operator_sources: Annotated[tuple[OperatorSourceRef, ...], AfterValidator(reject_duplicates)]
    targets: Annotated[tuple[Target, ...], Field(min_length=1), AfterValidator(reject_duplicates)]
    item_bindings: Annotated[tuple[ItemBinding, ...], AfterValidator(reject_duplicates)]


class _FactBinding(_FrozenModel):
    source_refs: SourceRefs
    conflict_refs: Annotated[tuple[StableId, ...], AfterValidator(reject_duplicates)]
    reason: NonBlankText


class KnownFactBinding(_FactBinding):
    status: Literal["known"]
    reason_code: Literal["KNOWN_VALUE"]
    value: StrictBool | NonBlankText

    @model_validator(mode="after")
    def _known_claim_shape(self) -> Self:
        violations: list[ContractViolation] = []
        if not self.source_refs:
            violations.append(
                ContractViolation(
                    "EVALUATION_RESULT_MISMATCH", ("source_refs",), "known needs sources"
                )
            )
        if self.conflict_refs:
            violations.append(
                ContractViolation(
                    "EVALUATION_RESULT_MISMATCH", ("conflict_refs",), "known has no conflict links"
                )
            )
        raise_violations(violations)
        return self


class UnknownFactBinding(_FactBinding):
    status: Literal["unknown"]
    reason_code: Literal["SOURCE_EXPLICIT_UNKNOWN", "CONTEXT_UNUSABLE", "SOURCE_POLICY_UNAVAILABLE"]

    @model_validator(mode="after")
    def _unknown_claim_shape(self) -> Self:
        violations: list[ContractViolation] = []
        if not self.source_refs and self.reason_code != "SOURCE_POLICY_UNAVAILABLE":
            violations.append(
                ContractViolation(
                    "EVALUATION_RESULT_MISMATCH", ("source_refs",), "unknown needs its source"
                )
            )
        if self.conflict_refs:
            violations.append(
                ContractViolation(
                    "EVALUATION_RESULT_MISMATCH",
                    ("conflict_refs",),
                    "unknown has no conflict links",
                )
            )
        raise_violations(violations)
        return self


class MissingFactBinding(_FactBinding):
    status: Literal["missing"]
    reason_code: Literal["SOURCE_MISSING"]

    @model_validator(mode="after")
    def _missing_claim_shape(self) -> Self:
        if self.conflict_refs:
            raise_violations(
                [
                    ContractViolation(
                        "EVALUATION_RESULT_MISMATCH",
                        ("conflict_refs",),
                        "missing has no conflict links",
                    )
                ]
            )
        return self


class ConflictedFactBinding(_FactBinding):
    status: Literal["conflicted"]
    reason_code: Literal["SOURCE_CONFLICT"]

    @model_validator(mode="after")
    def _conflicted_claim_shape(self) -> Self:
        if len(self.source_refs) < 2:
            raise_violations(
                [
                    ContractViolation(
                        "EVALUATION_RESULT_MISMATCH",
                        ("source_refs",),
                        "a conflicted claim needs two distinct source witnesses",
                    )
                ]
            )
        return self


FactBinding = Annotated[
    KnownFactBinding | UnknownFactBinding | MissingFactBinding | ConflictedFactBinding,
    Field(discriminator="status"),
]

NodePath = tuple[StateVersion, ...]
