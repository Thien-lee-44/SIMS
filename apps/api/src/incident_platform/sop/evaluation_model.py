"""Immutable sop_evaluation inspection records, never source/authority attestations."""

from typing import Annotated, Literal, Self

from pydantic import AfterValidator, Field, model_validator

from incident_platform.contracts.fields import StableId, reject_duplicates
from incident_platform.contracts.text import NonBlankText
from incident_platform.sop.evaluation_sources import (
    EvaluationInput,
    FactBinding,
    ItemBinding,
    NodePath,
    RequirementRefs,
    SourceRefs,
    Truth,
)
from incident_platform.sop.model import RequirementRef, _FrozenModel
from incident_platform.state.model import SopStepReference as StepRef

SOP_EVALUATION_SCHEMA_ID = "sop_evaluation"
SOP_EVALUATION_SCHEMA_VERSION = "1.0.0"
SUPPORTED_SOP_EVALUATION_VERSIONS = frozenset({SOP_EVALUATION_SCHEMA_VERSION})


class RequirementResult(_FrozenModel):
    requirement_ref: RequirementRef
    binding: FactBinding


class PredicateResult(_FrozenModel):
    node_path: NodePath
    result: Truth
    requirement_refs: RequirementRefs
    source_refs: SourceRefs
    reason_code: Literal[
        "LITERAL_VALUE",
        "KNOWN_EQUAL",
        "KNOWN_NOT_EQUAL",
        "UNKNOWN_FACT",
        "MISSING_FACT",
        "CONFLICTED_FACT",
        "ALL_RESULT",
        "ANY_RESULT",
        "NOT_RESULT",
    ]
    reason: NonBlankText


class AuthorityResult(_FrozenModel):
    requirement_ref: RequirementRef
    result: Truth


class TransitionResult(_FrozenModel):
    transition_id: StableId
    predicate_results: Annotated[tuple[PredicateResult, ...], Field(min_length=1)]
    predicate_result: Truth
    result: Truth
    reason_code: Literal["MANDATORY_UNKNOWN", "STEP_NOT_PERMITTED", "CONDITION_RESULT"]
    reason: NonBlankText


class StepResult(_FrozenModel):
    step_ref: StepRef
    predicate_results: Annotated[tuple[PredicateResult, ...], Field(min_length=1)]
    predicate_result: Truth
    authority_results: Annotated[tuple[AuthorityResult, ...], AfterValidator(reject_duplicates)]
    mandatory_guard: RequirementRefs
    applicability: Literal["applicable", "not_applicable", "unknown"]
    reason_code: Literal["MANDATORY_UNKNOWN", "PREDICATE_UNKNOWN", "NOT_PERMITTED", "APPLICABLE"]
    reason: NonBlankText
    transition_results: Annotated[tuple[TransitionResult, ...], AfterValidator(reject_duplicates)]


class MissingProposal(_FrozenModel):
    requirement_ref: RequirementRef
    missing_information_id: StableId
    question: NonBlankText
    required_by: NonBlankText
    candidate_source_or_tool_ids: Annotated[tuple[StableId, ...], AfterValidator(reject_duplicates)]


class SopEvaluation(_FrozenModel):
    schema_id: Literal["sop_evaluation"]
    schema_version: Literal["1.0.0"]
    evaluation_id: StableId
    evaluator_rules_version: Literal["sop-applicability-r1"]
    input: EvaluationInput
    requirement_results: Annotated[tuple[RequirementResult, ...], AfterValidator(reject_duplicates)]
    step_results: Annotated[tuple[StepResult, ...], AfterValidator(reject_duplicates)]
    missing_item_links: Annotated[tuple[ItemBinding, ...], AfterValidator(reject_duplicates)]
    missing_item_proposals: Annotated[
        tuple[MissingProposal, ...], AfterValidator(reject_duplicates)
    ]

    @model_validator(mode="after")
    def _inspection_consistency(self) -> Self:
        # The validator checks only claims carried by this document. Declaration,
        # retained-state and authenticated-source checks are separate entry points.
        from incident_platform.contracts.errors import raise_violations
        from incident_platform.sop.evaluation_invariants import inspection_violations

        raise_violations(inspection_violations(self))
        return self
