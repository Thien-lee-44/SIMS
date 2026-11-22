"""Exact SOP v2 source declarations (ADR 0030); v1 readers remain unchanged."""

from collections.abc import Mapping
from typing import Annotated, Literal, Self

from pydantic import AfterValidator, Field, StrictBool, model_validator

from incident_platform.contracts.artifact_references import ArtifactHash
from incident_platform.contracts.envelope import check_envelope
from incident_platform.contracts.fields import StableId, reject_duplicates
from incident_platform.contracts.raw_evidence import RawRecord, RawSourceError, raw_record_digest
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.contracts.text import NonBlankText
from incident_platform.sop.model import (
    BooleanValueType,
    CompoundPredicate,
    EnumValueType,
    EqualsPredicate,
    NotPredicate,
    Predicate,
    SopActionTemplate,
    SopRequirement,
    SopTransition,
    SourceCitation,
)


class DtLocationSourceSpec(RawRecord):
    kind: Literal["dt_location"]
    entity_id: StableId


class LocationRequirement(RawRecord):
    requirement_id: StableId
    kind: Literal["context"]
    question: NonBlankText
    required_by: NonBlankText
    mandatory: StrictBool
    value_type: EnumValueType
    source_specs: Annotated[
        tuple[DtLocationSourceSpec, ...], Field(min_length=1), AfterValidator(reject_duplicates)
    ]
    candidate_source_or_tool_ids: Annotated[tuple[StableId, ...], AfterValidator(reject_duplicates)]


RequirementV2 = SopRequirement | LocationRequirement


class SopStepV2(RawRecord):
    step_id: StableId
    description: NonBlankText
    requirements: tuple[RequirementV2, ...]
    applicability: Predicate
    action_templates: tuple[SopActionTemplate, ...]
    transitions: tuple[SopTransition, ...]

    @model_validator(mode="after")
    def _references(self) -> Self:
        for identities in (
            [r.requirement_id for r in self.requirements],
            [a.action_template_id for a in self.action_templates],
            [t.transition_id for t in self.transitions],
        ):
            if len(set(identities)) != len(identities):
                raise ValueError("duplicate component identity in step")
        requirements = {r.requirement_id: r for r in self.requirements}
        pending = [self.applicability, *(t.condition for t in self.transitions)]
        while pending:
            node = pending.pop()
            if isinstance(node, EqualsPredicate):
                requirement = requirements.get(node.requirement_id)
                if requirement is None:
                    raise ValueError("predicate names unknown local requirement")
                value_type = requirement.value_type
                if isinstance(value_type, BooleanValueType):
                    if type(node.expected) is not bool:
                        raise ValueError("predicate expected value is not boolean")
                elif (
                    type(node.expected) is not str or node.expected not in value_type.allowed_values
                ):
                    raise ValueError("predicate expected value outside declared vocabulary")
            elif isinstance(node, CompoundPredicate):
                pending.extend(node.operands)
            elif isinstance(node, NotPredicate):
                pending.append(node.operand)
        return self


class SopDefinitionV2(RawRecord):
    schema_id: Literal["sop_definition"]
    schema_version: Literal["2.0.0"]
    sop_id: StableId
    sop_data_version: StableId
    incident_family: Literal["fire_smoke", "equipment_utility"]
    title: NonBlankText
    description: NonBlankText
    provenance: Annotated[tuple[SourceCitation, ...], Field(min_length=1)]
    steps: Annotated[tuple[SopStepV2, ...], Field(min_length=1)]

    @model_validator(mode="after")
    def _references(self) -> Self:
        ids = {s.step_id for s in self.steps}
        if len(ids) != len(self.steps):
            raise ValueError("duplicate SOP step identity")
        if any(t.target_step_id not in ids for s in self.steps for t in s.transitions):
            raise ValueError("transition target not in SOP")
        return self


class SopSourceRefV2(RawRecord):
    schema_id: Literal["sop_definition"]
    schema_version: Literal["2.0.0"]
    sop_id: StableId
    sop_data_version: StableId
    artifact_hash: ArtifactHash

    @model_validator(mode="after")
    def _projection(self) -> Self:
        if self.artifact_hash.projection_id != "sop-definition-document-r2":
            raise ValueError("SOP v2 requires its exact projection")
        return self


def load_sop_definition_v2(raw: str | bytes) -> SopDefinitionV2:
    document = strict_json_loads(raw)
    if not isinstance(document, Mapping):
        raise RawSourceError("NOT_AN_OBJECT", "artifact must be a JSON object")
    check_envelope(document, "sop_definition", frozenset({"2.0.0"}))
    return SopDefinitionV2.model_validate(document)


def sop_reference_v2(sop: SopDefinitionV2) -> SopSourceRefV2:
    checked = SopDefinitionV2.model_validate(sop)
    return SopSourceRefV2(
        schema_id="sop_definition",
        schema_version="2.0.0",
        sop_id=checked.sop_id,
        sop_data_version=checked.sop_data_version,
        artifact_hash=ArtifactHash(
            value=raw_record_digest(checked),
            hash_algorithm="sha-256",
            canonicalization_id="plan04-jcs-rfc8785-v1",
            projection_id="sop-definition-document-r2",
        ),
    )
