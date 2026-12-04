"""Define case procedures that check location facts."""

from collections.abc import Mapping
from typing import Annotated, Final, Literal, Self

from pydantic import AfterValidator, Field, StrictBool, model_validator

from incident_platform.contracts.artifact_references import (
    JSON_FORMAT_RFC8785,
    SHA256_ALGORITHM,
    ArtifactHash,
)
from incident_platform.contracts.errors import NOT_AN_OBJECT
from incident_platform.contracts.fields import StableId, reject_duplicates
from incident_platform.contracts.raw_evidence import RawRecord, RawSourceError, raw_record_digest
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.contracts.text import NonBlankText
from incident_platform.sop.definition_model import (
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


CaseProcedureRequirement = SopRequirement | LocationRequirement


class CaseProcedureStep(RawRecord):
    step_id: StableId
    description: NonBlankText
    requirements: tuple[CaseProcedureRequirement, ...]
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
        nodes_to_check = [self.applicability, *(t.condition for t in self.transitions)]
        while nodes_to_check:
            node = nodes_to_check.pop()
            if isinstance(node, EqualsPredicate):
                requirement = requirements.get(node.requirement_id)
                if requirement is None:
                    raise ValueError("condition names a requirement outside this step")
                value_type = requirement.value_type
                if isinstance(value_type, BooleanValueType):
                    if type(node.expected) is not bool:
                        raise ValueError("predicate expected value is not boolean")
                elif (
                    type(node.expected) is not str or node.expected not in value_type.allowed_values
                ):
                    raise ValueError("predicate expected value outside declared vocabulary")
            elif isinstance(node, CompoundPredicate):
                nodes_to_check.extend(node.operands)
            elif isinstance(node, NotPredicate):
                nodes_to_check.append(node.operand)
        return self


class CaseSourceProcedure(RawRecord):
    schema_id: Literal["case_procedure"]
    sop_id: StableId
    step_set: StableId
    incident_family: Literal["fire_smoke", "equipment_utility"]
    title: NonBlankText
    description: NonBlankText
    sources: Annotated[tuple[SourceCitation, ...], Field(min_length=1)]
    steps: Annotated[tuple[CaseProcedureStep, ...], Field(min_length=1)]

    @model_validator(mode="after")
    def _references(self) -> Self:
        ids = {s.step_id for s in self.steps}
        if len(ids) != len(self.steps):
            raise ValueError("duplicate SOP step identity")
        if any(t.target_step_id not in ids for s in self.steps for t in s.transitions):
            raise ValueError("transition target not in SOP")
        return self


CASE_PROCEDURE_KIND: Final = "case_procedure"
CASE_PROCEDURE_HASH_FIELDS_ID = "case_procedure_document"


class CaseProcedureRef(RawRecord):
    schema_id: Literal["case_procedure"]
    sop_id: StableId
    step_set: StableId
    artifact_hash: ArtifactHash

    @model_validator(mode="after")
    def _check_definition_hash(self) -> Self:
        if self.artifact_hash.hash_fields != CASE_PROCEDURE_HASH_FIELDS_ID:
            raise ValueError("SOP reference uses the wrong hash rule")
        return self


def load_case_source_procedure(raw: str | bytes) -> CaseSourceProcedure:
    document = strict_json_loads(raw)
    if not isinstance(document, Mapping):
        raise RawSourceError(NOT_AN_OBJECT, "artifact must be a JSON object")
    return CaseSourceProcedure.model_validate(document)


def case_procedure_reference(sop: CaseSourceProcedure) -> CaseProcedureRef:
    checked = CaseSourceProcedure.model_validate(sop)
    return CaseProcedureRef(
        schema_id=CASE_PROCEDURE_KIND,
        sop_id=checked.sop_id,
        step_set=checked.step_set,
        artifact_hash=ArtifactHash(
            value=raw_record_digest(checked),
            hash_algorithm=SHA256_ALGORITHM,
            json_format=JSON_FORMAT_RFC8785,
            hash_fields=CASE_PROCEDURE_HASH_FIELDS_ID,
        ),
    )
