"""Immutable source models for the ADR 0013 SOP foundation.

This module represents authored declarations, not applicability evaluation,
source trust, authority grants or executable operating procedures.
"""

from collections.abc import Iterable
from typing import Annotated, Literal, Self

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    model_validator,
)

from incident_platform.contracts.errors import ContractViolation, raise_violations
from incident_platform.contracts.fields import StableId, reject_duplicates
from incident_platform.contracts.strict_json import MAX_SAFE_INTEGER
from incident_platform.contracts.text import NonBlankText

SOP_DEFINITION_SCHEMA_ID = "sop_definition"
SOP_DEFINITION_SCHEMA_VERSION = "1.0.0"
SUPPORTED_SOP_DEFINITION_SCHEMA_VERSIONS = frozenset({SOP_DEFINITION_SCHEMA_VERSION})

PathIndex = Annotated[StrictInt, Field(ge=0, le=MAX_SAFE_INTEGER)]
PayloadPath = Annotated[tuple[NonBlankText | PathIndex, ...], Field(min_length=1)]


class _FrozenModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")


class SourceCitation(_FrozenModel):
    source_id: StableId
    source_revision: StableId
    record_ref: NonBlankText


class BooleanValueType(_FrozenModel):
    kind: Literal["boolean"]


class EnumValueType(_FrozenModel):
    kind: Literal["enum"]
    allowed_values: Annotated[
        tuple[NonBlankText, ...], Field(min_length=1), AfterValidator(reject_duplicates)
    ]


ValueType = Annotated[BooleanValueType | EnumValueType, Field(discriminator="kind")]


class EvidenceFieldSourceSpec(_FrozenModel):
    kind: Literal["evidence_field"]
    source_id: StableId
    payload_path: PayloadPath
    value_encoding: Literal["scalar", "tagged_fact"]


class DtAttributeSourceSpec(_FrozenModel):
    kind: Literal["dt_attribute"]
    entity_id: StableId
    attribute_id: StableId


class OperatorGrantSourceSpec(_FrozenModel):
    kind: Literal["operator_grant"]
    authority_id: StableId


SourceSpec = Annotated[
    EvidenceFieldSourceSpec | DtAttributeSourceSpec | OperatorGrantSourceSpec,
    Field(discriminator="kind"),
]


class SopRequirement(_FrozenModel):
    requirement_id: StableId
    kind: Literal["evidence", "context", "authority"]
    question: NonBlankText
    required_by: NonBlankText
    mandatory: StrictBool
    value_type: ValueType
    source_specs: Annotated[
        tuple[SourceSpec, ...], Field(min_length=1), AfterValidator(reject_duplicates)
    ]
    candidate_source_or_tool_ids: Annotated[
        tuple[StableId, ...], AfterValidator(reject_duplicates)
    ]

    @model_validator(mode="after")
    def _validate_sources_and_authority(self) -> Self:
        violations: list[ContractViolation] = []
        expected_kind = {
            "evidence": "evidence_field",
            "context": "dt_attribute",
            "authority": "operator_grant",
        }[self.kind]
        evidence_addresses: dict[tuple[str, tuple[str | int, ...]], str] = {}
        for index, source in enumerate(self.source_specs):
            if source.kind != expected_kind:
                violations.append(
                    ContractViolation(
                        "INVALID_SOURCE_SPEC",
                        ("source_specs", index, "kind"),
                        "source kind does not match the declared requirement kind",
                    )
                )
            if isinstance(source, EvidenceFieldSourceSpec):
                address = (source.source_id, source.payload_path)
                previous_encoding = evidence_addresses.get(address)
                if previous_encoding is not None and previous_encoding != source.value_encoding:
                    violations.append(
                        ContractViolation(
                            "INVALID_SOURCE_SPEC",
                            ("source_specs", index, "value_encoding"),
                            "one evidence source/path cannot declare conflicting encodings",
                        )
                    )
                evidence_addresses[address] = source.value_encoding
        if self.kind == "authority":
            if not self.mandatory:
                violations.append(
                    ContractViolation(
                        "INVALID_SOURCE_SPEC", ("mandatory",), "authority requirements are mandatory"
                    )
                )
            if not isinstance(self.value_type, BooleanValueType):
                violations.append(
                    ContractViolation(
                        "INVALID_SOURCE_SPEC",
                        ("value_type",),
                        "authority requirements have boolean value type",
                    )
                )
        raise_violations(violations)
        return self


class LiteralPredicate(_FrozenModel):
    op: Literal["literal"]
    value: StrictBool


class EqualsPredicate(_FrozenModel):
    op: Literal["equals"]
    requirement_id: StableId
    expected: StrictBool | NonBlankText


class CompoundPredicate(_FrozenModel):
    op: Literal["all", "any"]
    operands: Annotated[tuple["Predicate", ...], Field(min_length=1)]


class NotPredicate(_FrozenModel):
    op: Literal["not"]
    operand: "Predicate"


Predicate = Annotated[
    LiteralPredicate | EqualsPredicate | CompoundPredicate | NotPredicate,
    Field(discriminator="op"),
]
CompoundPredicate.model_rebuild()
NotPredicate.model_rebuild()


class SopActionTemplate(_FrozenModel):
    action_template_id: StableId
    description: NonBlankText


class SopTransition(_FrozenModel):
    transition_id: StableId
    target_step_id: StableId
    condition: Predicate


class SopStep(_FrozenModel):
    step_id: StableId
    description: NonBlankText
    requirements: tuple[SopRequirement, ...]
    applicability: Predicate
    action_templates: tuple[SopActionTemplate, ...]
    transitions: tuple[SopTransition, ...]

    @model_validator(mode="after")
    def _validate_local_references(self) -> Self:
        violations = [
            *_duplicate_ids(
                (item.requirement_id for item in self.requirements),
                "requirements",
                "requirement_id",
            ),
            *_duplicate_ids(
                (item.action_template_id for item in self.action_templates),
                "action_templates",
                "action_template_id",
            ),
            *_duplicate_ids(
                (item.transition_id for item in self.transitions),
                "transitions",
                "transition_id",
            ),
        ]
        requirements = {item.requirement_id: item for item in self.requirements}
        violations.extend(_predicate_violations(self.applicability, ("applicability",), requirements))
        for index, transition in enumerate(self.transitions):
            violations.extend(
                _predicate_violations(
                    transition.condition, ("transitions", index, "condition"), requirements
                )
            )
        raise_violations(violations)
        return self


class SopDefinition(_FrozenModel):
    schema_id: Literal["sop_definition"]
    schema_version: Literal["1.0.0"]
    sop_id: StableId
    sop_data_version: StableId
    incident_family: Literal["fire_smoke", "equipment_utility"]
    title: NonBlankText
    description: NonBlankText
    provenance: Annotated[tuple[SourceCitation, ...], Field(min_length=1)]
    steps: Annotated[tuple[SopStep, ...], Field(min_length=1)]

    @model_validator(mode="after")
    def _validate_step_graph(self) -> Self:
        violations = _duplicate_ids(
            (step.step_id for step in self.steps), "steps", "step_id"
        )
        step_ids = {step.step_id for step in self.steps}
        for step_index, step in enumerate(self.steps):
            for transition_index, transition in enumerate(step.transitions):
                if transition.target_step_id not in step_ids:
                    violations.append(
                        ContractViolation(
                            "INVALID_SOP_REFERENCE",
                            ("steps", step_index, "transitions", transition_index, "target_step_id"),
                            "transition target is not a step in this exact SOP version",
                        )
                    )
        raise_violations(violations)
        return self


class RequirementRef(_FrozenModel):
    """Source-qualified identity; resolving it never evaluates or activates a need."""

    kind: Literal["sop_requirement"]
    sop_id: StableId
    sop_data_version: StableId
    step_id: StableId
    requirement_id: StableId


def _duplicate_ids(
    identifiers: Iterable[str], collection: str, identity_field: str
) -> list[ContractViolation]:
    seen: set[str] = set()
    violations: list[ContractViolation] = []
    for index, identifier in enumerate(identifiers):
        if identifier in seen:
            violations.append(
                ContractViolation(
                    "DUPLICATE_COMPONENT_ID",
                    (collection, index, identity_field),
                    "duplicate component identity in its declared scope",
                )
            )
        seen.add(identifier)
    return violations


def _predicate_violations(
    predicate: Predicate,
    loc: tuple[str | int, ...],
    requirements: dict[str, SopRequirement],
) -> list[ContractViolation]:
    violations: list[ContractViolation] = []
    pending = [(predicate, loc)]
    while pending:
        node, node_loc = pending.pop()
        if isinstance(node, EqualsPredicate):
            requirement = requirements.get(node.requirement_id)
            if requirement is None:
                violations.append(
                    ContractViolation(
                        "INVALID_REQUIREMENT_REFERENCE",
                        node_loc + ("requirement_id",),
                        "predicate requirement does not exist in its owning step",
                    )
                )
            elif isinstance(requirement.value_type, BooleanValueType):
                if not isinstance(node.expected, bool):
                    violations.append(
                        ContractViolation(
                            "INVALID_PREDICATE",
                            node_loc + ("expected",),
                            "predicate expectation does not match the boolean requirement",
                        )
                    )
            elif not isinstance(node.expected, str) or (
                node.expected not in requirement.value_type.allowed_values
            ):
                violations.append(
                    ContractViolation(
                        "INVALID_PREDICATE",
                        node_loc + ("expected",),
                        "predicate expectation is outside the requirement enum vocabulary",
                    )
                )
        elif isinstance(node, CompoundPredicate):
            pending.extend(
                (child, node_loc + ("operands", index))
                for index, child in reversed(list(enumerate(node.operands)))
            )
        elif isinstance(node, NotPredicate):
            pending.append((node.operand, node_loc + ("operand",)))
    return violations
