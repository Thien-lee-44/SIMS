"""Read and write checked procedure definitions."""

from collections.abc import Mapping
from typing import cast

from pydantic import BaseModel, JsonValue, ValidationError

from incident_platform.contracts.errors import (
    INVALID_JSON_VALUE,
    NOT_AN_OBJECT,
    ArtifactRejectedError,
    ContractViolation,
    violations_from_pydantic,
)
from incident_platform.contracts.source_copy import SourceCopyError, copy_source_values
from incident_platform.contracts.strict_json import (
    find_json_value_problem,
    strict_json_loads,
)
from incident_platform.sop.definition_model import (
    SOP_DEFINITION_SCHEMA_ID,
    RequirementRef,
    SopDefinition,
)


class SopValidationError(ArtifactRejectedError):
    """Structured SOP source or requirement-reference rejection."""

    def __init__(self, violations: tuple[ContractViolation, ...]) -> None:
        super().__init__(f"{len(violations)} SOP validation violation(s)")
        self.violations = violations

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_id": SOP_DEFINITION_SCHEMA_ID,
            "violations": [violation.to_dict() for violation in self.violations],
        }


def parse_sop_definition(artifact: object) -> SopDefinition:
    """Read the exact registered source, including revalidation of existing models."""
    if isinstance(artifact, SopDefinition):
        artifact = _copy_model_fields(artifact)
    if not isinstance(artifact, Mapping):
        raise SopValidationError(
            (ContractViolation(NOT_AN_OBJECT, (), "expected a SOP JSON object"),)
        )
    problem = find_json_value_problem(artifact)
    if problem is not None:
        raise SopValidationError((ContractViolation(INVALID_JSON_VALUE, (), problem),))
    try:
        return SopDefinition.model_validate(artifact)
    except ValidationError as exc:
        raise SopValidationError(tuple(violations_from_pydantic(exc))) from exc


def load_sop_definition_json(raw: str | bytes) -> SopDefinition:
    """Read JSON with checks for repeated keys, invalid numbers and too many nested levels."""
    return parse_sop_definition(strict_json_loads(raw))


def dump_sop_definition(definition: SopDefinition) -> dict[str, JsonValue]:
    """Check the definition and return a separate copy of its JSON values."""
    if not isinstance(definition, SopDefinition):
        raise TypeError("dump_sop_definition needs a SopDefinition")
    validated = parse_sop_definition(definition)
    return cast(dict[str, JsonValue], validated.model_dump(mode="json"))


def parse_requirement_ref(reference: object) -> RequirementRef:
    """Read the fields that point to a procedure requirement."""
    if isinstance(reference, RequirementRef):
        reference = _copy_model_fields(reference)
    try:
        return RequirementRef.model_validate(reference)
    except ValidationError as exc:
        raise SopValidationError(tuple(violations_from_pydantic(exc))) from exc


def _copy_model_fields(model: BaseModel) -> dict[str, object]:
    try:
        return cast(dict[str, object], copy_source_values(model))
    except SourceCopyError as exc:
        raise SopValidationError(exc.violations) from exc
