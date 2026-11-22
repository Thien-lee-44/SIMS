"""Strict exact-version SOP source reading and detached export."""

from collections.abc import Mapping
from typing import cast

from pydantic import BaseModel, JsonValue, ValidationError

from incident_platform.contracts.envelope import check_envelope
from incident_platform.contracts.errors import (
    ArtifactRejectedError,
    ContractViolation,
    violations_from_pydantic,
)
from incident_platform.contracts.source_snapshot import SourceSnapshotError, source_snapshot
from incident_platform.contracts.strict_json import (
    find_json_value_problem,
    strict_json_loads,
)
from incident_platform.sop.model import (
    SOP_DEFINITION_SCHEMA_ID,
    SUPPORTED_SOP_DEFINITION_SCHEMA_VERSIONS,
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
        artifact = _model_source_snapshot(artifact)
    if not isinstance(artifact, Mapping):
        raise SopValidationError(
            (ContractViolation("NOT_AN_OBJECT", (), "expected a SOP JSON object"),)
        )
    check_envelope(
        artifact, SOP_DEFINITION_SCHEMA_ID, SUPPORTED_SOP_DEFINITION_SCHEMA_VERSIONS
    )
    problem = find_json_value_problem(artifact)
    if problem is not None:
        raise SopValidationError((ContractViolation("INVALID_JSON_VALUE", (), problem),))
    try:
        return SopDefinition.model_validate(artifact)
    except ValidationError as exc:
        raise SopValidationError(tuple(violations_from_pydantic(exc))) from exc


def load_sop_definition_json(raw: str | bytes) -> SopDefinition:
    """Decode untrusted JSON with duplicate-key, finite-number and depth protection."""
    return parse_sop_definition(strict_json_loads(raw))


def dump_sop_definition(definition: SopDefinition) -> dict[str, JsonValue]:
    """Return detached JSON values after exact-envelope and nested-value revalidation."""
    if not isinstance(definition, SopDefinition):
        raise TypeError("dump_sop_definition needs a SopDefinition")
    validated = parse_sop_definition(definition)
    return cast(dict[str, JsonValue], validated.model_dump(mode="json"))


def parse_requirement_ref(reference: object) -> RequirementRef:
    """Read a nested requirement identity; this is not an independent artifact family."""
    if isinstance(reference, RequirementRef):
        reference = _model_source_snapshot(reference)
    try:
        return RequirementRef.model_validate(reference)
    except ValidationError as exc:
        raise SopValidationError(tuple(violations_from_pydantic(exc))) from exc


def _model_source_snapshot(model: BaseModel) -> dict[str, object]:
    try:
        return cast(dict[str, object], source_snapshot(model))
    except SourceSnapshotError as exc:
        raise SopValidationError(exc.violations) from exc
