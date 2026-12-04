"""Read and write supported saved incident state records."""

from collections.abc import Mapping
from typing import cast

from pydantic import JsonValue, ValidationError

from incident_platform.contracts.errors import (
    NOT_AN_OBJECT,
    ArtifactRejectedError,
    ContractViolation,
    violations_from_pydantic,
)
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.state.model import (
    INCIDENT_STATE_KIND,
    IncidentState,
    initial_state_violations,
)


class IncidentStateValidationError(ArtifactRejectedError):
    """Structured validation error for an ``incident_state`` document."""

    def __init__(self, violations: tuple[ContractViolation, ...]) -> None:
        super().__init__(f"{len(violations)} incident-state validation violation(s)")
        self.violations = violations

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_id": INCIDENT_STATE_KIND,
            "violations": [violation.to_dict() for violation in self.violations],
        }


def parse_incident_state(artifact: object) -> IncidentState:
    """Check every field of the incident state."""
    if not isinstance(artifact, Mapping):
        raise IncidentStateValidationError(
            (ContractViolation(NOT_AN_OBJECT, (), "expected a JSON object"),)
        )
    try:
        state = IncidentState.model_validate(artifact)
    except ValidationError as exc:
        raise IncidentStateValidationError(tuple(violations_from_pydantic(exc))) from exc
    _validate_version_zero_root(state)
    return state


def load_incident_state_json(raw: str | bytes) -> IncidentState:
    """Use the shared strict JSON decoder for untrusted state documents."""
    return parse_incident_state(strict_json_loads(raw))


def dump_incident_state(state: IncidentState) -> dict[str, JsonValue]:
    """Revalidate before export; unsafe Pydantic copy APIs can bypass validation."""
    try:
        validated = IncidentState.model_validate(state)
    except ValidationError as exc:
        raise IncidentStateValidationError(tuple(violations_from_pydantic(exc))) from exc
    _validate_version_zero_root(validated)
    return cast(dict[str, JsonValue], validated.model_dump(mode="json", exclude_none=False))


def _validate_version_zero_root(state: IncidentState) -> None:
    if state.state_version != 0:
        return
    violations = initial_state_violations(state)
    if violations:
        raise IncidentStateValidationError(tuple(violations))
