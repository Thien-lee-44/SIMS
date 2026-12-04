"""Identify and check the saved state used by a request.

The app must also check the source of the state and the operator's permissions.
"""

from collections.abc import Mapping
from dataclasses import asdict
from typing import Annotated, cast

from pydantic import BaseModel, ConfigDict, JsonValue, StrictStr, StringConstraints, ValidationError

from incident_platform.contracts.artifact_references import JsonFormat, Sha256Algorithm
from incident_platform.contracts.errors import (
    INPUT_IDENTITY_MISMATCH,
    NOT_AN_OBJECT,
    ContractViolation,
    violations_from_pydantic,
)
from incident_platform.contracts.fields import StableId, StateVersion
from incident_platform.contracts.source_copy import SourceCopyError, copy_source_values
from incident_platform.state.json_bytes import hash_incident_state
from incident_platform.state.loader import IncidentStateValidationError, parse_incident_state
from incident_platform.state.model import IncidentState, IncidentStateKind

Sha256Digest = Annotated[
    StrictStr, StringConstraints(min_length=64, max_length=64, pattern=r"^[0-9a-f]{64}$")
]


class _BindingModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")


class StateHashRef(_BindingModel):
    value: Sha256Digest
    hash_algorithm: Sha256Algorithm
    json_format: JsonFormat


class StateBinding(_BindingModel):
    schema_id: IncidentStateKind
    run_id: StableId
    incident_id: StableId
    state_version: StateVersion
    state_hash: StateHashRef


class StateBindingValidationError(IncidentStateValidationError):
    """The reference to the saved state failed its checks."""


def parse_state_binding(claim: object) -> StateBinding:
    """Check the fields that identify the source state."""
    document = _copy_state_input(claim)
    if not isinstance(document, Mapping):
        raise StateBindingValidationError(
            (ContractViolation(NOT_AN_OBJECT, (), "expected a StateBinding object"),)
        )
    try:
        return StateBinding.model_validate(document)
    except ValidationError as exc:
        raise StateBindingValidationError(tuple(violations_from_pydantic(exc))) from exc


def dump_state_binding(claim: StateBinding) -> dict[str, JsonValue]:
    """Check all fields of the state reference before writing JSON."""
    if not isinstance(claim, StateBinding):
        raise TypeError("dump_state_binding needs a StateBinding")
    return cast(dict[str, JsonValue], parse_state_binding(claim).model_dump(mode="json"))


def bind_incident_state(saved_state: object) -> StateBinding:
    """Check the saved state and calculate the hash used in its reference."""
    state = _read_saved_state(saved_state)
    return parse_state_binding(
        {
            "schema_id": state.schema_id,
            "run_id": state.run_id,
            "incident_id": state.incident_id,
            "state_version": state.state_version,
            "state_hash": asdict(hash_incident_state(state)),
        }
    )


def verify_state_binding(claim: object, saved_state: object) -> StateBinding:
    """Check that the reference matches the supplied state."""
    parsed = parse_state_binding(claim)
    expected = bind_incident_state(saved_state)
    if parsed != expected:
        raise StateBindingValidationError(
            (
                ContractViolation(
                    INPUT_IDENTITY_MISMATCH, (), "binding does not match supplied saved state"
                ),
            )
        )
    return parsed


def _read_saved_state(saved_state: object) -> IncidentState:
    return parse_incident_state(_copy_state_input(saved_state))


def _copy_state_input(value: object) -> object:
    try:
        return copy_source_values(value)
    except SourceCopyError as exc:
        raise StateBindingValidationError(exc.violations) from exc
