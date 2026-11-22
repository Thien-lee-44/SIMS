"""Shared StateBinding claims and explicit retained-state identity integrity checks.

A matching binding authenticates neither source provenance nor operator authority.
The nested wire shape does not register another IncidentState schema or reader.
"""

from collections.abc import Mapping
from dataclasses import asdict
from typing import Annotated, Literal, cast

from pydantic import BaseModel, ConfigDict, JsonValue, StrictStr, StringConstraints, ValidationError

from incident_platform.contracts.envelope import check_envelope
from incident_platform.contracts.errors import ContractViolation, violations_from_pydantic
from incident_platform.contracts.fields import StableId, StateVersion
from incident_platform.contracts.source_snapshot import SourceSnapshotError, source_snapshot
from incident_platform.state.canonical import hash_incident_state
from incident_platform.state.loader import IncidentStateValidationError, parse_incident_state
from incident_platform.state.model import IncidentState

Sha256Digest = Annotated[
    StrictStr, StringConstraints(min_length=64, max_length=64, pattern=r"^[0-9a-f]{64}$")
]


class _BindingModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")


class StateHashRef(_BindingModel):
    value: Sha256Digest
    hash_algorithm: Literal["sha-256"]
    canonicalization_id: Literal["plan04-jcs-rfc8785-v1"]


class StateBinding(_BindingModel):
    schema_id: Literal["incident_state"]
    schema_version: Literal["1.0.0"]
    run_id: StableId
    incident_id: StableId
    state_version: StateVersion
    state_hash: StateHashRef


class StateBindingValidationError(IncidentStateValidationError):
    """Rejection of a nested StateBinding claim, not a new artifact family."""


def parse_state_binding(claim: object) -> StateBinding:
    """Inspect a strict binding shape; no retained state or provenance is inferred."""
    document = _snapshot(claim)
    if not isinstance(document, Mapping):
        raise StateBindingValidationError(
            (ContractViolation("NOT_AN_OBJECT", (), "expected a StateBinding object"),)
        )
    check_envelope(document, "incident_state", frozenset({"1.0.0"}))
    try:
        return StateBinding.model_validate(document)
    except ValidationError as exc:
        raise StateBindingValidationError(tuple(violations_from_pydantic(exc))) from exc


def dump_state_binding(claim: StateBinding) -> dict[str, JsonValue]:
    """Reject unchecked extras before serialization of a nested binding."""
    if not isinstance(claim, StateBinding):
        raise TypeError("dump_state_binding needs a StateBinding")
    return cast(dict[str, JsonValue], parse_state_binding(claim).model_dump(mode="json"))


def bind_incident_state(retained_state: object) -> StateBinding:
    """Revalidate supplied retained state and compute its existing three-field hash."""
    state = _read_retained_state(retained_state)
    return parse_state_binding(
        {
            "schema_id": state.schema_id,
            "schema_version": state.schema_version,
            "run_id": state.run_id,
            "incident_id": state.incident_id,
            "state_version": state.state_version,
            "state_hash": asdict(hash_incident_state(state)),
        }
    )


def verify_state_binding(claim: object, retained_state: object) -> StateBinding:
    """Check identity integrity against explicitly supplied state, not authenticity."""
    parsed = parse_state_binding(claim)
    expected = bind_incident_state(retained_state)
    if parsed != expected:
        raise StateBindingValidationError(
            (
                ContractViolation(
                    "INPUT_IDENTITY_MISMATCH", (), "binding does not match supplied retained state"
                ),
            )
        )
    return parsed


def _read_retained_state(retained_state: object) -> IncidentState:
    return parse_incident_state(_snapshot(retained_state))


def _snapshot(value: object) -> object:
    try:
        return source_snapshot(value)
    except SourceSnapshotError as exc:
        raise StateBindingValidationError(exc.violations) from exc
