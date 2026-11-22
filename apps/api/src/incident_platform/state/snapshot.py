"""Integrity-valid state_snapshot@1.0.0; never committed-history trust."""

from collections.abc import Mapping
from typing import Annotated, Literal, Self, cast

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    ValidationError,
    field_validator,
    model_validator,
)

from incident_platform.contracts.envelope import EnvelopeError, check_envelope
from incident_platform.contracts.errors import (
    ArtifactRejectedError,
    ContractViolation,
    raise_violations,
    violations_from_pydantic,
)
from incident_platform.contracts.fields import StableId
from incident_platform.contracts.source_snapshot import SourceSnapshotError, source_snapshot
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.contracts.timestamps import UtcTimestamp
from incident_platform.state.binding import (
    StateBinding,
    StateBindingValidationError,
    bind_incident_state,
    parse_state_binding,
)
from incident_platform.state.delta import (
    STATE_DELTA_SCHEMA_ID,
    SUPPORTED_STATE_DELTA_SCHEMA_VERSIONS,
)
from incident_platform.state.loader import IncidentStateValidationError, parse_incident_state
from incident_platform.state.model import IncidentState
from incident_platform.state.transition import TRANSITION_RULES_VERSION

STATE_SNAPSHOT_SCHEMA_ID = "state_snapshot"
STATE_SNAPSHOT_SCHEMA_VERSION = "1.0.0"
SUPPORTED_STATE_SNAPSHOT_SCHEMA_VERSIONS = frozenset({STATE_SNAPSHOT_SCHEMA_VERSION})


class _SnapshotModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")

    @model_validator(mode="before")
    @classmethod
    def _preserve_source(cls, value: object) -> object:
        try:
            return source_snapshot(value)
        except SourceSnapshotError as exc:
            raise_violations(exc.violations)
            raise AssertionError("source rejection must raise") from exc


class SnapshotDeltaContract(_SnapshotModel):
    schema_id: Literal["state_delta"]
    schema_version: Literal["1.0.0"]
    transition_rules_version: StableId

    @model_validator(mode="before")
    @classmethod
    def _check_envelope(cls, value: object) -> object:
        if isinstance(value, Mapping):
            try:
                check_envelope(value, STATE_DELTA_SCHEMA_ID, SUPPORTED_STATE_DELTA_SCHEMA_VERSIONS)
            except EnvelopeError as exc:
                raise_violations([ContractViolation(exc.code.value, (), str(exc))])
        return value

    @field_validator("transition_rules_version")
    @classmethod
    def _check_rules(cls, value: str) -> str:
        if value != TRANSITION_RULES_VERSION:
            raise_violations(
                [
                    ContractViolation(
                        "UNSUPPORTED_TRANSITION_RULES", (), "unsupported snapshot transition rules"
                    )
                ]
            )
        return value


class InitialSnapshotCheckpoint(_SnapshotModel):
    kind: Literal["initial"]


class DeltaSnapshotCheckpoint(_SnapshotModel):
    kind: Literal["delta"]
    delta_id: StableId


SnapshotCheckpoint = Annotated[
    InitialSnapshotCheckpoint | DeltaSnapshotCheckpoint, Field(discriminator="kind")
]


class StateSnapshot(_SnapshotModel):
    """Complete capture with checked identity integrity, not an authenticated root."""

    schema_id: Literal["state_snapshot"]
    schema_version: Literal["1.0.0"]
    snapshot_id: StableId
    captured_at: UtcTimestamp
    state_binding: StateBinding
    delta_contract: SnapshotDeltaContract
    checkpoint: SnapshotCheckpoint
    state: IncidentState

    @field_validator("state_binding", mode="before")
    @classmethod
    def _read_binding(cls, value: object) -> StateBinding:
        try:
            return parse_state_binding(value)
        except StateBindingValidationError as exc:
            raise_violations(exc.violations)
            raise AssertionError("binding rejection must raise") from exc
        except EnvelopeError as exc:
            raise_violations([ContractViolation(exc.code.value, (), str(exc))])
            raise AssertionError("envelope rejection must raise") from exc

    @field_validator("state", mode="before")
    @classmethod
    def _read_state(cls, value: object) -> IncidentState:
        try:
            return parse_incident_state(value)
        except IncidentStateValidationError as exc:
            raise_violations(exc.violations)
            raise AssertionError("state rejection must raise") from exc
        except EnvelopeError as exc:
            raise_violations([ContractViolation(exc.code.value, (), str(exc))])
            raise AssertionError("envelope rejection must raise") from exc

    @model_validator(mode="after")
    def _check_integrity(self) -> Self:
        expected = bind_incident_state(self.state)
        violations = [
            ContractViolation(
                "SNAPSHOT_STATE_BINDING_MISMATCH",
                ("state_binding", field),
                "binding differs from embedded State",
            )
            for field in ("schema_id", "schema_version", "run_id", "incident_id", "state_version")
            if getattr(self.state_binding, field) != getattr(expected, field)
        ]
        if self.state_binding.state_hash != expected.state_hash:
            violations.append(
                ContractViolation(
                    "SNAPSHOT_STATE_HASH_MISMATCH",
                    ("state_binding", "state_hash"),
                    "binding hash differs from embedded State",
                )
            )
        if (self.state.state_version == 0) != isinstance(
            self.checkpoint, InitialSnapshotCheckpoint
        ):
            violations.append(
                ContractViolation(
                    "SNAPSHOT_CHECKPOINT_MISMATCH",
                    ("checkpoint",),
                    "checkpoint tag does not match State version",
                )
            )
        raise_violations(violations)
        return self


class StateSnapshotValidationError(ArtifactRejectedError):
    def __init__(self, violations: tuple[ContractViolation, ...]) -> None:
        super().__init__(f"{len(violations)} State snapshot validation violation(s)")
        self.violations = violations

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_id": STATE_SNAPSHOT_SCHEMA_ID,
            "violations": [v.to_dict() for v in self.violations],
        }


def parse_state_snapshot(artifact: object) -> StateSnapshot:
    """Revalidate original attributes before serialization; integrity grants no trust."""
    try:
        document = source_snapshot(artifact)
    except SourceSnapshotError as exc:
        raise StateSnapshotValidationError(exc.violations) from exc
    if not isinstance(document, Mapping):
        raise StateSnapshotValidationError(
            (ContractViolation("NOT_AN_OBJECT", (), "expected a State snapshot object"),)
        )
    check_envelope(document, STATE_SNAPSHOT_SCHEMA_ID, SUPPORTED_STATE_SNAPSHOT_SCHEMA_VERSIONS)
    try:
        return StateSnapshot.model_validate(document)
    except ValidationError as exc:
        raise StateSnapshotValidationError(tuple(violations_from_pydantic(exc))) from exc


def load_state_snapshot_json(raw: str | bytes) -> StateSnapshot:
    return parse_state_snapshot(strict_json_loads(raw))


def dump_state_snapshot(snapshot: StateSnapshot) -> dict[str, JsonValue]:
    """Return detached validated JSON values, never silently discard source extras."""
    if not isinstance(snapshot, StateSnapshot):
        raise TypeError("dump_state_snapshot needs a StateSnapshot")
    return cast(dict[str, JsonValue], parse_state_snapshot(snapshot).model_dump(mode="json"))
