"""Read a saved state and check that its stored identity matches its contents."""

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

from incident_platform.contracts.errors import (
    NOT_AN_OBJECT,
    ArtifactRejectedError,
    ContractViolation,
    raise_violations,
    violations_from_pydantic,
)
from incident_platform.contracts.fields import StableId
from incident_platform.contracts.source_copy import SourceCopyError, copy_source_values
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.contracts.timestamps import UtcTimestamp
from incident_platform.state.binding import (
    StateBinding,
    StateBindingValidationError,
    bind_incident_state,
    parse_state_binding,
)
from incident_platform.state.change_error_codes import (
    SAVED_STATE_CHECKPOINT_MISMATCH,
    UNSUPPORTED_TRANSITION_RULES,
)
from incident_platform.state.delta import StateDeltaKind
from incident_platform.state.loader import IncidentStateValidationError, parse_incident_state
from incident_platform.state.model import IncidentState
from incident_platform.state.transition import OPEN_INCIDENT_CHANGE_RULE

type SavedStateKind = Literal["saved_incident_state"]
SAVED_STATE_KIND: SavedStateKind = "saved_incident_state"


class _SavedStateRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")

    @model_validator(mode="before")
    @classmethod
    def _copy_source_values(cls, value: object) -> object:
        try:
            return copy_source_values(value)
        except SourceCopyError as exc:
            raise_violations(exc.violations)
            raise AssertionError("source rejection must raise") from exc


class SavedStateDeltaRules(_SavedStateRecord):
    schema_id: StateDeltaKind
    change_rule: StableId

    @field_validator("change_rule")
    @classmethod
    def _check_rules(cls, value: str) -> str:
        if value != OPEN_INCIDENT_CHANGE_RULE:
            raise_violations(
                [
                    ContractViolation(
                        UNSUPPORTED_TRANSITION_RULES, (), "transition rules for the saved state are not supported"
                    )
                ]
            )
        return value


class InitialStateCheckpoint(_SavedStateRecord):
    kind: Literal["initial"]


class DeltaStateCheckpoint(_SavedStateRecord):
    kind: Literal["delta"]
    delta_id: StableId


SavedStateCheckpoint = Annotated[
    InitialStateCheckpoint | DeltaStateCheckpoint, Field(discriminator="kind")
]


class SavedIncidentState(_SavedStateRecord):
    """Save the complete state and check its hash."""

    schema_id: SavedStateKind
    saved_state_id: StableId
    saved_at: UtcTimestamp
    state_binding: StateBinding
    delta_contract: SavedStateDeltaRules
    checkpoint: SavedStateCheckpoint
    state: IncidentState

    @field_validator("state_binding", mode="before")
    @classmethod
    def _read_binding(cls, value: object) -> StateBinding:
        try:
            return parse_state_binding(value)
        except StateBindingValidationError as exc:
            raise_violations(exc.violations)
            raise AssertionError("binding rejection must raise") from exc

    @field_validator("state", mode="before")
    @classmethod
    def _read_state(cls, value: object) -> IncidentState:
        try:
            return parse_incident_state(value)
        except IncidentStateValidationError as exc:
            raise_violations(exc.violations)
            raise AssertionError("state rejection must raise") from exc

    @model_validator(mode="after")
    def _check_integrity(self) -> Self:
        expected = bind_incident_state(self.state)
        violations = [
            ContractViolation(
                "SAVED_STATE_BINDING_MISMATCH",
                ("state_binding", field),
                "binding differs from embedded State",
            )
            for field in ("schema_id", "run_id", "incident_id", "state_version")
            if getattr(self.state_binding, field) != getattr(expected, field)
        ]
        if self.state_binding.state_hash != expected.state_hash:
            violations.append(
                ContractViolation(
                    "SAVED_STATE_HASH_MISMATCH",
                    ("state_binding", "state_hash"),
                    "binding hash differs from embedded State",
                )
            )
        if (self.state.state_version == 0) != isinstance(
            self.checkpoint, InitialStateCheckpoint
        ):
            violations.append(
                ContractViolation(
                    SAVED_STATE_CHECKPOINT_MISMATCH,
                    ("checkpoint",),
                    "checkpoint tag does not match state revision",
                )
            )
        raise_violations(violations)
        return self


class SavedStateValidationError(ArtifactRejectedError):
    def __init__(self, violations: tuple[ContractViolation, ...]) -> None:
        super().__init__(f"{len(violations)} saved state error(s)")
        self.violations = violations

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_id": SAVED_STATE_KIND,
            "violations": [v.to_dict() for v in self.violations],
        }


def parse_saved_state(artifact: object) -> SavedIncidentState:
    """Copy and check the original fields of the saved state."""
    try:
        document = copy_source_values(artifact)
    except SourceCopyError as exc:
        raise SavedStateValidationError(exc.violations) from exc
    if not isinstance(document, Mapping):
        raise SavedStateValidationError(
            (ContractViolation(NOT_AN_OBJECT, (), "expected a saved state object"),)
        )
    try:
        return SavedIncidentState.model_validate(document)
    except ValidationError as exc:
        raise SavedStateValidationError(tuple(violations_from_pydantic(exc))) from exc


def load_saved_state_json(raw: str | bytes) -> SavedIncidentState:
    return parse_saved_state(strict_json_loads(raw))


def dump_saved_state(saved_state: SavedIncidentState) -> dict[str, JsonValue]:
    """Check all source fields before returning a separate copy for JSON."""
    if not isinstance(saved_state, SavedIncidentState):
        raise TypeError("dump_saved_state needs a saved incident state")
    return cast(dict[str, JsonValue], parse_saved_state(saved_state).model_dump(mode="json"))
