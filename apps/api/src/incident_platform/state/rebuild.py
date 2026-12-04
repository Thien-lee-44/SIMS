"""Rebuild an exact state from committed history supplied by the application."""

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import NoReturn, Protocol

from pydantic import TypeAdapter, ValidationError

from incident_platform.contracts.errors import (
    INCIDENT_ID_MISMATCH,
    RUN_ID_MISMATCH,
    ContractViolation,
    violations_from_pydantic,
)
from incident_platform.contracts.fields import StableId
from incident_platform.contracts.strict_json import InvalidJsonError
from incident_platform.state.binding import StateBinding, parse_state_binding
from incident_platform.state.change_error_codes import (
    REPLAY_HASH_MISMATCH,
    SAVED_STATE_CHECKPOINT_MISMATCH,
)
from incident_platform.state.delta import (
    StateDelta,
    StateDeltaValidationError,
    revalidate_state_delta,
)
from incident_platform.state.loader import IncidentStateValidationError
from incident_platform.state.replay import ReplayResult, StateReplayError, replay_state_deltas
from incident_platform.state.saved_state import (
    DeltaStateCheckpoint,
    SavedIncidentState,
    SavedStateCheckpoint,
    SavedStateDeltaRules,
    SavedStateValidationError,
    load_saved_state_json,
)
from incident_platform.state.saved_state_hash import SavedStateHash, hash_saved_state

_ID = TypeAdapter(StableId)


@dataclass(frozen=True)
class CommittedSavedState:
    """Saved state bytes and the details that tie them to committed history."""

    state_bytes: bytes
    saved_state_hash: SavedStateHash
    state_binding: StateBinding
    delta_contract: SavedStateDeltaRules
    checkpoint: SavedStateCheckpoint


class CommittedHistoryUnavailable(RuntimeError):
    """The committed history source cannot supply the requested records."""


class CommittedHistorySource(Protocol):
    """The app supplies complete history with unique change IDs.

    Return all candidates so the rebuilder can reject conflicting records.
    """

    def saved_state_records(self, saved_state_id: str) -> Sequence[CommittedSavedState]: ...

    def checkpoint_deltas(
        self, binding: StateBinding, delta_id: str
    ) -> Sequence[StateDelta]: ...

    def suffix_deltas(
        self, root: StateBinding, target: StateBinding
    ) -> Sequence[StateDelta]: ...


def _reject(code: str, location: tuple[str | int, ...], message: str) -> NoReturn:
    raise StateReplayError((ContractViolation(code, location, message),))


@contextmanager
def _at(location: tuple[str | int, ...]) -> Iterator[None]:
    """Keep exact reader errors attributable to the containing service input."""
    try:
        yield
    except (IncidentStateValidationError, SavedStateValidationError, StateDeltaValidationError) as exc:
        raise StateReplayError(tuple(
            ContractViolation(v.code, (*location, *v.loc), v.message) for v in exc.violations
        )) from exc
    except InvalidJsonError as exc:
        raise StateReplayError((ContractViolation(exc.code, location, exc.message),)) from exc


def _load_saved_state(
    saved_state_id: str, records: Sequence[CommittedSavedState]
) -> SavedIncidentState:
    if not records:
        _reject("SAVED_HISTORY_MISSING", ("saved_state_id",), "no committed saved state")
    selected: SavedIncidentState | None = None
    selected_hash: SavedStateHash | None = None
    for index, record in enumerate(records):
        with _at(("saved_states", index)):
            saved_state = load_saved_state_json(record.state_bytes)
            actual_hash = hash_saved_state(saved_state)
        with _at(("saved_states", index, "state_binding")):
            anchor_binding = parse_state_binding(record.state_binding)
        if saved_state.saved_state_id != saved_state_id or (
            actual_hash != record.saved_state_hash
            or saved_state.state_binding != anchor_binding
            or saved_state.delta_contract != record.delta_contract
            or saved_state.checkpoint != record.checkpoint
        ):
            _reject(
                "SAVED_STATE_HISTORY_MISMATCH", ("saved_states", index), "committed anchor mismatch"
            )
        if selected_hash is not None and actual_hash != selected_hash:
            _reject(
                "SAVED_HISTORY_CONFLICT", ("saved_state_id",), "incompatible committed saved states"
            )
        selected, selected_hash = saved_state, actual_hash
    assert selected is not None
    return selected


def _check_checkpoint(saved_state: SavedIncidentState, candidates: Sequence[StateDelta]) -> None:
    checkpoint = saved_state.checkpoint
    assert isinstance(checkpoint, DeltaStateCheckpoint)
    if not candidates:
        _reject("SAVED_HISTORY_MISSING", ("checkpoint",), "no committed checkpoint delta")
    selected: StateDelta | None = None
    binding = saved_state.state_binding
    for index, candidate in enumerate(candidates):
        with _at(("checkpoint", index)):
            delta = revalidate_state_delta(candidate)
        if selected is not None and delta != selected:
            _reject(
                "SAVED_HISTORY_CONFLICT", ("checkpoint",), "incompatible checkpoint deltas"
            )
        if (
            delta.delta_id != checkpoint.delta_id
            or delta.run_id != binding.run_id
            or delta.incident_id != binding.incident_id
            or delta.from_state_version != binding.state_version - 1
            or delta.to_state_version != binding.state_version
            or delta.change_rule != saved_state.delta_contract.change_rule
        ):
            _reject(
                SAVED_STATE_CHECKPOINT_MISMATCH,
                ("checkpoint", index),
                "stored delta differs from saved state checkpoint",
            )
        selected = delta


class StateRebuilder:
    """Check a saved state and apply every committed change up to the target."""

    def __init__(self, source: CommittedHistorySource) -> None:
        self._source = source

    def rebuild(self, saved_state_id: str, target: StateBinding) -> ReplayResult:
        try:
            checked_id = _ID.validate_python(saved_state_id)
        except ValidationError as exc:
            raise StateReplayError(tuple(
                ContractViolation(v.code, ("saved_state_id", *v.loc), v.message)
                for v in violations_from_pydantic(exc)
            )) from None
        with _at(("target",)):
            checked_target = parse_state_binding(target)
        try:
            saved_state = _load_saved_state(
                checked_id, self._source.saved_state_records(checked_id)
            )
            root = saved_state.state_binding
            if checked_target.run_id != root.run_id:
                _reject(RUN_ID_MISMATCH, ("target", "run_id"), "target crosses run scope")
            if checked_target.incident_id != root.incident_id:
                _reject(
                    INCIDENT_ID_MISMATCH, ("target", "incident_id"), "target crosses incident"
                )
            if checked_target.state_version < root.state_version:
                _reject("REPLAY_TARGET_BEFORE_ROOT", ("target",), "target precedes root")
            if isinstance(saved_state.checkpoint, DeltaStateCheckpoint):
                _check_checkpoint(
                    saved_state,
                    self._source.checkpoint_deltas(root, saved_state.checkpoint.delta_id),
                )
            result = replay_state_deltas(
                saved_state.state, self._source.suffix_deltas(root, checked_target)
            )
        except CommittedHistoryUnavailable:
            _reject("SAVED_HISTORY_MISSING", (), "committed history unavailable")
        if result.state.state_version != checked_target.state_version:
            code = (
                "REPLAY_TARGET_NOT_REACHED"
                if result.state.state_version < checked_target.state_version
                else "REPLAY_TARGET_EXCEEDED"
            )
            _reject(code, ("target", "state_version"), "history does not reach exact target")
        if (
            result.state_hash.value,
            result.state_hash.hash_algorithm,
            result.state_hash.json_format,
        ) != (
            checked_target.state_hash.value,
            checked_target.state_hash.hash_algorithm,
            checked_target.state_hash.json_format,
        ):
            _reject(REPLAY_HASH_MISMATCH, ("target", "state_hash"), "target hash mismatch")
        return result
