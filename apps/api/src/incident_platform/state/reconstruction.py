"""Target-complete reconstruction using independently installed committed history.

The application selects the source. This service checks its returned artifacts;
it cannot authenticate an arbitrary source or manufacture committed provenance.
"""

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import NoReturn, Protocol

from pydantic import TypeAdapter, ValidationError

from incident_platform.contracts.envelope import EnvelopeError
from incident_platform.contracts.errors import ContractViolation, violations_from_pydantic
from incident_platform.contracts.fields import StableId
from incident_platform.contracts.strict_json import InvalidJsonError
from incident_platform.state.binding import StateBinding, parse_state_binding
from incident_platform.state.delta import (
    StateDelta,
    StateDeltaValidationError,
    revalidate_state_delta,
)
from incident_platform.state.loader import IncidentStateValidationError
from incident_platform.state.replay import ReplayResult, StateReplayError, replay_state_deltas
from incident_platform.state.snapshot import (
    DeltaSnapshotCheckpoint,
    SnapshotCheckpoint,
    SnapshotDeltaContract,
    StateSnapshot,
    StateSnapshotValidationError,
    load_state_snapshot_json,
)
from incident_platform.state.snapshot_canonical import StateSnapshotHash, hash_state_snapshot

_ID = TypeAdapter(StableId)


@dataclass(frozen=True)
class CommittedSnapshotRecord:
    """Retained bytes and independently established committed anchor, not wire trust."""

    snapshot_json: bytes
    snapshot_hash: StateSnapshotHash
    state_binding: StateBinding
    delta_contract: SnapshotDeltaContract
    checkpoint: SnapshotCheckpoint


class CommittedHistoryUnavailable(RuntimeError):
    """An expected trusted-source availability failure; no untrusted fallback."""


class CommittedHistorySource(Protocol):
    """Application-owned authoritative retention, never selected by a request.

    The implementation establishes committed-prefix provenance and delta-ID
    uniqueness over the complete prefix and suffix. Empty candidates mean absent;
    incompatible candidates are returned together, never first/latest-selected.
    """

    def snapshot_records(self, snapshot_id: str) -> Sequence[CommittedSnapshotRecord]: ...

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
    except (IncidentStateValidationError, StateSnapshotValidationError, StateDeltaValidationError) as exc:
        raise StateReplayError(tuple(
            ContractViolation(v.code, (*location, *v.loc), v.message) for v in exc.violations
        )) from exc
    except EnvelopeError as exc:
        field = "schema_id" if exc.code.value == "UNKNOWN_SCHEMA_ID" else "schema_version"
        raise StateReplayError((ContractViolation(
            exc.code.value, (*location, field), "invalid retained schema envelope"
        ),)) from exc
    except InvalidJsonError as exc:
        raise StateReplayError((ContractViolation(exc.code, location, exc.message),)) from exc


def _retained_snapshot(
    snapshot_id: str, records: Sequence[CommittedSnapshotRecord]
) -> StateSnapshot:
    if not records:
        _reject("SNAPSHOT_TRUST_UNAVAILABLE", ("snapshot_id",), "no committed snapshot")
    selected: StateSnapshot | None = None
    selected_hash: StateSnapshotHash | None = None
    for index, record in enumerate(records):
        with _at(("snapshots", index)):
            snapshot = load_state_snapshot_json(record.snapshot_json)
            actual_hash = hash_state_snapshot(snapshot)
        with _at(("snapshots", index, "state_binding")):
            anchor_binding = parse_state_binding(record.state_binding)
        if snapshot.snapshot_id != snapshot_id or (
            actual_hash != record.snapshot_hash
            or snapshot.state_binding != anchor_binding
            or snapshot.delta_contract != record.delta_contract
            or snapshot.checkpoint != record.checkpoint
        ):
            _reject(
                "UNTRUSTED_SNAPSHOT", ("snapshots", index), "committed anchor mismatch"
            )
        if selected_hash is not None and actual_hash != selected_hash:
            _reject(
                "SNAPSHOT_TRUST_AMBIGUOUS", ("snapshot_id",), "incompatible committed snapshots"
            )
        selected, selected_hash = snapshot, actual_hash
    assert selected is not None
    return selected


def _checkpoint(snapshot: StateSnapshot, candidates: Sequence[StateDelta]) -> None:
    checkpoint = snapshot.checkpoint
    assert isinstance(checkpoint, DeltaSnapshotCheckpoint)
    if not candidates:
        _reject("SNAPSHOT_TRUST_UNAVAILABLE", ("checkpoint",), "no committed checkpoint delta")
    selected: StateDelta | None = None
    binding = snapshot.state_binding
    for index, candidate in enumerate(candidates):
        with _at(("checkpoint", index)):
            delta = revalidate_state_delta(candidate)
        if selected is not None and delta != selected:
            _reject(
                "SNAPSHOT_TRUST_AMBIGUOUS", ("checkpoint",), "incompatible checkpoint deltas"
            )
        if (
            delta.delta_id != checkpoint.delta_id
            or delta.run_id != binding.run_id
            or delta.incident_id != binding.incident_id
            or delta.from_state_version != binding.state_version - 1
            or delta.to_state_version != binding.state_version
            or delta.transition_rules_version != snapshot.delta_contract.transition_rules_version
        ):
            _reject(
                "SNAPSHOT_CHECKPOINT_MISMATCH",
                ("checkpoint", index),
                "retained delta differs from snapshot checkpoint",
            )
        selected = delta


class StateReconstructionService:
    """Read-only reconstruction; installed source provenance remains an app duty."""

    def __init__(self, source: CommittedHistorySource) -> None:
        self._source = source

    def reconstruct(self, snapshot_id: str, target: StateBinding) -> ReplayResult:
        try:
            checked_id = _ID.validate_python(snapshot_id)
        except ValidationError as exc:
            raise StateReplayError(tuple(
                ContractViolation(v.code, ("snapshot_id", *v.loc), v.message)
                for v in violations_from_pydantic(exc)
            )) from None
        with _at(("target",)):
            checked_target = parse_state_binding(target)
        try:
            snapshot = _retained_snapshot(
                checked_id, self._source.snapshot_records(checked_id)
            )
            root = snapshot.state_binding
            if checked_target.run_id != root.run_id:
                _reject("RUN_ID_MISMATCH", ("target", "run_id"), "target crosses run scope")
            if checked_target.incident_id != root.incident_id:
                _reject(
                    "INCIDENT_ID_MISMATCH", ("target", "incident_id"), "target crosses incident"
                )
            if checked_target.state_version < root.state_version:
                _reject("REPLAY_TARGET_BEFORE_ROOT", ("target",), "target precedes root")
            if isinstance(snapshot.checkpoint, DeltaSnapshotCheckpoint):
                _checkpoint(
                    snapshot,
                    self._source.checkpoint_deltas(root, snapshot.checkpoint.delta_id),
                )
            result = replay_state_deltas(
                snapshot.state, self._source.suffix_deltas(root, checked_target)
            )
        except CommittedHistoryUnavailable:
            _reject("SNAPSHOT_TRUST_UNAVAILABLE", (), "committed history unavailable")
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
            result.state_hash.canonicalization_id,
        ) != (
            checked_target.state_hash.value,
            checked_target.state_hash.hash_algorithm,
            checked_target.state_hash.canonicalization_id,
        ):
            _reject("REPLAY_HASH_MISMATCH", ("target", "state_hash"), "target hash mismatch")
        return result
