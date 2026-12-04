"""Rebuild the incident state from its saved changes.

Start from a known state and apply each later change in order. Reject
gaps, repeats and changes based on an older state.
"""

import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Literal

from incident_platform.contracts.errors import ArtifactRejectedError, ContractViolation
from incident_platform.state.change_error_codes import (
    DUPLICATE_DELTA_ID,
    REPLAY_HASH_MISMATCH,
    STALE_DELTA,
)
from incident_platform.state.delta import (
    AddConflict,
    AddMissingInformation,
    DeltaActor,
    ResolveConflict,
    ResolveMissingInformation,
    StateDelta,
    StateDeltaValidationError,
    revalidate_state_delta,
)
from incident_platform.state.json_bytes import IncidentStateHash, hash_incident_state
from incident_platform.state.model import (
    CONFLICT_RESOLVED,
    IncidentState,
    ResolutionBasis,
    initial_state_violations,
)
from incident_platform.state.transition import (
    StateTransitionError,
    _transition_validated,
    revalidate_state,
)

_SHA256_HEX = re.compile(r"[0-9a-f]{64}")
AuditKind = Literal["conflict", "missing_information"]


@dataclass(frozen=True)
class UncertaintyAudit:
    """When one conflict or missing-information item appeared and how it was resolved.

    Replay reads when the item appeared from the saved changes. The detection
    fields stay empty for an item already in the starting state. If an item was
    already resolved, the starting state gives the reason for that decision.
    """

    kind: AuditKind
    item_id: str
    detected_in_version: int | None
    detected_at: str | None
    resolved_in_version: int | None = None
    resolved_at: str | None = None
    resolved_by: DeltaActor | None = None
    resolution_basis: ResolutionBasis | None = None


@dataclass(frozen=True)
class ReplayResult:
    state: IncidentState
    state_hash: IncidentStateHash
    applied_deltas: int
    uncertainty_audit: tuple[UncertaintyAudit, ...]


class StateReplayError(ArtifactRejectedError):
    """The history cannot be replayed; nothing is returned (no partial state)."""

    def __init__(self, violations: tuple[ContractViolation, ...]) -> None:
        super().__init__(f"{len(violations)} state-replay violation(s)")
        self.violations = violations

    def to_dict(self) -> dict[str, object]:
        return {"violations": [violation.to_dict() for violation in self.violations]}


def replay_state_deltas(
    initial: IncidentState,
    deltas: Sequence[StateDelta],
    *,
    expected_state_hash: str | None = None,
) -> ReplayResult:
    """Apply the saved changes in order and hash the result.

    Check every input once. Report all bad changes and order problems before
    applying any change. Report each problem at its position in the input.
    Check the initial state rules when the starting revision is zero.
    The caller checks the source of a later starting state. When it gives an
    expected hash, require the rebuilt state's hash to match it.
    """
    if expected_state_hash is not None and not (
        isinstance(expected_state_hash, str) and _SHA256_HEX.fullmatch(expected_state_hash)
    ):
        raise ValueError("expected_state_hash must be 64 lowercase hexadecimal characters")
    state = revalidate_state(initial)
    indexed, invalid_problems, entries = _revalidated_deltas(deltas)
    problems = [
        *_root_problems(state),
        *invalid_problems,
        *_sequence_problems(state.state_version, entries),
    ]
    if problems:
        raise StateReplayError(tuple(problems))
    checked = tuple(delta for _, delta in indexed)
    audit = _OpenItemHistory.from_state(state)
    for index, delta in enumerate(checked):
        try:
            state = _transition_validated(state, delta)
        except StateTransitionError as exc:
            raise StateReplayError(
                tuple(
                    ContractViolation(v.code, ("deltas", index, *v.loc), v.message)
                    for v in exc.violations
                )
            ) from exc
        audit.record(delta)
    state_hash = hash_incident_state(state)
    if expected_state_hash is not None and state_hash.value != expected_state_hash:
        raise StateReplayError(
            (
                ContractViolation(
                    REPLAY_HASH_MISMATCH,
                    (),
                    "The rebuilt state does not match its saved hash.",
                ),
            )
        )
    return ReplayResult(
        state=state,
        state_hash=state_hash,
        applied_deltas=len(checked),
        uncertainty_audit=tuple(audit.entries),
    )


def _root_problems(state: IncidentState) -> list[ContractViolation]:
    if state.state_version != 0:
        return []
    return [
        ContractViolation(v.code, ("initial", *v.loc), v.message)
        for v in initial_state_violations(state)
    ]


@dataclass(frozen=True)
class _SequenceEntry:
    """Fields used to check a change in its original position, even if invalid."""

    index: int
    delta_id: str | None
    from_state_version: int | None


def _revalidated_deltas(
    deltas: Sequence[StateDelta],
) -> tuple[list[tuple[int, StateDelta]], list[ContractViolation], list[_SequenceEntry]]:
    """Check each change and keep its original position for the order checks."""
    checked: list[tuple[int, StateDelta]] = []
    problems: list[ContractViolation] = []
    entries: list[_SequenceEntry] = []
    for index, delta in enumerate(deltas):
        try:
            valid = revalidate_state_delta(delta)
        except StateDeltaValidationError as exc:
            problems.extend(
                ContractViolation(v.code, ("deltas", index, *v.loc), v.message)
                for v in exc.violations
            )
            entries.append(_readable_entry(index, delta))
            continue
        checked.append((index, valid))
        entries.append(_SequenceEntry(index, valid.delta_id, valid.from_state_version))
    return checked, problems, entries


def _readable_entry(index: int, delta: object) -> _SequenceEntry:
    delta_id = getattr(delta, "delta_id", None)
    version = getattr(delta, "from_state_version", None)
    readable_version = isinstance(version, int) and not isinstance(version, bool)
    return _SequenceEntry(
        index,
        delta_id if isinstance(delta_id, str) else None,
        version if readable_version else None,
    )


class _OpenItemHistory:
    """Builds one entry per added item; a later re-added ID gets a new entry."""

    def __init__(self) -> None:
        self.entries: list[UncertaintyAudit] = []
        self._open: dict[tuple[AuditKind, str], int] = {}

    @classmethod
    def from_state(cls, state: IncidentState) -> "_OpenItemHistory":
        audit = cls()
        for conflict in state.conflicts:
            audit._record_open_item("conflict", conflict.conflict_id, None, None)
            if conflict.status == CONFLICT_RESOLVED:
                index = audit._open.pop(("conflict", conflict.conflict_id))
                audit.entries[index] = replace(
                    audit.entries[index], resolution_basis=conflict.resolution_basis
                )
        for item in state.mandatory_missing_information:
            audit._record_open_item("missing_information", item.missing_information_id, None, None)
        return audit

    def record(self, delta: StateDelta) -> None:
        version, at = delta.to_state_version, delta.created_at
        for change in delta.changes:
            match change:
                case AddConflict():
                    self._record_open_item("conflict", change.conflict.conflict_id, version, at)
                case AddMissingInformation():
                    item_id = change.missing_information.missing_information_id
                    self._record_open_item("missing_information", item_id, version, at)
                case ResolveConflict():
                    self._record_resolution("conflict", change.conflict_id, delta, change.resolution_basis)
                case ResolveMissingInformation():
                    item_id = change.missing_information_id
                    self._record_resolution("missing_information", item_id, delta, change.resolution_basis)
                case _:
                    pass

    def _record_open_item(self, kind: AuditKind, item_id: str, version: int | None, at: str | None) -> None:
        self._open[(kind, item_id)] = len(self.entries)
        self.entries.append(UncertaintyAudit(kind, item_id, version, at))

    def _record_resolution(
        self, kind: AuditKind, item_id: str, delta: StateDelta, basis: ResolutionBasis
    ) -> None:
        # The transition accepted the resolution, so the item is open here.
        index = self._open.pop((kind, item_id))
        self.entries[index] = replace(
            self.entries[index],
            resolved_in_version=delta.to_state_version,
            resolved_at=delta.created_at,
            resolved_by=delta.actor,
            resolution_basis=basis,
        )


def _sequence_problems(start: int, entries: list[_SequenceEntry]) -> list[ContractViolation]:
    """Report every gap, repeated value and misplaced change that the readable fields show."""
    problems: list[ContractViolation] = []
    id_counts = Counter(e.delta_id for e in entries if e.delta_id is not None)
    for entry in entries:
        if entry.delta_id is not None and id_counts[entry.delta_id] > 1:
            problems.append(
                _problem(
                    DUPLICATE_DELTA_ID, ("deltas", entry.index, "delta_id"), "repeated delta"
                )
            )
    versions = [
        (entry.index, entry.from_state_version)
        for entry in entries
        if entry.from_state_version is not None
    ]
    version_counts = Counter(version for _, version in versions)
    for index, version in versions:
        loc = ("deltas", index, "from_state_version")
        if version < start:
            problems.append(_problem(STALE_DELTA, loc, "the delta precedes the initial state"))
        if version_counts[version] > 1:
            problems.append(
                _problem("DUPLICATE_STATE_VERSION", loc, "two deltas start from the same version")
            )
    # A gap is only certain when every delta states its version readably.
    if len(versions) == len(entries):
        for missing in range(start, start + len(entries)):
            if missing not in version_counts:
                problems.append(
                    _problem(
                        "STATE_VERSION_GAP", ("deltas",), f"no delta starts from version {missing}"
                    )
                )
    latest: int | None = None
    for index, version in versions:
        # An inversion: a delta that starts below one listed before it. Equal versions
        # are DUPLICATE_STATE_VERSION, and a gap shifts no one out of order.
        if latest is not None and version < latest:
            problems.append(
                _problem(
                    "DELTA_OUT_OF_ORDER",
                    ("deltas", index, "from_state_version"),
                    f"the delta from version {version} follows version {latest}",
                )
            )
        latest = version if latest is None else max(latest, version)
    return problems


def _problem(code: str, loc: tuple[str | int, ...], message: str) -> ContractViolation:
    return ContractViolation(code, loc, message)
