"""Versioned IncidentState contract (STATE-01) and its StateDelta transitions (STATE-02)."""

from incident_platform.state.assembly import (
    IncidentStateProjection,
    create_initial_incident_state,
    project_incident_state,
)
from incident_platform.state.canonical import (
    STATE_CANONICALIZATION_ID,
    STATE_HASH_ALGORITHM,
    IncidentStateHash,
    canonical_incident_state_bytes,
    hash_incident_state,
)
from incident_platform.state.delta import (
    STATE_DELTA_SCHEMA_ID,
    STATE_DELTA_SCHEMA_VERSION,
    DeltaActor,
    DeltaReferences,
    StateChange,
    StateDelta,
    StateDeltaValidationError,
    dump_state_delta,
    load_state_delta_json,
    parse_state_delta,
)
from incident_platform.state.loader import (
    IncidentStateValidationError,
    dump_incident_state,
    load_incident_state_json,
    parse_incident_state,
)
from incident_platform.state.model import IncidentState
from incident_platform.state.reconstruction import (
    CommittedHistorySource,
    CommittedHistoryUnavailable,
    CommittedSnapshotRecord,
    StateReconstructionService,
)
from incident_platform.state.replay import (
    ReplayResult,
    StateReplayError,
    UncertaintyAudit,
    replay_state_deltas,
)
from incident_platform.state.snapshot import (
    STATE_SNAPSHOT_SCHEMA_ID,
    STATE_SNAPSHOT_SCHEMA_VERSION,
    DeltaSnapshotCheckpoint,
    InitialSnapshotCheckpoint,
    SnapshotDeltaContract,
    StateSnapshot,
    StateSnapshotValidationError,
    dump_state_snapshot,
    load_state_snapshot_json,
    parse_state_snapshot,
)
from incident_platform.state.snapshot_canonical import (
    STATE_SNAPSHOT_PROJECTION_ID,
    StateSnapshotHash,
    canonical_state_snapshot_bytes,
    hash_state_snapshot,
)
from incident_platform.state.transition import (
    TRANSITION_RULES_VERSION,
    StateTransitionError,
    StateVersionConflictError,
    apply_state_delta,
)

__all__ = [
    "STATE_CANONICALIZATION_ID",
    "STATE_DELTA_SCHEMA_ID",
    "STATE_DELTA_SCHEMA_VERSION",
    "STATE_HASH_ALGORITHM",
    "STATE_SNAPSHOT_PROJECTION_ID",
    "STATE_SNAPSHOT_SCHEMA_ID",
    "STATE_SNAPSHOT_SCHEMA_VERSION",
    "TRANSITION_RULES_VERSION",
    "CommittedHistorySource",
    "CommittedHistoryUnavailable",
    "CommittedSnapshotRecord",
    "DeltaActor",
    "DeltaReferences",
    "DeltaSnapshotCheckpoint",
    "IncidentState",
    "IncidentStateHash",
    "IncidentStateProjection",
    "IncidentStateValidationError",
    "InitialSnapshotCheckpoint",
    "ReplayResult",
    "SnapshotDeltaContract",
    "StateChange",
    "StateDelta",
    "StateDeltaValidationError",
    "StateReconstructionService",
    "StateReplayError",
    "StateSnapshot",
    "StateSnapshotHash",
    "StateSnapshotValidationError",
    "StateTransitionError",
    "StateVersionConflictError",
    "UncertaintyAudit",
    "apply_state_delta",
    "canonical_incident_state_bytes",
    "canonical_state_snapshot_bytes",
    "create_initial_incident_state",
    "dump_incident_state",
    "dump_state_delta",
    "dump_state_snapshot",
    "hash_incident_state",
    "hash_state_snapshot",
    "load_incident_state_json",
    "load_state_delta_json",
    "load_state_snapshot_json",
    "parse_incident_state",
    "parse_state_delta",
    "parse_state_snapshot",
    "project_incident_state",
    "replay_state_deltas",
]
