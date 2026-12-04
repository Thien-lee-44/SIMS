"""Read incident states, apply changes and check saved history."""

from incident_platform.state.assembly import (
    IncidentStateView,
    create_initial_incident_state,
    view_incident_state,
)
from incident_platform.state.json_bytes import (
    IncidentStateHash,
    incident_state_json_bytes,
    hash_incident_state,
)
from incident_platform.state.delta import (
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
from incident_platform.state.rebuild import (
    CommittedHistorySource,
    CommittedHistoryUnavailable,
    CommittedSavedState,
    StateRebuilder,
)
from incident_platform.state.replay import (
    ReplayResult,
    StateReplayError,
    UncertaintyAudit,
    replay_state_deltas,
)
from incident_platform.state.saved_state import (
    DeltaStateCheckpoint,
    InitialStateCheckpoint,
    SavedIncidentState,
    SavedStateDeltaRules,
    SavedStateValidationError,
    dump_saved_state,
    load_saved_state_json,
    parse_saved_state,
)
from incident_platform.state.saved_state_hash import (
    SavedStateHash,
    hash_saved_state,
    saved_state_hash_bytes,
)
from incident_platform.state.transition import (
    StateTransitionError,
    StateVersionConflictError,
    apply_state_delta,
)

__all__ = [
    "CommittedHistorySource",
    "CommittedHistoryUnavailable",
    "CommittedSavedState",
    "DeltaActor",
    "DeltaReferences",
    "DeltaStateCheckpoint",
    "IncidentState",
    "IncidentStateHash",
    "IncidentStateValidationError",
    "IncidentStateView",
    "InitialStateCheckpoint",
    "ReplayResult",
    "SavedIncidentState",
    "SavedStateDeltaRules",
    "SavedStateHash",
    "SavedStateValidationError",
    "StateChange",
    "StateDelta",
    "StateDeltaValidationError",
    "StateRebuilder",
    "StateReplayError",
    "StateTransitionError",
    "StateVersionConflictError",
    "UncertaintyAudit",
    "apply_state_delta",
    "incident_state_json_bytes",
    "create_initial_incident_state",
    "dump_incident_state",
    "dump_saved_state",
    "dump_state_delta",
    "hash_incident_state",
    "hash_saved_state",
    "load_incident_state_json",
    "load_saved_state_json",
    "load_state_delta_json",
    "parse_incident_state",
    "parse_saved_state",
    "parse_state_delta",
    "replay_state_deltas",
    "saved_state_hash_bytes",
    "view_incident_state",
]
