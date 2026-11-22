"""Whole snapshot identity, separate from the unchanged full-State identity."""

from dataclasses import dataclass
from hashlib import sha256
from typing import cast

import rfc8785
from pydantic import JsonValue

from incident_platform.contracts.errors import ContractViolation
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.state.canonical import (
    STATE_CANONICALIZATION_ID,
    STATE_HASH_ALGORITHM,
    canonical_incident_state_bytes,
)
from incident_platform.state.loader import parse_incident_state
from incident_platform.state.snapshot import (
    StateSnapshot,
    StateSnapshotValidationError,
    dump_state_snapshot,
)

STATE_SNAPSHOT_PROJECTION_ID = "state-snapshot-document-r1"


@dataclass(frozen=True)
class StateSnapshotHash:
    value: str
    hash_algorithm: str = STATE_HASH_ALGORITHM
    canonicalization_id: str = STATE_CANONICALIZATION_ID
    projection_id: str = STATE_SNAPSHOT_PROJECTION_ID


def canonical_state_snapshot_bytes(snapshot: StateSnapshot) -> bytes:
    document = dump_state_snapshot(snapshot)
    # The public State boundary owns all embedded set/sequence normalization.
    document["state"] = cast(
        JsonValue,
        strict_json_loads(canonical_incident_state_bytes(parse_incident_state(document["state"]))),
    )
    try:
        return rfc8785.dumps(document)
    except rfc8785.CanonicalizationError as exc:
        raise StateSnapshotValidationError(
            (
                ContractViolation(
                    "CANONICALIZATION_FAILED", (), "validated snapshot cannot be canonicalized"
                ),
            )
        ) from exc


def hash_state_snapshot(snapshot: StateSnapshot) -> StateSnapshotHash:
    """Compute artifact integrity only; neither digest establishes recovery trust."""
    return StateSnapshotHash(value=sha256(canonical_state_snapshot_bytes(snapshot)).hexdigest())
