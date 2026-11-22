"""Full-artifact PLAN-04 JCS/SHA-256 identity for validated DT snapshots."""

from dataclasses import dataclass
from hashlib import sha256
from typing import cast

import rfc8785
from pydantic import JsonValue

from incident_platform.contracts.errors import ContractViolation
from incident_platform.digital_twin.loader import DtSnapshotValidationError, dump_dt_snapshot
from incident_platform.digital_twin.model import DtSnapshot

DT_SNAPSHOT_HASH_ALGORITHM = "sha-256"
DT_SNAPSHOT_CANONICALIZATION_ID = "plan04-jcs-rfc8785-v1"
DT_SNAPSHOT_PROJECTION_ID = "dt-snapshot-document-r1"


@dataclass(frozen=True)
class DtSnapshotHash:
    value: str
    hash_algorithm: str = DT_SNAPSHOT_HASH_ALGORITHM
    canonicalization_id: str = DT_SNAPSHOT_CANONICALIZATION_ID
    projection_id: str = DT_SNAPSHOT_PROJECTION_ID


def canonical_dt_snapshot_bytes(snapshot: DtSnapshot) -> bytes:
    """Normalize only declared entity/relation sets; provenance stays ordered."""
    document = dump_dt_snapshot(snapshot)
    try:
        # Source validation already rejects repeated IDs, including unequal
        # payloads, so these typed sets cannot contain canonical duplicates.
        for field in ("entities", "relations"):
            document[field] = sorted(cast(list[JsonValue], document[field]), key=rfc8785.dumps)
        return rfc8785.dumps(document)
    except rfc8785.CanonicalizationError as exc:
        raise DtSnapshotValidationError(
            (
                ContractViolation(
                    "CANONICALIZATION_FAILED",
                    (),
                    "validated snapshot could not be serialized with RFC 8785",
                ),
            )
        ) from exc


def hash_dt_snapshot(snapshot: DtSnapshot) -> DtSnapshotHash:
    return DtSnapshotHash(value=sha256(canonical_dt_snapshot_bytes(snapshot)).hexdigest())
