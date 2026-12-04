"""Build and read database rows for incident state."""

from typing import TypedDict, cast

from sqlalchemy import Table, and_, select
from sqlalchemy.engine import RowMapping
from sqlalchemy.ext.asyncio import AsyncConnection
from sqlalchemy.sql.elements import ColumnElement

from incident_platform.common.content_hash import hash_bytes
from incident_platform.contracts.errors import INPUT_IDENTITY_MISMATCH
from incident_platform.digital_twin.map_model import BUILDING_MAP_KIND
from incident_platform.persistence.errors import STORAGE_INTEGRITY_MISMATCH, PersistenceError
from incident_platform.persistence.records import checked_bytes
from incident_platform.persistence.schema import incident_heads, state_versions
from incident_platform.sop.definition_model import SOP_DEFINITION_SCHEMA_ID
from incident_platform.state.binding import StateBinding, bind_incident_state
from incident_platform.state.delta import StateDelta, load_state_delta_json
from incident_platform.state.json_bytes import incident_state_json_bytes
from incident_platform.state.loader import load_incident_state_json
from incident_platform.state.model import IncidentState


class _StateRowKey(TypedDict):
    run_id: str
    incident_id: str
    state_version: int


class _StateVersionRow(_StateRowKey):
    producing_delta_id: str | None
    state_hash: str
    document: bytes
    storage_sha256: str


class _StateEvidenceRow(_StateRowKey):
    evidence_id: str


class _StateSourceRow(_StateRowKey):
    schema_id: str
    source_id: str
    data_version: str


def build_state_rows(
    state: IncidentState, delta_id: str | None
) -> tuple[_StateVersionRow, list[_StateEvidenceRow], list[_StateSourceRow]]:
    key: _StateRowKey = {
        "run_id": state.run_id,
        "incident_id": state.incident_id,
        "state_version": state.state_version,
    }
    document = incident_state_json_bytes(state)
    version: _StateVersionRow = {
        **key,
        "producing_delta_id": delta_id,
        "state_hash": bind_incident_state(state).state_hash.value,
        "document": document,
        "storage_sha256": hash_bytes(document),
    }
    evidence: list[_StateEvidenceRow] = [
        {**key, "evidence_id": ref.evidence_id} for ref in state.evidence_refs
    ]
    sources = {
        (SOP_DEFINITION_SCHEMA_ID, ref.sop_id, ref.step_set) for ref in state.sop_applicability
    }
    sources.update(
        (BUILDING_MAP_KIND, ref.map_id, ref.map_revision) for ref in state.digital_twin_context_refs
    )
    source_rows: list[_StateSourceRow] = [
        {**key, "schema_id": kind, "source_id": source_id, "data_version": revision}
        for kind, source_id, revision in sorted(sources)
    ]
    return version, evidence, source_rows


def incident_scope(table: Table, run_id: str, incident_id: str) -> ColumnElement[bool]:
    return and_(table.c.run_id == run_id, table.c.incident_id == incident_id)


async def lock_incident_head(
    connection: AsyncConnection, target: StateBinding
) -> RowMapping | None:
    return (
        await connection.execute(
            select(incident_heads)
            .where(incident_scope(incident_heads, target.run_id, target.incident_id))
            .with_for_update()
        )
    ).mappings().one_or_none()


def state_from_row(row: RowMapping) -> IncidentState:
    state = load_incident_state_json(
        checked_bytes(cast(bytes, row["document"]), cast(str, row["storage_sha256"]))
    )
    binding = bind_incident_state(state)
    if (state.run_id, state.incident_id, state.state_version, binding.state_hash.value) != (
        row["run_id"],
        row["incident_id"],
        row["state_version"],
        row["state_hash"],
    ):
        raise PersistenceError(
            STORAGE_INTEGRITY_MISMATCH, "state revision index differs from its artifact"
        )
    return state


def delta_from_row(row: RowMapping) -> StateDelta:
    delta = load_state_delta_json(
        checked_bytes(cast(bytes, row["document"]), cast(str, row["storage_sha256"]))
    )
    if (
        delta.run_id,
        delta.incident_id,
        delta.from_state_version,
        delta.to_state_version,
        delta.delta_id,
    ) != (
        row["run_id"],
        row["incident_id"],
        row["from_state_version"],
        row["to_state_version"],
        row["delta_id"],
    ):
        raise PersistenceError(
            STORAGE_INTEGRITY_MISMATCH, "Delta index differs from its artifact"
        )
    return delta


async def read_state_row(connection: AsyncConnection, binding: StateBinding) -> RowMapping:
    row = (
        (
            await connection.execute(
                select(state_versions).where(
                    incident_scope(state_versions, binding.run_id, binding.incident_id),
                    state_versions.c.state_version == binding.state_version,
                )
            )
        )
        .mappings()
        .one_or_none()
    )
    if row is None:
        raise PersistenceError("STATE_NOT_SAVED", "requested state revision is not committed")
    if bind_incident_state(state_from_row(row)) != binding:
        raise PersistenceError(
            INPUT_IDENTITY_MISMATCH, "State binding differs from the committed version"
        )
    return row
