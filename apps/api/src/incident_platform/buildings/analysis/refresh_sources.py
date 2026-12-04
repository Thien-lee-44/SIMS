"""Read previously selected sources again for the current incident state."""

from sqlalchemy.ext.asyncio import AsyncConnection

from incident_platform.common.content_hash import hash_bytes
from incident_platform.common.json_bytes import write_stable_json
from incident_platform.digital_twin.context_model import DtContext
from incident_platform.persistence.observations import SourceObservationStore
from incident_platform.persistence.roles.role_execution_records import role_record_id
from incident_platform.persistence.roles.role_tool_history import ToolEpisodeHistory
from incident_platform.persistence.roles.role_tool_producer import RoleSourceSelectionFactory
from incident_platform.persistence.roles.role_tool_records import SourceToolObserved
from incident_platform.persistence.state_rows import read_state_row, state_from_row
from incident_platform.tools.model import TOOL_CALL_SUCCEEDED


async def refresh_building_sources(
    connection: AsyncConnection,
    history: ToolEpisodeHistory,
    read_ids: tuple[str, ...],
    *,
    sources: SourceObservationStore,
    source_factory: RoleSourceSelectionFactory,
) -> tuple[str, ...]:
    if history.acceptance is not None:
        ids = history.acceptance.source_receipt_ids
        await sources.load_verified_view_on(connection, ids, history.basis, position="current")
        return ids
    selected = {
        event.observation.result.resource_id
        for event in history.events
        if isinstance(event.observation, SourceToolObserved)
        and event.observation.status == TOOL_CALL_SUCCEEDED
        and event.observation.result is not None
    }
    if not selected:
        return read_ids
    state = state_from_row(await read_state_row(connection, history.basis))
    installed = await source_factory(connection, state, ())
    query_ids = sorted(selected.intersection(installed.queries))
    evaluation_ids = sorted(selected.intersection(installed.evaluations))
    if selected != set(query_ids) | set(evaluation_ids):
        raise ValueError("A selected building source is no longer installed.")
    limits = history.execution.profile.source_material_policy
    if len(query_ids) > limits.max_contexts or len(evaluation_ids) > limits.max_evaluations:
        raise ValueError("The selected building sources exceed the saved material limit.")

    source_set = hash_bytes(write_stable_json(sorted(selected)))

    def receipt_id(resource_id: str) -> str:
        return role_record_id(
            "building-source", history.execution.execution_id + ":" + resource_id + ":" + source_set,
            history.basis.state_version,
        )

    receipts: list[str] = []
    contexts: list[DtContext] = []
    for resource_id in query_ids:
        produced = await sources.observe_dt_on(
            connection, receipt_id(resource_id), installed.queries[resource_id],
        )
        if not isinstance(produced.artifact, DtContext):
            raise TypeError("The selected Digital Twin source returned another record kind.")
        receipts.append(produced.receipt_id)
        contexts.append(produced.artifact)
    installed = await source_factory(connection, state, tuple(contexts))
    for resource_id in evaluation_ids:
        identity = receipt_id(resource_id)
        produced = await sources.observe_sop_on(
            connection, identity, identity, installed.evaluations[resource_id],
        )
        receipts.append(produced.receipt_id)
    # A successful read with no state change keeps the actual tool reply in its continuation.
    if history.tool_committed is not None and history.tool_committed.state_receipt_id is None:
        if history.tool_reserved is None or history.tool_observed is None or history.tool_observed.result is None:
            raise ValueError("The unchanged-state source read has no original result.")
        original_id = history.tool_reserved.observation_receipt_id
        if original_id not in read_ids:
            raise ValueError("The original source read is missing at the current state.")
        extra_context = isinstance(history.tool_observed.result.artifact, DtContext)
        if (len(query_ids) + int(extra_context) > limits.max_contexts
                or len(evaluation_ids) + int(not extra_context) > limits.max_evaluations):
            raise ValueError("The selected building sources exceed the saved material limit.")
        if original_id not in receipts:
            receipts.append(original_id)
    await sources.load_verified_view_on(connection, tuple(receipts), history.basis, position="current")
    return tuple(receipts)
