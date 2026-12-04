"""Save the adaptive run and the admission it refers to together."""

from collections.abc import Callable

from sqlalchemy import insert, select
from sqlalchemy.ext.asyncio import AsyncConnection

from incident_platform.common.content_hash import hash_bytes
from incident_platform.common.json_bytes import write_model_json
from incident_platform.contracts.source_copy import copy_source_values
from incident_platform.persistence.adaptive.adaptive_run_store import AdaptiveAdmissionStore
from incident_platform.persistence.adaptive.adaptive_workflow_records import (
    AdaptiveRunRecord,
    AdaptiveRunSettings,
    AdaptiveRunStatus,
    WorkflowSourceBinding,
    adaptive_identity,
)
from incident_platform.persistence.decisions.final_decision_commands import _current
from incident_platform.persistence.errors import ADAPTIVE_WORKFLOW_INSTALLATION, PersistenceError
from incident_platform.persistence.records import checked_id
from incident_platform.persistence.roles.role_execution_records import digest
from incident_platform.persistence.roles.role_history_store import _stored
from incident_platform.persistence.roles.role_record_kinds import RoleRecordKind
from incident_platform.persistence.schema import role_episode_executions
from incident_platform.persistence.transaction import read_transaction, write_transaction
from incident_platform.state.model import IncidentState


def workflow_source_binding(adaptive: AdaptiveAdmissionStore) -> WorkflowSourceBinding:
    resolver, has_digital_twin = adaptive.sources.source_settings()
    return WorkflowSourceBinding(
        sop_resolver_id=resolver.resolver_id,
        sop_source_rules=resolver.source_rules,
        digital_twin_access="installed" if has_digital_twin else "absent",
    )


class AdaptiveWorkflowStore:
    def __init__(
        self,
        adaptive: AdaptiveAdmissionStore,
        profile: AdaptiveRunSettings,
        *,
        check_completion: Callable[[], None],
    ) -> None:
        self.profile = AdaptiveRunSettings.model_validate(copy_source_values(profile))
        self._profile_bytes = write_model_json(self.profile)
        self._adaptive = adaptive
        self._clock = adaptive.clock
        self._engine = adaptive.sources.engine
        self._access = adaptive.sources.access_resources()
        self._check_completion = check_completion
        self.check()

    def check(self) -> None:
        adaptive = self._adaptive
        adaptive.check()
        access = adaptive.sources.access_resources()
        if (
            adaptive.clock is not self._clock
            or adaptive.sources.engine is not self._engine
            or len(access) != len(self._access)
            or any(current is not installed for current, installed in zip(access, self._access, strict=True))
            or write_model_json(self.profile) != self._profile_bytes
            or not adaptive.matches_profile(self.profile.adaptive)
            or workflow_source_binding(adaptive) != self.profile.sources
        ):
            raise PersistenceError(
                ADAPTIVE_WORKFLOW_INSTALLATION, "The installed adaptive workflow changed."
            )
        self._check_completion()

    async def _load(self, connection: AsyncConnection, workflow_id: str) -> AdaptiveRunStatus:
        self.check()
        row = (await connection.execute(select(role_episode_executions).where(
            role_episode_executions.c.execution_id == checked_id(workflow_id)))).mappings().one_or_none()
        if row is None:
            raise PersistenceError("ADAPTIVE_WORKFLOW_MISSING", "The original workflow record is required.")
        header = _stored(row, AdaptiveRunRecord)
        if (header.service_id != self._adaptive.service_id or write_model_json(header.profile) != self._profile_bytes
            or (header.execution_id, header.initial_basis.run_id, header.initial_basis.incident_id, header.initial_basis.state_version)
            != (row["execution_id"], row["run_id"], row["incident_id"], row["state_version"])):
            raise PersistenceError("ADAPTIVE_WORKFLOW_BINDING", "original indexed workflow/profile differs")
        history = await self._adaptive._load(connection, header.adaptive_execution_id, lock=False)
        if (history.execution.initial_basis != header.initial_basis or history.execution.service_id != header.service_id
            or history.execution.trace_id != header.trace_id or history.execution.initial_receipt_ids != header.source_receipt_ids
            or self._adaptive.verifier_trace.context_ids != (header.initial_basis.run_id, header.trace_id, header.initial_basis.incident_id)
            or write_model_json(history.execution.profile) != write_model_json(header.profile.adaptive)):
            raise PersistenceError("ADAPTIVE_WORKFLOW_BINDING", "actual original adaptive execution differs")
        self.check()
        return AdaptiveRunStatus(header, history)

    async def create(self, workflow_id: str, run_id: str, incident_id: str, trace_id: str,
                     source_receipt_ids: tuple[str, ...] = ()) -> AdaptiveRunStatus:
        self.check()
        workflow_id, run_id, incident_id, trace_id = map(checked_id, (workflow_id, run_id, incident_id, trace_id))
        ids = tuple(checked_id(value) for value in source_receipt_ids)
        async with write_transaction(self._engine) as connection:
            row = (await connection.execute(select(role_episode_executions).where(role_episode_executions.c.execution_id == workflow_id))).mappings().one_or_none()
            if row is None:
                state = await _current(connection, run_id, incident_id, lock=True)
                if not isinstance(state, IncidentState):
                    raise PersistenceError("ADAPTIVE_WORKFLOW_STALE", "load the current incident state")
                # Another creator may have committed while this transaction waited on the head.
                row = (await connection.execute(select(role_episode_executions).where(role_episode_executions.c.execution_id == workflow_id))).mappings().one_or_none()
            if row is not None:
                existing = await self._load(connection, workflow_id)
                if (existing.execution.initial_basis.run_id, existing.execution.initial_basis.incident_id,
                    existing.execution.trace_id, existing.execution.source_receipt_ids) != (run_id, incident_id, trace_id, ids):
                    raise PersistenceError("ADAPTIVE_WORKFLOW_CONFLICT", "original workflow scope differs")
                return existing
            adaptive_id = adaptive_identity(self._adaptive.service_id, workflow_id)
            attached = (await connection.execute(select(role_episode_executions).where(role_episode_executions.c.execution_id == adaptive_id))).mappings().one_or_none()
            if attached is not None:
                raise PersistenceError("ADAPTIVE_WORKFLOW_ATTACHMENT", "new workflow cannot adopt an old adaptive execution")
            history = await self._adaptive._start_on(connection, adaptive_id, run_id, incident_id, trace_id, ids)
            header = AdaptiveRunRecord(schema_id=RoleRecordKind.WORKFLOW_RUN,
                execution_id=workflow_id, service_id=self._adaptive.service_id, adaptive_execution_id=adaptive_id,
                initial_basis=history.basis, trace_id=trace_id, source_receipt_ids=ids, profile=self.profile,
                profile_hash=digest(self._profile_bytes))
            raw = write_model_json(header)
            await connection.execute(insert(role_episode_executions).values(execution_id=workflow_id, run_id=run_id,
                incident_id=incident_id, state_version=header.initial_basis.state_version, document=raw, storage_sha256=hash_bytes(raw)))
            self.check()
            return AdaptiveRunStatus(header, history)

    async def inspect(self, workflow_id: str) -> AdaptiveRunStatus:
        async with read_transaction(self._engine) as connection:
            return await self._load(connection, workflow_id)
