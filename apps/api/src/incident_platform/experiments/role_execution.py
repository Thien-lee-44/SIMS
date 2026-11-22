"""B3 strategy using the shared reservation/attempt/retry checkpoint lifecycle."""

import asyncio
from dataclasses import replace
from pathlib import Path

from incident_platform.experiments.export import ExportIntegrityError
from incident_platform.experiments.paired_execution import (
    UncertainExecutionError,
    _reserved_ids,
    _unknown_usage,
)
from incident_platform.experiments.paired_plan import ReservedAttempt
from incident_platform.experiments.role_archive import write_role_export
from incident_platform.experiments.role_checkpoint import (
    CommittedRoleCheckpoint,
    RoleCheckpointStore,
)
from incident_platform.experiments.role_records import RoleExecutionPlan
from incident_platform.experiments.role_runner import (
    InMemoryRoleAttemptLog,
    RoleAttemptEnvironment,
    role_source,
    run_role_attempt,
)


async def execute_role_batch(plan: RoleExecutionPlan, environment: RoleAttemptEnvironment, *,
    checkpoint_store: RoleCheckpointStore, bundle_directory: Path,
) -> CommittedRoleCheckpoint:
    checked = RoleExecutionPlan.model_validate(plan)
    if checkpoint_store.environment is not environment:
        raise ExportIntegrityError("execution requires the same installed checkpoint source owners")
    for config in checked.configs:
        role_source(config, environment)
    head = await checkpoint_store.latest(checked)
    log = InMemoryRoleAttemptLog()
    if head is not None:
        if head.verified.manifest.in_flight is not None:
            raise UncertainExecutionError("reserved B3 outcome is unknown; explicit application reconciliation required")
        for attempt in head.verified.attempts:
            log.reserve(attempt.record.run_id, attempt.record.trace_id)
            log.add(attempt)

    async def commit(pending: ReservedAttempt | None) -> CommittedRoleCheckpoint:
        nonlocal head
        sequence = head.sequence + 1 if head is not None else 0
        target = bundle_directory / f"checkpoint-{sequence:08d}"
        await write_role_export(target, plan=checked, attempts=log.attempts, environment=environment,
            export_id=f"checkpoint-{sequence:08d}", created_at=environment.clock().isoformat(),
            checkpoint_sequence=sequence, parent_manifest_sha256=head.manifest_sha256 if head else None,
            in_flight=pending)
        head = await checkpoint_store.commit(target, plan=checked, parent=head)
        return head

    if head is None:
        await commit(None)
    for config in checked.configs:
        while True:
            chain = [a for a in log.attempts if a.record.config_id == config.config_id]
            retry = config.common_factors.inference.retry
            if chain and (chain[-1].record.failure_class not in retry.retry_on or len(chain) >= retry.max_attempts):
                break
            parent = chain[-1].record.run_id if chain else None
            pending = ReservedAttempt(run_id=environment.new_id(), trace_id=environment.new_id(),
                config_id=config.config_id, retry_of_run_id=parent, usage=_unknown_usage())
            await commit(pending)
            attempt_environment = replace(environment, new_id=_reserved_ids(pending, environment.new_id))
            before = len(log.attempts)
            try:
                await run_role_attempt(config, attempt_environment, log, retry_of_run_id=parent)
            except (Exception, asyncio.CancelledError) as original:
                if len(log.attempts) == before + 1:
                    try:
                        await commit(None)
                    except (Exception, asyncio.CancelledError) as checkpoint_error:  # noqa: BLE001 - original failure wins
                        original.add_note(f"checkpoint publication failed: {type(checkpoint_error).__name__}")
                raise
            await commit(None)
    if head is None:
        raise RuntimeError("role matrix initialization did not commit")
    return head
