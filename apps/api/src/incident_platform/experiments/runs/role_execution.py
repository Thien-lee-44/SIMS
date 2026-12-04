"""Run the B3 role order with the comparison runner's retry and save rules."""

import asyncio
from dataclasses import replace
from pathlib import Path

from incident_platform.experiments.inputs.paired_plan import ReservedAttempt
from incident_platform.experiments.runs.paired_execution import (
    UncertainExecutionError,
    _reserved_ids,
    _unknown_usage,
)
from incident_platform.experiments.runs.role_runner import (
    InMemoryRoleAttemptLog,
    RoleAttemptEnvironment,
    role_source,
    run_role_attempt,
)
from incident_platform.experiments.storage.batch_export import ExportIntegrityError
from incident_platform.experiments.storage.role_archive import save_role_archive, save_role_result
from incident_platform.experiments.storage.role_checkpoints import (
    CommittedRoleCheckpoint,
    RoleCheckpointStore,
)
from incident_platform.experiments.storage.role_records import RoleExecutionPlan


async def execute_role_batch(plan: RoleExecutionPlan, environment: RoleAttemptEnvironment, *,
    checkpoint_store: RoleCheckpointStore, bundle_directory: Path,
) -> CommittedRoleCheckpoint:
    checked = RoleExecutionPlan.model_validate(plan)
    if checkpoint_store.environment is not environment:
        raise ExportIntegrityError("This run needs the same source readers as the saved progress record.")
    for config in checked.configs:
        role_source(config, environment)
    head = await checkpoint_store.latest(checked)
    log = InMemoryRoleAttemptLog()
    if head is not None:
        if head.verified.manifest.in_flight is not None:
            raise UncertainExecutionError("The application must check how the reserved B3 attempt ended before retrying.")
        for attempt in head.verified.attempts:
            log.reserve(attempt.record.run_id, attempt.record.trace_id)
            log.add(attempt)

    async def commit(reservation: ReservedAttempt | None) -> CommittedRoleCheckpoint:
        nonlocal head
        sequence = head.sequence + 1 if head is not None else 0
        target = bundle_directory / f"checkpoint-{sequence:08d}"
        await save_role_archive(target, plan=checked, attempts=log.attempts, environment=environment,
            export_id=f"checkpoint-{sequence:08d}", created_at=environment.clock().isoformat(),
            checkpoint_sequence=sequence, parent_manifest_sha256=head.manifest_sha256 if head else None,
            in_flight=reservation, checkpoint=True)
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
            reservation = ReservedAttempt(run_id=environment.new_id(), trace_id=environment.new_id(),
                config_id=config.config_id, retry_of_run_id=parent, usage=_unknown_usage())
            await commit(reservation)
            attempt_environment = replace(environment, new_id=_reserved_ids(reservation, environment.new_id))
            before = len(log.attempts)
            try:
                await run_role_attempt(config, attempt_environment, log, retry_of_run_id=parent)
            except (Exception, asyncio.CancelledError) as original:
                if len(log.attempts) == before + 1:
                    try:
                        await commit(None)
                    # Report the role error even if saving its checkpoint fails.
                    except (Exception, asyncio.CancelledError) as checkpoint_error:  # noqa: BLE001
                        original.add_note(f"checkpoint publication failed: {type(checkpoint_error).__name__}")
                raise
            await commit(None)
    if head is None:
        raise RuntimeError("role matrix initialization did not commit")
    await save_role_result(bundle_directory / "result", head.verified, environment=environment)
    return head
