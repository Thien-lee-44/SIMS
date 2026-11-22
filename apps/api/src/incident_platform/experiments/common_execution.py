"""Output3 adapter using shared reservation/attempt/retry checkpoint primitives."""

from dataclasses import replace
from pathlib import Path

from incident_platform.experiments.attempt_matrix import (
    AttemptCell,
    AttemptObservation,
    run_reserved_matrix,
)
from incident_platform.experiments.common_archive import write_common_export
from incident_platform.experiments.common_checkpoint import (
    CommittedCommonCheckpoint,
    CommonCheckpointStore,
)
from incident_platform.experiments.common_plan import FrozenCommonPlan
from incident_platform.experiments.common_runner import (
    CommonAttemptEnvironment,
    InMemoryCommonAttemptLog,
    common_source,
    run_common_attempt,
)
from incident_platform.experiments.export import ExportIntegrityError
from incident_platform.experiments.output_execution_records import require_single_agent_producer
from incident_platform.experiments.paired_execution import (
    UncertainExecutionError,
    _reserved_ids,
)
from incident_platform.experiments.paired_plan import ReservedAttempt


async def execute_common_batch(plan: FrozenCommonPlan, environment: CommonAttemptEnvironment, *,
    checkpoint_store: CommonCheckpointStore, bundle_directory: Path,
) -> CommittedCommonCheckpoint:
    checked = FrozenCommonPlan.model_validate(plan)
    if checkpoint_store.environment is not environment:
        raise ExportIntegrityError("execution requires the same installed checkpoint source owners")
    for config in checked.configs:
        require_single_agent_producer(config)
        common_source(config, environment)
    head = await checkpoint_store.latest(checked)
    log = InMemoryCommonAttemptLog()
    if head is not None:
        if head.verified.manifest.in_flight is not None:
            raise UncertainExecutionError("reserved common-tool outcome is unknown; explicit application reconciliation required")
        for attempt in head.verified.attempts:
            log.reserve(attempt.record.run_id, attempt.record.trace_id)
            log.add(attempt)

    async def commit(pending: ReservedAttempt | None) -> CommittedCommonCheckpoint:
        nonlocal head
        sequence = head.sequence + 1 if head is not None else 0
        target = bundle_directory / f"checkpoint-{sequence:08d}"
        await write_common_export(target, plan=checked, attempts=log.attempts, environment=environment,
            export_id=f"checkpoint-{sequence:08d}", created_at=environment.clock().isoformat(),
            checkpoint_sequence=sequence, parent_manifest_sha256=head.manifest_sha256 if head else None,
            in_flight=pending)
        head = await checkpoint_store.commit(target, plan=checked, parent=head)
        return head

    if head is None:
        await commit(None)
    configs = {config.config_id: config for config in checked.configs}

    async def publish(pending: ReservedAttempt | None) -> None:
        await commit(pending)

    async def execute(pending: ReservedAttempt) -> None:
        attempt_environment = replace(environment, new_id=_reserved_ids(pending, environment.new_id))
        await run_common_attempt(configs[pending.config_id], attempt_environment, log,
                                 retry_of_run_id=pending.retry_of_run_id)

    await run_reserved_matrix(
        tuple(AttemptCell(config.config_id, config.common_factors.inference.retry) for config in checked.configs),
        observations=lambda: tuple(AttemptObservation(a.record.config_id, a.record.run_id, a.record.failure_class)
                                   for a in log.attempts),
        new_id=environment.new_id, commit=publish, execute=execute,
        # This adapter has no per-call publication latch. Keep its existing
        # checkpoint validation/quarantine of the original failed export bytes.
        can_finalize=lambda pending: True,
    )
    if head is None:
        raise RuntimeError("common-tool matrix initialization did not commit")
    return head
