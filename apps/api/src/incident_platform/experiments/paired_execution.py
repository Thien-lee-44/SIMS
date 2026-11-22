"""Sequential frozen-matrix execution and resume over the existing B1/B2 runner."""

import asyncio
from collections import deque
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

from incident_platform.experiments.acceptance_archive import (
    AcceptanceFileCheckpointStore,
    write_acceptance_export,
)
from incident_platform.experiments.durable_archive import (
    DurableFileCheckpointStore,
    write_durable_v3_export,
)
from incident_platform.experiments.export import ExportIntegrityError
from incident_platform.experiments.full_acceptance import FullAcceptanceBinding
from incident_platform.experiments.paired_archive import write_v3_export
from incident_platform.experiments.paired_checkpoint import CheckpointStore, CommittedCheckpoint
from incident_platform.experiments.paired_plan import (
    FrozenExecutionPlan,
    ReservedAttempt,
    derive_execution_configs,
    snapshot_plan,
)
from incident_platform.experiments.paired_runner import InMemoryAttemptLogV3, run_attempt_v3
from incident_platform.experiments.records import CostMeasurement, RunUsage
from incident_platform.experiments.runner import AttemptEnvironment
from incident_platform.experiments.source_archive import SourceArchiveDependencies
from incident_platform.inference.model import Measurement
from incident_platform.persistence import PostgresStore


class UncertainExecutionError(ExportIntegrityError):
    """A committed reservation has no committed observed outcome; never auto-repeat it."""


async def execute_frozen_batch(
    plan: FrozenExecutionPlan,
    environment: AttemptEnvironment,
    *,
    checkpoint_store: CheckpointStore | DurableFileCheckpointStore | AcceptanceFileCheckpointStore,
    bundle_directory: Path,
    source_dependencies: SourceArchiveDependencies | None = None,
    b2_store: PostgresStore | None = None,
    acceptance: FullAcceptanceBinding | None = None,
) -> CommittedCheckpoint:
    checked = snapshot_plan(plan)
    planned = derive_execution_configs(checked, environment.catalog)
    if isinstance(checkpoint_store, AcceptanceFileCheckpointStore):
        if acceptance is not checkpoint_store.acceptance or b2_store is not checkpoint_store.store:
            raise ExportIntegrityError("acceptance execution requires matching installed owners")
        for config, _ in planned:
            checkpoint_store.acceptance.snapshot(config)
    elif acceptance is not None:
        raise ExportIntegrityError("acceptance execution requires its async checkpoint owner")
    durable = isinstance(checkpoint_store, DurableFileCheckpointStore) or (
        isinstance(checkpoint_store, AcceptanceFileCheckpointStore) and checkpoint_store.store is not None
    )
    if durable != (b2_store is not None) or (
        isinstance(checkpoint_store, DurableFileCheckpointStore)
        and checkpoint_store.store is not b2_store
    ):
        raise ExportIntegrityError("durable execution requires its matching installed checkpoint owner")
    head = (
        await checkpoint_store.latest(checked)
        if isinstance(checkpoint_store, DurableFileCheckpointStore | AcceptanceFileCheckpointStore)
        else checkpoint_store.latest(checked)
    )
    log = InMemoryAttemptLogV3()
    if head is not None:
        if head.verified.manifest.in_flight is not None:
            raise UncertainExecutionError(
                "reserved attempt has unknown outcome/usage; application reconciliation is required"
            )
        for attempt in head.verified.attempts:
            log.reserve(attempt.record.run_id, attempt.record.trace_id)
            log.add(attempt)

    async def commit(pending: ReservedAttempt | None) -> CommittedCheckpoint:
        nonlocal head
        sequence = head.sequence + 1 if head is not None else 0
        target = bundle_directory / f"checkpoint-{sequence:08d}"
        if acceptance is not None:
            await write_acceptance_export(
                target, acceptance=acceptance, store=b2_store, plan=checked,
                catalog=environment.catalog, attempts=log.attempts,
                export_id=f"checkpoint-{sequence:08d}", created_at=environment.clock().isoformat(),
                checkpoint_sequence=sequence,
                parent_manifest_sha256=head.manifest_sha256 if head is not None else None,
                in_flight=pending, source_dependencies=source_dependencies,
            )
        elif b2_store is not None:
            await write_durable_v3_export(
                target,
                store=b2_store,
                plan=checked,
                catalog=environment.catalog,
                attempts=log.attempts,
                export_id=f"checkpoint-{sequence:08d}",
                created_at=environment.clock().isoformat(),
                checkpoint_sequence=sequence,
                parent_manifest_sha256=head.manifest_sha256 if head is not None else None,
                in_flight=pending,
                source_dependencies=source_dependencies,
            )
        else:
            write_v3_export(
                target,
                plan=checked,
                catalog=environment.catalog,
                attempts=log.attempts,
                export_id=f"checkpoint-{sequence:08d}",
                created_at=environment.clock().isoformat(),
                checkpoint_sequence=sequence,
                parent_manifest_sha256=head.manifest_sha256 if head is not None else None,
                in_flight=pending,
                source_dependencies=source_dependencies,
            )
        head = (
            await checkpoint_store.commit(target, plan=checked, parent=head)
            if isinstance(checkpoint_store, DurableFileCheckpointStore | AcceptanceFileCheckpointStore)
            else checkpoint_store.commit(target, plan=checked, parent=head)
        )
        return head

    if head is None:
        await commit(None)
    for config, _ in planned:
        while True:
            chain = [a for a in log.attempts if a.record.config_id == config.config_id]
            policy = config.common_factors.inference.retry
            if chain and (
                chain[-1].record.failure_class not in policy.retry_on
                or len(chain) >= policy.max_attempts
            ):
                break
            parent = chain[-1].record.run_id if chain else None
            reserved = ReservedAttempt(
                run_id=environment.new_id(),
                trace_id=environment.new_id(),
                config_id=config.config_id,
                retry_of_run_id=parent,
                usage=_unknown_usage(),
            )
            await commit(reserved)
            attempt_environment = replace(
                environment,
                prompt=checked.prompt_for(config),
                new_id=_reserved_ids(reserved, environment.new_id),
            )
            before = len(log.attempts)
            try:
                await run_attempt_v3(
                    config,
                    attempt_environment,
                    log,
                    trace_limits=checked.trace_limits,
                    retry_of_run_id=parent,
                    b2_store=b2_store,
                    acceptance=acceptance,
                )
            except (Exception, asyncio.CancelledError) as original:
                if len(log.attempts) == before + 1:
                    try:
                        await commit(None)
                    except (Exception, asyncio.CancelledError) as checkpoint_error:  # noqa: BLE001 - original failure wins
                        original.add_note(
                            f"checkpoint publication failed: {type(checkpoint_error).__name__}"
                        )
                raise
            await commit(None)
    if head is None:
        raise RuntimeError("frozen matrix initialization did not commit")
    return head


def _unknown_usage() -> RunUsage:
    reason = "uncommitted-attempt-outcome-unknown"
    unknown = Measurement.unavailable(reason)
    return RunUsage(
        agent_calls=unknown,
        llm_calls=unknown,
        tool_calls=unknown,
        retrieval_calls=unknown,
        input_tokens=unknown,
        output_tokens=unknown,
        provider_latency_ms=unknown,
        provider_cost=CostMeasurement.unavailable(reason),
    )


def _reserved_ids(reserved: ReservedAttempt, original: Callable[[], str]) -> Callable[[], str]:
    ids = deque((reserved.run_id, reserved.trace_id))
    return lambda: ids.popleft() if ids else original()
