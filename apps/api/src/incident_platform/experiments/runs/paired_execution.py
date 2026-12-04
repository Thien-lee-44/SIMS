"""Run or resume the saved B1/B2 plan."""

import asyncio
from collections import deque
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

from incident_platform.experiments.inputs.paired_plan import (
    PairedRunPlan,
    ReservedAttempt,
    copy_run_plan,
    build_execution_configs,
)
from incident_platform.experiments.runs.evidence_attempt import AttemptEnvironment
from incident_platform.experiments.runs.paired_runner import PairedAttemptLog, run_paired_attempt
from incident_platform.experiments.storage.acceptance_archive import (
    AcceptanceFileCheckpointStore,
    save_acceptance_archive,
    verify_acceptance_export,
)
from incident_platform.experiments.storage.batch_export import ExportIntegrityError
from incident_platform.experiments.storage.paired_archive import (
    CheckedRawAndStateExport,
    check_saved_paired_runs,
    save_paired_archive,
    save_paired_result,
)
from incident_platform.experiments.storage.paired_checkpoints import (
    CheckpointStore,
    CommittedCheckpoint,
)
from incident_platform.experiments.storage.run_records import CostMeasurement, RunUsage
from incident_platform.experiments.storage.source_archive import SourceArchiveDependencies
from incident_platform.experiments.storage.state_archive import (
    DurableFileCheckpointStore,
    check_saved_state_results,
    save_state_results,
)
from incident_platform.inference.model import Measurement
from incident_platform.output.full_acceptance import FullAcceptanceBinding
from incident_platform.persistence import PostgresStore

PAIRED_RESULT_DIRECTORY = "result"


class UncertainExecutionError(ExportIntegrityError):
    """A committed reservation has no committed observed outcome; never auto-repeat it."""


async def run_paired_batch(
    plan: PairedRunPlan,
    environment: AttemptEnvironment,
    *,
    checkpoint_store: CheckpointStore | DurableFileCheckpointStore | AcceptanceFileCheckpointStore,
    bundle_directory: Path,
    source_dependencies: SourceArchiveDependencies | None = None,
    b2_store: PostgresStore | None = None,
    acceptance: FullAcceptanceBinding | None = None,
) -> CommittedCheckpoint:
    checked = copy_run_plan(plan)
    planned = build_execution_configs(checked, environment.catalog)
    if isinstance(checkpoint_store, AcceptanceFileCheckpointStore):
        if acceptance is not checkpoint_store.acceptance or b2_store is not checkpoint_store.store:
            raise ExportIntegrityError("The output check needs the components installed for this run.")
        for config, _ in planned:
            checkpoint_store.acceptance.check_for_run(config)
    elif acceptance is not None:
        raise ExportIntegrityError("The output check needs the store that saves its progress.")
    durable = isinstance(checkpoint_store, DurableFileCheckpointStore) or (
        isinstance(checkpoint_store, AcceptanceFileCheckpointStore) and checkpoint_store.store is not None
    )
    if durable != (b2_store is not None) or (
        isinstance(checkpoint_store, DurableFileCheckpointStore)
        and checkpoint_store.store is not b2_store
    ):
        raise ExportIntegrityError("This run needs its original progress store.")
    head = (
        await checkpoint_store.latest(checked)
        if isinstance(checkpoint_store, DurableFileCheckpointStore | AcceptanceFileCheckpointStore)
        else checkpoint_store.latest(checked)
    )
    log = PairedAttemptLog()
    if head is not None:
        if head.verified.manifest.in_flight is not None:
            raise UncertainExecutionError(
                "The application must check how the reserved attempt ended and what it used."
            )
        for attempt in head.verified.attempts:
            log.reserve(attempt.record.run_id, attempt.record.trace_id)
            log.add(attempt)

    async def commit(reservation: ReservedAttempt | None) -> CommittedCheckpoint:
        nonlocal head
        sequence = head.sequence + 1 if head is not None else 0
        target = bundle_directory / f"checkpoint-{sequence:08d}"
        if acceptance is not None:
            await save_acceptance_archive(
                target, acceptance=acceptance, store=b2_store, plan=checked,
                catalog=environment.catalog, attempts=log.attempts,
                export_id=f"checkpoint-{sequence:08d}", created_at=environment.clock().isoformat(),
                checkpoint_sequence=sequence,
                parent_manifest_sha256=head.manifest_sha256 if head is not None else None,
                in_flight=reservation, source_dependencies=source_dependencies,
                checkpoint=True,
            )
        elif b2_store is not None:
            await save_state_results(
                target,
                store=b2_store,
                plan=checked,
                catalog=environment.catalog,
                attempts=log.attempts,
                export_id=f"checkpoint-{sequence:08d}",
                created_at=environment.clock().isoformat(),
                checkpoint_sequence=sequence,
                parent_manifest_sha256=head.manifest_sha256 if head is not None else None,
                in_flight=reservation,
                source_dependencies=source_dependencies,
                checkpoint=True,
            )
        else:
            save_paired_archive(
                target,
                plan=checked,
                catalog=environment.catalog,
                attempts=log.attempts,
                export_id=f"checkpoint-{sequence:08d}",
                created_at=environment.clock().isoformat(),
                checkpoint_sequence=sequence,
                parent_manifest_sha256=head.manifest_sha256 if head is not None else None,
                in_flight=reservation,
                source_dependencies=source_dependencies,
                checkpoint=True,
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
                await run_paired_attempt(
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
                    # Report the run error even if saving its checkpoint fails.
                    except (Exception, asyncio.CancelledError) as checkpoint_error:  # noqa: BLE001
                        original.add_note(
                            f"checkpoint publication failed: {type(checkpoint_error).__name__}"
                        )
                raise
            await commit(None)
    if head is None:
        raise RuntimeError("saved matrix initialization did not commit")

    async def inspect_result(path: Path) -> CheckedRawAndStateExport:
        if acceptance is not None:
            return await verify_acceptance_export(
                path, acceptance=acceptance, store=b2_store, expected_plan=checked,
                source_dependencies=source_dependencies,
            )
        if b2_store is not None:
            return await check_saved_state_results(
                path, store=b2_store, expected_plan=checked, source_dependencies=source_dependencies,
            )
        return check_saved_paired_runs(path, expected_plan=checked, source_dependencies=source_dependencies)

    await save_paired_result(head.directory.parent / PAIRED_RESULT_DIRECTORY, head, inspect_result)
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
