"""Check the plan and receipts before resuming tool runs."""

from dataclasses import replace
from pathlib import Path

from incident_platform.experiments.storage.run_records import STATE_SAVE_UNCONFIRMED
from incident_platform.experiments.inputs.tool_run_plan import SourceToolRunPlan
from incident_platform.experiments.runs.run_tool_cases import CommonAttemptEnvironment
from incident_platform.experiments.storage.batch_export import MANIFEST_PATH
from incident_platform.experiments.storage.check_saved_tool_runs import (
    checkpoint_verification_operation,
)
from incident_platform.experiments.storage.checkpoint_checks import (
    CheckpointBytes,
    RunCheckpointStore,
    SavedRunCheckpoint,
)
from incident_platform.experiments.storage.paired_checkpoints import CheckpointConflictError
from incident_platform.experiments.storage.replay_roles import typed_bytes
from incident_platform.experiments.storage.tool_run_archive import (
    VerifiedCommonExport,
    verify_common_export,
)

CommittedCommonCheckpoint = SavedRunCheckpoint[VerifiedCommonExport]


def _progress(previous: CommittedCommonCheckpoint | None, current: VerifiedCommonExport) -> None:
    manifest = current.manifest
    if previous is None:
        if manifest.checkpoint_sequence != 0 or current.attempts or manifest.in_flight is not None:
            raise CheckpointConflictError("checkpoint authority starts with the full unexecuted plan")
        return
    prior = previous.verified
    if (manifest.checkpoint_sequence != previous.sequence + 1
        or manifest.parent_manifest_sha256 != previous.manifest_sha256
        or typed_bytes(manifest.plan) != typed_bytes(prior.manifest.plan)):
        raise CheckpointConflictError("checkpoint does not extend exact installed parent/plan")
    for path, data in prior.content.items():
        if path != MANIFEST_PATH and current.content.get(path) != data:
            raise CheckpointConflictError("checkpoint rewrote original artifact bytes")
    if manifest.runs[:len(prior.manifest.runs)] != prior.manifest.runs:
        raise CheckpointConflictError("checkpoint dropped or reordered original attempts")
    added = current.attempts[len(prior.attempts):]
    reservation = prior.manifest.in_flight
    if reservation is None:
        if added or manifest.in_flight is None:
            raise CheckpointConflictError("Save a separate reservation for each dispatch.")
    else:
        if len(added) != 1 or manifest.in_flight is not None:
            raise CheckpointConflictError("uncertain execution cannot be cleared or repeated")
        run = added[0].record
        if (run.run_id, run.trace_id, run.config_id, run.retry_of_run_id) != (
            reservation.run_id, reservation.trace_id, reservation.config_id, reservation.retry_of_run_id):
            raise CheckpointConflictError("outcome differs from original committed reservation")
        if run.state_commit_status == STATE_SAVE_UNCONFIRMED:
            raise CheckpointConflictError("Keep the reservation while the source read or state change result is unknown.")


class CommonCheckpointStore(RunCheckpointStore[SourceToolRunPlan, VerifiedCommonExport]):
    def __init__(self, authority_directory: Path, environment: CommonAttemptEnvironment) -> None:
        self.environment = environment

        async def verify(directory: Path, plan: SourceToolRunPlan) -> VerifiedCommonExport:
            return await verify_common_export(directory, environment=self.environment, expected_plan=plan)

        super().__init__(authority_directory, plan_bytes=typed_bytes, verify=verify,
            metadata=lambda value: CheckpointBytes(value.manifest.checkpoint_sequence,
                value.manifest.parent_manifest_sha256, value.content), progress=_progress)


    async def latest(self, plan: SourceToolRunPlan) -> CommittedCommonCheckpoint | None:
        with checkpoint_verification_operation(self.environment) as operation:
            result = await super().latest(plan)
            return None if result is None else replace(result, verified=replace(result.verified,
                output_reviews_during_check=operation.output_reviews_during_check))

    async def commit(self, directory: Path, *, plan: SourceToolRunPlan,
                     parent: CommittedCommonCheckpoint | None) -> CommittedCommonCheckpoint:
        with checkpoint_verification_operation(self.environment) as operation:
            result = await super().commit(directory, plan=plan, parent=parent)
            return replace(result, verified=replace(result.verified,
                output_reviews_during_check=operation.output_reviews_during_check))
