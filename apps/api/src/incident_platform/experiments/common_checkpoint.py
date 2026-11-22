"""Common output3 adapter over shared application-owned checkpoint receipt I/O."""

from dataclasses import replace
from pathlib import Path

from incident_platform.experiments.checkpoint_receipts import (
    CheckpointBytes,
    OwnedCheckpoint,
    OwnedCheckpointStore,
)
from incident_platform.experiments.common_archive import VerifiedCommonExport, verify_common_export
from incident_platform.experiments.common_plan import FrozenCommonPlan
from incident_platform.experiments.common_replay import checkpoint_verification_operation
from incident_platform.experiments.common_runner import CommonAttemptEnvironment
from incident_platform.experiments.export import MANIFEST_PATH
from incident_platform.experiments.paired_checkpoint import CheckpointConflictError
from incident_platform.experiments.role_replay import typed_bytes

CommittedCommonCheckpoint = OwnedCheckpoint[VerifiedCommonExport]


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
    pending = prior.manifest.in_flight
    if pending is None:
        if added or manifest.in_flight is None:
            raise CheckpointConflictError("each dispatch needs its own committed reservation")
    else:
        if len(added) != 1 or manifest.in_flight is not None:
            raise CheckpointConflictError("uncertain execution cannot be cleared or repeated")
        run = added[0].record
        if (run.run_id, run.trace_id, run.config_id, run.retry_of_run_id) != (
            pending.run_id, pending.trace_id, pending.config_id, pending.retry_of_run_id):
            raise CheckpointConflictError("outcome differs from original committed reservation")
        if run.state_commit_status == "unresolved":
            raise CheckpointConflictError("uncertain source/State ownership must retain reservation")


class CommonCheckpointStore(OwnedCheckpointStore[FrozenCommonPlan, VerifiedCommonExport]):
    def __init__(self, authority_directory: Path, environment: CommonAttemptEnvironment) -> None:
        self.environment = environment

        async def verify(directory: Path, plan: FrozenCommonPlan) -> VerifiedCommonExport:
            return await verify_common_export(directory, environment=self.environment, expected_plan=plan)

        super().__init__(authority_directory, plan_bytes=typed_bytes, verify=verify,
            metadata=lambda value: CheckpointBytes(value.manifest.checkpoint_sequence,
                value.manifest.parent_manifest_sha256, value.content), progress=_progress)


    async def latest(self, plan: FrozenCommonPlan) -> CommittedCommonCheckpoint | None:
        with checkpoint_verification_operation(self.environment) as operation:
            result = await super().latest(plan)
            return None if result is None else replace(result, verified=replace(result.verified,
                offline_assessments=operation.offline_assessments))

    async def commit(self, directory: Path, *, plan: FrozenCommonPlan,
                     parent: CommittedCommonCheckpoint | None) -> CommittedCommonCheckpoint:
        with checkpoint_verification_operation(self.environment) as operation:
            result = await super().commit(directory, plan=plan, parent=parent)
            return replace(result, verified=replace(result.verified,
                offline_assessments=operation.offline_assessments))
