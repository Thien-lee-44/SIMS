"""Application-owned B3 checkpoint receipts; imported archives grant no resume."""

from pathlib import Path

from incident_platform.experiments.checkpoint_receipts import (
    CheckpointBytes,
    OwnedCheckpoint,
    OwnedCheckpointStore,
)
from incident_platform.experiments.export import MANIFEST_PATH
from incident_platform.experiments.paired_checkpoint import CheckpointConflictError
from incident_platform.experiments.role_archive import VerifiedRoleExport, verify_role_export
from incident_platform.experiments.role_records import RoleExecutionPlan
from incident_platform.experiments.role_replay import typed_bytes
from incident_platform.experiments.role_runner import RoleAttemptEnvironment

CommittedRoleCheckpoint = OwnedCheckpoint[VerifiedRoleExport]


def _progress(previous: CommittedRoleCheckpoint | None, current: VerifiedRoleExport) -> None:
    manifest = current.manifest
    if previous is None:
        if manifest.checkpoint_sequence != 0 or current.attempts or manifest.in_flight is not None:
            raise CheckpointConflictError("checkpoint authority starts with an unexecuted plan")
        return
    prior = previous.verified
    if (manifest.checkpoint_sequence != previous.sequence + 1
        or manifest.parent_manifest_sha256 != previous.manifest_sha256
        or typed_bytes(manifest.plan) != typed_bytes(prior.manifest.plan)):
        raise CheckpointConflictError("checkpoint does not extend its exact installed parent/plan")
    for path, data in prior.content.items():
        if path != MANIFEST_PATH and current.content.get(path) != data:
            raise CheckpointConflictError("checkpoint rewrote retained artifact bytes")
    if manifest.runs[:len(prior.manifest.runs)] != prior.manifest.runs:
        raise CheckpointConflictError("checkpoint dropped or reordered attempts")
    new = current.attempts[len(prior.attempts):]
    pending = prior.manifest.in_flight
    if pending is None:
        if new or manifest.in_flight is None:
            raise CheckpointConflictError("dispatch needs its own committed reservation")
    else:
        if len(new) != 1 or manifest.in_flight is not None:
            raise CheckpointConflictError("uncertain execution cannot be cleared or repeated")
        run = new[0].record
        if (run.run_id, run.trace_id, run.config_id, run.retry_of_run_id) != (
            pending.run_id, pending.trace_id, pending.config_id, pending.retry_of_run_id):
            raise CheckpointConflictError("outcome does not reconcile the committed reservation")


class RoleCheckpointStore(OwnedCheckpointStore[RoleExecutionPlan, VerifiedRoleExport]):
    def __init__(self, authority_directory: Path, environment: RoleAttemptEnvironment) -> None:
        self.environment = environment

        async def verify(directory: Path, plan: RoleExecutionPlan) -> VerifiedRoleExport:
            return await verify_role_export(directory, environment=self.environment, expected_plan=plan)

        super().__init__(authority_directory, plan_bytes=typed_bytes, verify=verify,
            metadata=lambda value: CheckpointBytes(value.manifest.checkpoint_sequence,
                value.manifest.parent_manifest_sha256, value.content), progress=_progress)
