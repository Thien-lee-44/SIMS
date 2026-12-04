"""Check the recorded plan and reservations before resuming a batch."""

from pathlib import Path
from typing import cast

from pydantic import JsonValue

from incident_platform.common.json_bytes import write_stable_json
from incident_platform.contracts.source_copy import copy_source_values
from incident_platform.experiments.inputs.benchmark_plan import (
    BenchmarkPlan,
    UnfinishedBenchmarkAttempt,
)
from incident_platform.experiments.runs.finish_case import DECISION_SAVE_RUNNING
from incident_platform.experiments.storage.batch_export import MANIFEST_PATH
from incident_platform.experiments.storage.benchmark_archive import (
    InspectedBenchmark,
    SourceLoader,
    inspect_benchmark,
)
from incident_platform.experiments.storage.checkpoint_checks import (
    CheckpointBytes,
    RunCheckpointStore,
    SavedRunCheckpoint,
)
from incident_platform.experiments.storage.paired_checkpoints import CheckpointConflictError
from incident_platform.experiments.storage.replay_roles import typed_bytes
from incident_platform.experiments.storage.run_records import STATE_SAVE_UNCONFIRMED

BenchmarkCheckpoint = SavedRunCheckpoint[InspectedBenchmark]


def _same(left: object, right: object) -> bool:
    return write_stable_json(cast(JsonValue, copy_source_values(left))) == write_stable_json(cast(JsonValue, copy_source_values(right)))


def _prefix(prior: tuple[object, ...], current: tuple[object, ...], label: str) -> None:
    if not _same(current[:len(prior)], prior):
        raise CheckpointConflictError(f"The earlier {label} records have changed.")


def check_attempt_progress(prior: UnfinishedBenchmarkAttempt, current: UnfinishedBenchmarkAttempt) -> None:
    if typed_bytes(prior.reservation) != typed_bytes(current.reservation):
        raise CheckpointConflictError("The unfinished attempt changed its original reservation.")
    for key, value in prior.inputs.items():
        if current.inputs.get(key) != value:
            raise CheckpointConflictError("original request/source/tool bytes changed")
    for name in ("action_trace", "ingestion_trace"):
        before, after = getattr(prior, name), getattr(current, name)
        if before is not None:
            if after is None or typed_bytes(before.model_copy(update={"events": (), "trace_status": "open"})) != typed_bytes(after.model_copy(update={"events": (), "trace_status": "open"})):
                raise CheckpointConflictError("original trace identity/settings changed")
            _prefix(before.events, after.events, name)
    old, new = prior.execution, current.execution
    if old is not None:
        if new is None:
            raise CheckpointConflictError("original execution observations disappeared")
        for field in ("run_id", "trace_id", "incident_id", "run_method", "scenario_run"):
            if not _same(getattr(old, field), getattr(new, field)):
                raise CheckpointConflictError("original execution identity/source changed")
        before_calls, after_calls = old.call_prefix, new.call_prefix
        if len(after_calls) < len(before_calls):
            raise CheckpointConflictError("original call reservation disappeared")
        for index, before_call in enumerate(before_calls):
            after_call = after_calls[index]
            if typed_bytes(before_call.request) != typed_bytes(after_call.request) or typed_bytes(before_call.scope) != typed_bytes(after_call.scope):
                raise CheckpointConflictError("original request/reservation scope changed")
            if before_call.result is not None and typed_bytes(before_call) != typed_bytes(after_call):
                raise CheckpointConflictError("actual call result changed")
            if before_call.result is None and len(after_calls) != len(before_calls):
                raise CheckpointConflictError("unknown result cannot be bypassed by another dispatch")
        if len(after_calls) > len(before_calls) and (len(after_calls) != len(before_calls) + 1 or after_calls[-1].result is not None):
            raise CheckpointConflictError("new dispatch must begin as one unobserved reservation")
        for field in ("payload_scopes", "tools", "tool_updates", "role_events"):
            _prefix(getattr(old, field), getattr(new, field), field)
        for field in ("planning_call_id", "payload_adaptation", "candidate", "verifier_call_id", "acceptance", "role_execution"):
            before = getattr(old, field)
            if before is not None and not _same(before, getattr(new, field)):
                raise CheckpointConflictError(f"original {field} changed after observation")
    elif new is not None and any(call.result is not None for call in new.call_prefix):
        raise CheckpointConflictError("An imported model call cannot authorize a new request.")
    if prior.active_history is not None:
        if current.active_history is None or prior.active_history.saved_state_bytes != current.active_history.saved_state_bytes:
            raise CheckpointConflictError("The saved starting state changed.")
        _prefix(prior.active_history.deltas, current.active_history.deltas, "native active State")
    old_actions, new_actions = prior.finish_attempts, current.finish_attempts
    if len(new_actions) < len(old_actions) or len(new_actions) > len(old_actions) + 1:
        raise CheckpointConflictError("final stage inventory changed without original admission")
    for index, before_action in enumerate(old_actions):
        after_action = new_actions[index]
        if before_action.status != DECISION_SAVE_RUNNING:
            if typed_bytes(before_action) != typed_bytes(after_action):
                raise CheckpointConflictError("original final observation changed")
        else:
            for name in ("action_id", "run_id", "trace_id", "incident_id", "config", "operation", "selector", "acceptance_basis", "started_at"):
                if not _same(getattr(before_action, name), getattr(after_action, name)):
                    raise CheckpointConflictError("final operation changed its original intent/basis")
            if before_action.request is not None and not _same(before_action.request, after_action.request):
                raise CheckpointConflictError("original final command changed")
            if len(new_actions) != len(old_actions):
                raise CheckpointConflictError("unknown final stage blocks another operation")
    if len(new_actions) > len(old_actions) and new_actions[-1].status != DECISION_SAVE_RUNNING:
        raise CheckpointConflictError("final effects require a committed original start")


def benchmark_progress(previous: BenchmarkCheckpoint | None, current: InspectedBenchmark) -> None:
    manifest = current.manifest
    if previous is None:
        if manifest.checkpoint_sequence != 0 or current.attempts or manifest.in_flight is not None:
            raise CheckpointConflictError("The progress store starts with the complete plan before it runs.")
        return
    prior = previous.verified
    if (manifest.checkpoint_sequence != previous.sequence + 1 or manifest.parent_manifest_sha256 != previous.manifest_sha256
        or typed_bytes(manifest.plan) != typed_bytes(prior.manifest.plan)):
        raise CheckpointConflictError("checkpoint differs from exact installed parent/plan")
    for path, data in prior.content.items():
        if path != MANIFEST_PATH and current.content.get(path) != data:
            raise CheckpointConflictError("checkpoint rewrote earlier immutable artifacts")
    _prefix(prior.manifest.runs, manifest.runs, "attempt")
    added = current.attempts[len(prior.attempts):]
    previous_unfinished_attempt, unfinished_attempt = prior.manifest.in_flight, manifest.in_flight
    if previous_unfinished_attempt is None:
        if added or unfinished_attempt is None or unfinished_attempt.execution is not None or unfinished_attempt.finish_attempts:
            raise CheckpointConflictError("new execution begins with an empty reserved attempt")
    elif unfinished_attempt is not None:
        if added:
            raise CheckpointConflictError("This checkpoint cannot add finished results while keeping an unfinished attempt.")
        check_attempt_progress(previous_unfinished_attempt, unfinished_attempt)
    else:
        if len(added) != 1:
            raise CheckpointConflictError("unknown original attempt cannot be dropped/repeated")
        result = added[0]
        run = result.record
        if (run.run_id, run.trace_id, run.config_id, run.retry_of_run_id) != (
            previous_unfinished_attempt.reservation.run_id, previous_unfinished_attempt.reservation.trace_id, previous_unfinished_attempt.reservation.config_id, previous_unfinished_attempt.reservation.retry_of_run_id
        ) or run.state_commit_status == STATE_SAVE_UNCONFIRMED:
            raise CheckpointConflictError("published result differs from reserved or unresolved attempt")
        final = UnfinishedBenchmarkAttempt(reservation=previous_unfinished_attempt.reservation, execution=result.execution,
            action_trace=result.action_trace, ingestion_trace=result.ingestion_trace,
            recovery=result.recovery, inputs={key: value.decode() for key, value in result.inputs.items()},
            finish_attempts=result.finish_attempts, active_history=result.active_history)
        check_attempt_progress(previous_unfinished_attempt, final)
        if any(call.result is None for call in result.execution.call_prefix) or any(action.status in {DECISION_SAVE_RUNNING, "unresolved"} for action in result.finish_attempts):
            raise CheckpointConflictError("Keep the original reservation when the dispatch or result is unknown.")


class BenchmarkCheckpointStore(RunCheckpointStore[BenchmarkPlan, InspectedBenchmark]):
    """Save benchmark checkpoints and check their saved files."""

    def __init__(self, authority_directory: Path, *, source: SourceLoader) -> None:
        self.source = source
        async def inspect(directory: Path, plan: BenchmarkPlan) -> InspectedBenchmark:
            return await inspect_benchmark(directory, source=source, expected_plan=plan)

        super().__init__(authority_directory, plan_bytes=typed_bytes, verify=inspect,
            metadata=lambda value: CheckpointBytes(value.manifest.checkpoint_sequence,
                value.manifest.parent_manifest_sha256, value.content), progress=benchmark_progress)
