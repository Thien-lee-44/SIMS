"""Record the check and the outcome of a final decision."""

import asyncio
import math
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Final, Literal, Self, get_args

from pydantic import model_validator

from incident_platform.contracts.fields import StableId
from incident_platform.contracts.timestamps import UtcTimestamp, normalize_timestamp
from incident_platform.experiments.storage.benchmark_state_history import uncertain_state_outcome
from incident_platform.inference.model import Measurement, NonNegativeInt
from incident_platform.output.full_model import FullRecord
from incident_platform.output.model import OutputKind
from incident_platform.persistence.decisions.final_decision_commands import _digest, _wire
from incident_platform.persistence.decisions.final_decision_records import (
    DECISION_COMMITTED,
    DecisionCommandOutcome,
    DecisionCommandRequest,
    SharedReviewIntent,
)
from incident_platform.persistence.roles.finish_fixed_role_run import SeparateVerifierFinishRequest
from incident_platform.state.binding import StateBinding, StateHashRef
from incident_platform.tracing.model import ModelBenchmarkSettingsReference


class CheckpointFinishRequest(FullRecord):
    """Read the result through the installed file store."""

    schema_id: Literal["checkpoint_finish_request"]
    service_id: StableId
    run_id: StableId
    checkpoint_sequence: NonNegativeInt
    checkpoint_hash: StateHashRef


RunFinishKind = Literal["run_finish_record"]
RUN_FINISH_RECORD: Final = get_args(RunFinishKind)[0]
FINISH_TIME_UNAVAILABLE: Final = "finish_time_unavailable"


DECISION_SAVE_RUNNING: Final = "running"


DECISION_SAVE_COMPLETED: Final = "completed"
DECISION_SAVE_CANCELLED: Final = "cancelled"
DECISION_SAVE_FAILED: Final = "failed"
DECISION_SAVE_UNRESOLVED: Final = "unresolved"


class RunFinishRecord(FullRecord):
    schema_id: RunFinishKind
    action_id: StableId
    run_id: StableId
    trace_id: StableId
    incident_id: StableId
    config: ModelBenchmarkSettingsReference
    operation: Literal["submit"]
    selector: CheckpointFinishRequest | SeparateVerifierFinishRequest
    acceptance_basis: StateBinding
    status: Literal["running", "completed", "failed", "cancelled", "unresolved"]
    started_at: UtcTimestamp | None
    finished_at: UtcTimestamp | None
    duration_ms: Measurement
    timing_unavailable_reason: StableId | None
    request: DecisionCommandRequest | None
    outcome: DecisionCommandOutcome | None
    error_code: StableId | None

    @model_validator(mode="after")
    def _join(self) -> Self:
        if (self.acceptance_basis.run_id, self.acceptance_basis.incident_id) != (self.run_id, self.incident_id):
            raise ValueError("The final step belongs to another run or incident.")
        if self.request is not None:
            intent = self.request.intent
            if (
                not isinstance(intent, SharedReviewIntent)
                or intent.kind != OutputKind.WITH_CONTEXT
                or (basis := intent.context.basis).kind != "state"
                or basis.state != self.acceptance_basis
            ):
                raise ValueError("The final step must use the state checked with the original reply.")
        if self.outcome is not None:
            if self.request is None or self.outcome.command_id != self.request.command_id or self.outcome.request_hash != _digest(_wire(self.request)):
                raise ValueError("The result must match the request used for the final step.")
            if self.outcome.state is not None and self.outcome.state.active_basis != self.acceptance_basis:
                raise ValueError("The saved result must link to the state checked with the original reply.")
        if self.status == DECISION_SAVE_COMPLETED and self.outcome is None:
            raise ValueError("A completed final step needs the result returned by the service.")
        if (self.outcome is not None
            and self.outcome.disposition == DECISION_COMMITTED and isinstance(self.selector, CheckpointFinishRequest)
            and self.selector.run_id != self.run_id):
            # A committed B2 outcome binds the selected run even if the action
            # records a later failure. Role execution IDs remain separate.
            raise ValueError("The saved final step belongs to another run.")
        if (self.duration_ms.value is None) != (self.timing_unavailable_reason is not None):
            raise ValueError("Give a reason when the final step time is unavailable.")
        if self.status == DECISION_SAVE_RUNNING and (self.finished_at is not None or self.outcome is not None):
            raise ValueError("Only a finished step can have a finish time or result.")
        return self


@dataclass(frozen=True)
class RunFinishResult:
    request: DecisionCommandRequest
    outcome: DecisionCommandOutcome


async def run_and_save_last_step(
    initial: RunFinishRecord, *, invoke: Callable[[], Awaitable[RunFinishResult]],
    save_action: Callable[[RunFinishRecord], Awaitable[None]],
    clock: Callable[[], datetime], monotonic: Callable[[], float],
) -> DecisionCommandOutcome:
    """Persist attempted work before effects; failed publication never starts a command."""
    if initial.status != DECISION_SAVE_RUNNING:
        raise ValueError("Start the last step with a record marked as running.")
    started = monotonic()
    await save_action(initial)

    def finish(status: Literal["completed", "failed", "cancelled", "unresolved"],
               outcome: DecisionCommandOutcome | None, error: str | None, request: DecisionCommandRequest | None = None) -> RunFinishRecord:
        try:
            elapsed = monotonic() - started
            if not math.isfinite(elapsed) or elapsed < 0:
                raise ValueError("The clock returned an invalid time.")
            duration = Measurement.reported(int(elapsed * 1000))
            ended = normalize_timestamp(clock().isoformat())
            reason = None
        # Save the result even when an injected clock raises an error.
        except Exception:  # noqa: BLE001
            duration = Measurement.unavailable(FINISH_TIME_UNAVAILABLE)
            ended, reason = None, FINISH_TIME_UNAVAILABLE
        return RunFinishRecord.model_validate(initial.model_copy(update={
            "status": status, "finished_at": ended, "duration_ms": duration,
            "timing_unavailable_reason": reason, "outcome": outcome, "error_code": error,
            "request": request if request is not None else initial.request,
        }))

    try:
        returned = await invoke()
    except (Exception, asyncio.CancelledError) as original:
        status: Literal["failed", "cancelled", "unresolved"] = (
            DECISION_SAVE_UNRESOLVED if uncertain_state_outcome(original) else
            DECISION_SAVE_CANCELLED if isinstance(original, asyncio.CancelledError) else DECISION_SAVE_FAILED
        )
        code = "RUN_FINISH_CANCELLED" if status == DECISION_SAVE_CANCELLED else (
            "RUN_FINISH_STATUS_UNKNOWN" if status == DECISION_SAVE_UNRESOLVED else "RUN_FINISH_FAILED")
        try:
            await save_action(finish(status, None, code))
        # Keep the original error if saving the final step also fails.
        except (Exception, asyncio.CancelledError) as publication:  # noqa: BLE001
            original.add_note(f"The final step record could not be saved: {type(publication).__name__}")
        raise
    await save_action(finish(DECISION_SAVE_COMPLETED, returned.outcome, None, returned.request))
    return returned.outcome
