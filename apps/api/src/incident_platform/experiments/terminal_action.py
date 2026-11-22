"""Typed terminal-service work, separate from the exact active-State trace events."""

import asyncio
import math
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Literal, Self

from pydantic import model_validator

from incident_platform.contracts.fields import StableId
from incident_platform.contracts.timestamps import UtcTimestamp, normalize_timestamp
from incident_platform.experiments.benchmark_state_history import uncertain_state_outcome
from incident_platform.inference.model import Measurement, NonNegativeInt
from incident_platform.output.full_model import FullRecord
from incident_platform.persistence.five_role_terminal import NeutralRoleTerminalRequest
from incident_platform.persistence.terminal_commands import _digest, _wire
from incident_platform.persistence.terminal_records import (
    TerminalCommandOutcome,
    TerminalCommandRequest,
)
from incident_platform.state.binding import StateBinding, StateHashRef
from incident_platform.tracing.model import ConfigRefV6


class CommonTerminalRequest(FullRecord):
    """A lookup into an installed filesystem owner, never an acceptance importer."""

    schema_id: Literal["common_terminal_request"]
    schema_version: Literal["1.0.0"]
    owner_id: StableId
    run_id: StableId
    checkpoint_sequence: NonNegativeInt
    checkpoint_hash: StateHashRef


class TerminalActionRecord(FullRecord):
    schema_id: Literal["terminal_action_record"]
    schema_version: Literal["1.0.0"]
    action_id: StableId
    run_id: StableId
    trace_id: StableId
    incident_id: StableId
    config: ConfigRefV6
    operation: Literal["submit", "reconcile"]
    selector: CommonTerminalRequest | NeutralRoleTerminalRequest
    acceptance_basis: StateBinding
    status: Literal["running", "completed", "failed", "cancelled", "unresolved"]
    started_at: UtcTimestamp | None
    finished_at: UtcTimestamp | None
    duration_ms: Measurement
    timing_unavailable_reason: StableId | None
    request: TerminalCommandRequest | None
    outcome: TerminalCommandOutcome | None
    error_code: StableId | None

    @model_validator(mode="after")
    def _join(self) -> Self:
        if (self.acceptance_basis.run_id, self.acceptance_basis.incident_id) != (self.run_id, self.incident_id):
            raise ValueError("terminal action belongs to another original active basis")
        if self.request is not None:
            intent = self.request.intent
            if intent.kind != "output3" or intent.context.basis.kind != "state" or intent.context.basis.state != self.acceptance_basis:
                raise ValueError("terminal command cannot rebase original output3 acceptance")
        if self.outcome is not None:
            if self.request is None or self.outcome.command_id != self.request.command_id or self.outcome.request_hash != _digest(_wire(self.request)):
                raise ValueError("terminal outcome requires its actual command")
            if self.outcome.state is not None and self.outcome.state.active_basis != self.acceptance_basis:
                raise ValueError("terminal State2 must retain original active State1 basis")
        if self.status == "completed" and self.outcome is None:
            raise ValueError("completed terminal service needs its actual returned outcome")
        if (self.outcome is not None
            and self.outcome.disposition == "committed" and isinstance(self.selector, CommonTerminalRequest)
            and self.selector.run_id != self.run_id):
            # A committed B2 outcome binds the selected run even if the action
            # records a later failure. Role execution IDs remain separate.
            raise ValueError("committed terminal selector belongs to another run")
        if (self.duration_ms.value is None) != (self.timing_unavailable_reason is not None):
            raise ValueError("unavailable terminal timing needs its explicit reason")
        if self.status == "running" and (self.finished_at is not None or self.outcome is not None):
            raise ValueError("running terminal work cannot claim a completed outcome")
        return self


@dataclass(frozen=True)
class TerminalServiceResult:
    request: TerminalCommandRequest
    outcome: TerminalCommandOutcome


async def observe_terminal_stage(
    initial: TerminalActionRecord, *, invoke: Callable[[], Awaitable[TerminalServiceResult]],
    retain: Callable[[TerminalActionRecord], Awaitable[None]],
    clock: Callable[[], datetime], monotonic: Callable[[], float],
) -> TerminalCommandOutcome:
    """Persist attempted work before effects; failed publication never starts a command."""
    if initial.status != "running":
        raise ValueError("one fresh terminal stage required")
    started = monotonic()
    await retain(initial)

    def finish(status: Literal["completed", "failed", "cancelled", "unresolved"],
               outcome: TerminalCommandOutcome | None, error: str | None, request: TerminalCommandRequest | None = None) -> TerminalActionRecord:
        try:
            elapsed = monotonic() - started
            if not math.isfinite(elapsed) or elapsed < 0:
                raise ValueError("invalid terminal clock")
            duration = Measurement.reported(int(elapsed * 1000))
            ended = normalize_timestamp(clock().isoformat())
            reason = None
        except Exception:  # noqa: BLE001 - timing failure cannot erase an actual terminal outcome
            duration = Measurement.unavailable("terminal-clock-unavailable")
            ended, reason = None, "terminal-clock-unavailable"
        return TerminalActionRecord.model_validate(initial.model_copy(update={
            "status": status, "finished_at": ended, "duration_ms": duration,
            "timing_unavailable_reason": reason, "outcome": outcome, "error_code": error,
            "request": request if request is not None else initial.request,
        }))

    try:
        returned = await invoke()
    except (Exception, asyncio.CancelledError) as original:
        status: Literal["failed", "cancelled", "unresolved"] = "unresolved" if uncertain_state_outcome(original) else (
            "cancelled" if isinstance(original, asyncio.CancelledError) else "failed")
        code = "TERMINAL_CANCELLED" if status == "cancelled" else (
            "TERMINAL_COMMIT_UNKNOWN" if status == "unresolved" else "TERMINAL_SERVICE_FAILED")
        try:
            await retain(finish(status, None, code))
        except (Exception, asyncio.CancelledError) as publication:  # noqa: BLE001 - original error wins
            original.add_note(f"terminal stage retention unresolved: {type(publication).__name__}")
        raise
    await retain(finish("completed", returned.outcome, None, returned.request))
    return returned.outcome
