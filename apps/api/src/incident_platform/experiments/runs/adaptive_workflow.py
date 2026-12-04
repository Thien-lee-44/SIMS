"""Run adaptive roles and ask the installed services to save the result."""

from dataclasses import dataclass
from typing import Literal, Protocol

from incident_platform.agents.route_choices import ROUTE_CONSIDER_FINISH, ROUTE_HANDOFF
from incident_platform.output.policy_handoff import StopExecutionReference
from incident_platform.persistence.adaptive.adaptive_run_records import (
    ROUTE_FINISH_CANDIDATE,
    ROUTE_HANDOFF_PROPOSAL,
    AdaptiveHistory,
    RouteAdmitted,
)
from incident_platform.persistence.adaptive.adaptive_workflow_records import (
    ADAPTIVE_FINISH_REQUEST_KIND,
    B4_RESULT_FINISHED_AFTER_REVIEW,
    B4_RESULT_POLICY_HANDOFF,
    B4_RESULT_UNFINISHED,
    AdaptiveFinishRequest,
    AdaptiveRunResult,
    AdaptiveRunStatus,
    fallback_disposition,
)
from incident_platform.persistence.decisions.final_decision_records import (
    DECISION_COMMITTED,
    DECISION_NOT_FINISHED,
    DecisionCommandOutcome,
)
from incident_platform.persistence.decisions.policy_handoff_records import PolicyHandoffOutcome
from incident_platform.persistence.errors import CommitOutcomeUnknown
from incident_platform.state.binding import StateHashRef


class AdaptiveRunRecords(Protocol):
    def check(self) -> None: ...

    async def create(
        self, workflow_id: str, run_id: str, incident_id: str, trace_id: str,
        source_receipt_ids: tuple[str, ...] = (),
    ) -> AdaptiveRunStatus: ...

    async def inspect(self, workflow_id: str) -> AdaptiveRunStatus: ...


class AdaptiveRoles(Protocol):
    async def route(
        self, execution_id: str, *, expected_history: StateHashRef,
    ) -> AdaptiveHistory: ...

    async def run_reserved_step(
        self, execution_id: str, *, decision_id: str,
    ) -> AdaptiveHistory: ...

    async def resolve(self, execution_id: str, *, decision_id: str) -> AdaptiveHistory: ...


class ReviewedDecisionStore(Protocol):
    async def submit(self, request: AdaptiveFinishRequest) -> DecisionCommandOutcome: ...

    async def outcome(self, request: AdaptiveFinishRequest) -> DecisionCommandOutcome | None: ...


class RunHandoffStore(Protocol):
    async def submit(self, selected: StopExecutionReference) -> PolicyHandoffOutcome: ...

    async def recover(self, selected: StopExecutionReference) -> PolicyHandoffOutcome | None: ...


@dataclass(frozen=True)
class AdaptiveRunService:
    runs: AdaptiveRunRecords
    roles: AdaptiveRoles
    assessed: ReviewedDecisionStore
    policy: RunHandoffStore

    def __post_init__(self) -> None:
        self.check()

    def check(self) -> None:
        self.runs.check()

    async def create(
        self, workflow_id: str, run_id: str, incident_id: str, trace_id: str,
        source_receipt_ids: tuple[str, ...] = (),
    ) -> AdaptiveRunStatus:
        self.check()
        return await self.runs.create(workflow_id, run_id, incident_id, trace_id, source_receipt_ids)

    async def inspect(self, workflow_id: str) -> AdaptiveRunStatus:
        self.check()
        return await self.runs.inspect(workflow_id)

    def _selectors(self, run_status: AdaptiveRunStatus) -> tuple[AdaptiveFinishRequest, StopExecutionReference]:
        history = run_status.history
        return (AdaptiveFinishRequest(schema_id=ADAPTIVE_FINISH_REQUEST_KIND,
            service_id=run_status.execution.service_id, execution_id=history.execution.execution_id,
            completion_sequence=len(history.events)-1, completion_hash=history.last_hash),
            StopExecutionReference(service_id=run_status.execution.service_id, execution_id=history.execution.execution_id,
                event_sequence=len(history.events)-1, event_hash=history.last_hash))

    async def _result(self, run_status: AdaptiveRunStatus, *, recover: bool) -> AdaptiveRunResult:
        history = run_status.history
        last = history.events[-1].observation if history.events else None
        if isinstance(last, RouteAdmitted) and last.action in (ROUTE_CONSIDER_FINISH, ROUTE_HANDOFF):
            assessed, policy = self._selectors(run_status)
            if last.disposition == ROUTE_FINISH_CANDIDATE:
                outcome = await (self.assessed.outcome(assessed) if recover else self.assessed.submit(assessed))
                self.check()
                if outcome is not None:
                    disposition: Literal["finished_after_review", "unfinished", "failed", "cancelled"] = (
                        B4_RESULT_FINISHED_AFTER_REVIEW if outcome.disposition == DECISION_COMMITTED else
                        B4_RESULT_UNFINISHED if outcome.disposition == DECISION_NOT_FINISHED else outcome.disposition)
                    return AdaptiveRunResult(run_status, disposition, assessed=outcome)
                raise CommitOutcomeUnknown()
            elif last.disposition == ROUTE_HANDOFF_PROPOSAL:
                stopped = await (self.policy.recover(policy) if recover else self.policy.submit(policy))
                self.check()
                if stopped is not None:
                    return AdaptiveRunResult(run_status, B4_RESULT_POLICY_HANDOFF if stopped.disposition == DECISION_COMMITTED else stopped.disposition, policy=stopped)
            return AdaptiveRunResult(run_status, B4_RESULT_UNFINISHED)
        return AdaptiveRunResult(run_status, fallback_disposition(history))

    async def recover(self, workflow_id: str) -> AdaptiveRunResult:
        run_status = await self.inspect(workflow_id)
        if run_status.history.step_to_finish is not None:
            await self.roles.resolve(run_status.execution.adaptive_execution_id, decision_id=run_status.history.step_to_finish.decision_id)
            self.check()
            run_status = await self.inspect(workflow_id)
        return await self._result(run_status, recover=True)

    async def run(self, workflow_id: str) -> AdaptiveRunResult:
        run_status = await self.inspect(workflow_id)
        # A restarted caller never acquires an earlier admission by observing its selector.
        if run_status.history.step_to_finish is not None:
            return await self.recover(workflow_id)
        while not run_status.history.stopped:
            admitted = await self.roles.route(run_status.execution.adaptive_execution_id, expected_history=run_status.history.last_hash)
            self.check()
            if admitted.step_to_finish is not None:
                await self.roles.run_reserved_step(run_status.execution.adaptive_execution_id, decision_id=admitted.step_to_finish.decision_id)
                self.check()
            run_status = await self.inspect(workflow_id)
        return await self._result(run_status, recover=False)
