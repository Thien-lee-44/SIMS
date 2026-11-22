"""Bounded P7 code trial over the shared role executor; #130 State terminal work is open."""

import asyncio
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Literal, Protocol

from incident_platform.agents.capture import failure, finish_delta, state_basis
from incident_platform.agents.roles import ROLE_SET, RoleDefinition, RoleId, role_definition
from incident_platform.agents.router import (
    AdaptivePolicy,
    RouterDecision,
    RoutingDeriver,
    RoutingFacts,
    choose_action,
)
from incident_platform.agents.state_session import (
    ROUTER_ACTOR,
    AcceptedRoleHistory,
    RoleStateSession,
)
from incident_platform.agents.workflow import (
    RoleExecutor,
    RoleStageOutcome,
    WorkflowInference,
    WorkflowTools,
    _Progress,
    _StageFailure,
)
from incident_platform.inference.port import InferencePort
from incident_platform.output.acceptance import AcceptanceResult
from incident_platform.output.full_model import FullStructuredOutput, StateOutputBasis
from incident_platform.output.full_validator import ExecutionCounts, FullOutputContext
from incident_platform.state.binding import StateBinding, bind_incident_state, verify_state_binding
from incident_platform.state.delta import DeltaReferences, IncrementRoutingCounter, StateDelta
from incident_platform.state.model import IncidentState
from incident_platform.state.transition import TRANSITION_RULES_VERSION
from incident_platform.tools.source_material import SourceMaterialPolicy
from incident_platform.tracing.model import (
    ComponentActor,
    DeltaRef,
    RoutingOperation,
    RoutingResult,
    StateOperation,
    _TraceRecord,
)
from incident_platform.tracing.session import TraceSession


@dataclass(frozen=True)
class RoutingObservation:
    decision_id: str
    basis: StateBinding
    facts: RoutingFacts
    decision: RouterDecision


@dataclass(frozen=True)
class AdaptiveResult:
    status: Literal["application_outcome", "handoff_proposal", "failed", "cancelled"]
    reason: str
    policy: AdaptivePolicy
    roles: tuple[RoleDefinition, ...]
    source_material_policy: SourceMaterialPolicy
    decisions: tuple[RoutingObservation, ...]
    stages: tuple[RoleStageOutcome, ...]
    history: AcceptedRoleHistory
    acceptance: AcceptanceResult | None
    operator_decision_requested: str
    action_trace: _TraceRecord
    state_terminal_integration: Literal["not_implemented"] = "not_implemented"


class AdaptiveRecorder(Protocol):
    def record(self, result: AdaptiveResult) -> None: ...


class AdaptiveWorkflow:
    """The same executor owns roles; only this outer action-selection loop differs.

    Candidate outputs and acceptance records are retained artifacts, never alternate
    IncidentState. The real a5 result can end this trial at application acceptance;
    it does not fabricate the report's unimplemented final State update.
    """

    def __init__(
        self,
        state_session: RoleStateSession,
        *,
        inference: WorkflowInference,
        policy: AdaptivePolicy,
        port: InferencePort,
        trace: TraceSession,
        tools: WorkflowTools,
        output_context: Callable[[IncidentState, ExecutionCounts], FullOutputContext],
        new_call_id: Callable[[], str],
        new_decision_id: Callable[[], str],
        new_delta_id: Callable[[], str],
        clock: Callable[[], datetime],
        deriver: RoutingDeriver,
        recorder: AdaptiveRecorder,
    ) -> None:
        self.policy = AdaptivePolicy.model_validate(policy)
        self.executor = RoleExecutor(
            state_session,
            inference=inference,
            policy=self.policy,
            port=port,
            trace=trace,
            tools=tools,
            output_context=output_context,
            new_call_id=new_call_id,
            max_agent_calls=self.policy.max_agent_calls,
        )
        self.deriver, self.recorder = deriver, recorder
        self.new_decision_id, self.new_delta_id, self.clock = new_decision_id, new_delta_id, clock
        self._decisions: list[RoutingObservation] = []
        self._stages: list[_Progress] = []
        self._decision_ids: set[str] = set()
        self._candidate: FullStructuredOutput | None = None
        self.result: AdaptiveResult | None = None
        context = self.executor._output_context()
        self._question = context.handoff_decision_requested
        if (
            self.policy.max_retrievals > context.policy.max_retrievals
            or self.policy.max_replans > context.policy.max_replans
            or self.policy.max_agent_calls > context.policy.max_agent_calls
        ):
            raise ValueError("router bounds exceed the installed common output policy")

    def _route(self) -> RouterDecision:
        state = self.executor.state_session.current_state
        decision_id = self.new_decision_id()
        if decision_id in self._decision_ids:
            raise ValueError("routing decision identity cannot be reused")
        self._decision_ids.add(decision_id)
        handle = self.executor.trace.begin(
            actor=ComponentActor(kind="component", component_id="adaptive-router"),
            basis=state_basis(state),
            operation=RoutingOperation(
                kind="routing",
                policy_id=self.policy.policy_id,
                policy_version=self.policy.policy_version,
                decision_id=decision_id,
            ),
        )
        try:
            facts = RoutingFacts.model_validate(self.deriver.derive(state))
            decision = choose_action(
                state,
                facts,
                self.policy,
                agent_calls=self.executor.actual_agent_calls,
                steps=len(self._stages),
            )
        except asyncio.CancelledError as cancelled:
            try:
                failure(
                    self.executor.trace, handle, "routing", status="cancelled", code="CANCELLED"
                )
            except (Exception, asyncio.CancelledError):  # noqa: BLE001 - preserve cancellation
                cancelled.add_note("adaptive routing cancellation recording failed")
            raise
        except Exception:  # noqa: BLE001 - retain safe installed-policy failures
            failure(self.executor.trace, handle, "routing", status="error", code="OPERATION_ERROR")
            raise _StageFailure("ROUTING_DERIVATION_FAILED", status="error") from None

        self._decisions.append(
            RoutingObservation(
                decision_id,
                bind_incident_state(state),
                facts,
                decision,
            )
        )
        self.executor.trace.finish(
            handle,
            status="succeeded",
            result=RoutingResult(
                kind="routing",
                observation="available",
                decision=(
                    "retrieve"
                    if decision.action == "a3"
                    else "replan"
                    if decision.reason == "replan_needed"
                    else "terminal_candidate"
                    if decision.action in ("a6", "a7")
                    else "invoke_role"
                ),
                reason_codes=(
                    "policy_limit"
                    if decision.reason.endswith("limit")
                    else "uncertainty"
                    if decision.reason == "unknown"
                    else "conflict"
                    if decision.reason == "unchecked_conflict"
                    else "missing_information"
                    if decision.reason == "retrieval_needed"
                    else "verification_needed"
                    if decision.reason == "verification_needed"
                    else "policy_terminal",
                ),
                related_action_ids=(),
            ),
        )
        return decision

    def _count_attempt(self, counter: Literal["retrieval", "replan"]) -> None:
        state = self.executor.state_session.current_state
        delta = StateDelta(
            schema_id="state_delta",
            schema_version="1.0.0",
            delta_id=self.new_delta_id(),
            run_id=state.run_id,
            incident_id=state.incident_id,
            from_state_version=state.state_version,
            to_state_version=state.state_version + 1,
            actor=ROUTER_ACTOR,
            cause="Experimental router admitted a " + counter + " attempt.",
            created_at=self.clock().isoformat(),
            transition_rules_version=TRANSITION_RULES_VERSION,
            references=DeltaReferences(evidence_refs=(), sop_refs=(), digital_twin_refs=()),
            changes=(IncrementRoutingCounter(op="increment_routing_counter", counter=counter),),
        )
        handle = self.executor.trace.begin(
            actor=ComponentActor(kind="component", component_id="adaptive-router"),
            basis=state_basis(state),
            operation=StateOperation(
                kind="state_transition",
                operation="evaluate_delta",
                delta=DeltaRef(
                    schema_id=delta.schema_id,
                    schema_version=delta.schema_version,
                    delta_id=delta.delta_id,
                    transition_rules_version=delta.transition_rules_version,
                ),
            ),
        )
        try:
            self.executor.state_session.record_routing_attempt(delta)
        except Exception:  # noqa: BLE001 - never retry a State change for failed trace capture
            failure(
                self.executor.trace, handle, "state_transition", code="STATE_TRANSITION_REJECTED"
            )
            raise _StageFailure("ROUTING_COUNTER_FAILED") from None
        finish_delta(self.executor.trace, handle, self.executor.state_session.current_state)

    def _snapshot(
        self,
        status: Literal["application_outcome", "handoff_proposal", "failed", "cancelled"],
        reason: str,
    ) -> AdaptiveResult:
        return AdaptiveResult(
            status,
            reason,
            self.policy,
            ROLE_SET,
            self.executor.state_session.source_factory.policy,
            tuple(self._decisions),
            tuple(stage.outcome() for stage in self._stages),
            self.executor.state_session.history,
            self.executor._acceptance,
            self._question,
            self.executor.trace.snapshot(),
        )

    async def run(self) -> AdaptiveResult:
        self.executor.state_session.begin(ROLE_SET[0])
        try:
            status: Literal["application_outcome", "handoff_proposal", "failed", "cancelled"]
            reason: str
            while True:
                decision = self._route()
                if decision.action == "a7":
                    status, reason = "handoff_proposal", decision.reason
                    break
                if decision.action == "a6":
                    # The trial returns actual a5 acceptance below. A nominated a6 on
                    # entry has no independently executed gates and cannot authorize itself.
                    status, reason = "handoff_proposal", "COMMON_ACCEPTANCE_REQUIRED"
                    break
                if decision.action == "a3":
                    self._count_attempt("retrieval")
                elif decision.reason == "replan_needed":
                    self._count_attempt("replan")
                role_ids: dict[str, RoleId] = {
                    "a1": "situation_assessment",
                    "a2": "evidence_checking",
                    "a3": "sop_context_retrieval",
                    "a4": "planning",
                    "a5": "verification",
                }
                progress = _Progress(role_definition(role_ids[decision.action]))
                self._stages.append(progress)
                if decision.action == "a5":
                    if self._candidate is None or not isinstance(
                        self._candidate.basis, StateOutputBasis
                    ):
                        raise _StageFailure("CURRENT_OUTPUT_CANDIDATE_REQUIRED")
                    verify_state_binding(
                        self._candidate.basis.state,
                        self.executor.state_session.current_state,
                    )
                    await self.executor._verify(self._candidate, progress)
                    acceptance = self.executor._acceptance
                    status = (
                        "failed"
                        if acceptance is None or acceptance.outcome == "failed"
                        else "application_outcome"
                    )
                    reason = (
                        "common_acceptance"
                        if acceptance is not None and acceptance.output is not None
                        else "common_gate_result"
                    )
                    break
                output = await self.executor._run_stage(progress)
                if output is not None:
                    self._candidate = output
        except asyncio.CancelledError as cancelled:
            try:
                self.result = self._snapshot("cancelled", "CANCELLED")
                self.recorder.record(self.result)
            except (Exception, asyncio.CancelledError):  # noqa: BLE001 - original cancellation wins
                cancelled.add_note("adaptive workflow cancellation recording failed")
            raise
        except _StageFailure as exc:
            status, reason = "failed", exc.code
        except Exception:  # noqa: BLE001 - sanitize installed application dependency failures
            status, reason = "failed", "ADAPTIVE_DEPENDENCY_FAILURE"
        self.result = self._snapshot(status, reason)
        self.recorder.record(self.result)
        return self.result
