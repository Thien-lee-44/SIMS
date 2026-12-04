"""Choose each role in the adaptive workflow within the run limits."""

import asyncio
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Final, Literal, Protocol

from incident_platform.agents.record_actions import failure, finish_delta, state_basis
from incident_platform.agents.role_ids import ROUTING_ROLE_REQUIRED
from incident_platform.agents.roles import ROLE_SET, RoleDefinition, role_definition
from incident_platform.agents.route_choices import (
    ROUTE_CONSIDER_FINISH,
    ROUTE_HANDOFF,
    ROUTE_READ_SOURCES,
    ROUTE_VERIFY,
)
from incident_platform.agents.router import (
    ROUTE_REASON_UNKNOWN,
    AdaptivePolicy,
    RouterDecision,
    RoutingFacts,
    RoutingRules,
    choose_action,
    role_for_route,
)
from incident_platform.agents.state_session import (
    ROUTER_ACTOR,
    AcceptedRoleHistory,
)
from incident_platform.agents.workflow import (
    RoleExecutor,
    RoleProgress,
    RoleRunError,
    RoleStageOutcome,
)
from incident_platform.output.acceptance import ACCEPTANCE_FAILED, AcceptanceResult
from incident_platform.output.full_model import FullStructuredOutput, StateOutputBasis
from incident_platform.state.binding import StateBinding, bind_incident_state, verify_state_binding
from incident_platform.state.delta import (
    INCREMENT_ROUTING_COUNTER,
    REPLAN_COUNTER,
    RETRIEVAL_COUNTER,
    STATE_DELTA_KIND,
    DeltaReferences,
    IncrementRoutingCounter,
    StateDelta,
)
from incident_platform.state.transition import OPEN_INCIDENT_CHANGE_RULE
from incident_platform.tools.checked_state_sources import SourceMaterialPolicy
from incident_platform.tracing.errors import (
    ACTION_CANCELLED_CODE,
    OPERATION_ERROR,
    STATE_TRANSITION_REJECTED,
)
from incident_platform.tracing.model import (
    TRACE_ACTION_CANCELLED,
    TRACE_ACTION_ERROR,
    TRACE_ACTION_SUCCEEDED,
    TRACE_ROUTE_POLICY_HANDOFF,
    ComponentActor,
    DeltaRef,
    RoutingOperation,
    RoutingResult,
    StateOperation,
    _TraceRecord,
)


@dataclass(frozen=True)
class RoutingObservation:
    decision_id: str
    basis: StateBinding
    facts: RoutingFacts
    decision: RouterDecision


ADAPTIVE_RUN_FAILED: Final = "failed"
ADAPTIVE_RUN_CANCELLED: Final = "cancelled"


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
    finish_state_integration: Literal["not_implemented"] = "not_implemented"


class AdaptiveRecorder(Protocol):
    def record(self, result: AdaptiveResult) -> None: ...


class AdaptiveWorkflow:
    """Choose the next action for B4 and pass each role to the same executor as B3.

    Save candidate replies and their acceptance records apart from incident state.
    An acceptance result can finish the run before a state update is saved.
    """

    def __init__(
        self,
        executor: RoleExecutor,
        *,
        policy: AdaptivePolicy,
        new_decision_id: Callable[[], str],
        new_delta_id: Callable[[], str],
        clock: Callable[[], datetime],
        routing_rules: RoutingRules,
        recorder: AdaptiveRecorder,
    ) -> None:
        self.policy = AdaptivePolicy.model_validate(policy)
        if (executor.max_agent_calls != self.policy.max_agent_calls
            or executor.execution_policy.model_dump() != self.policy.model_dump(
                include=set(type(executor.execution_policy).model_fields),
            )):
            raise ValueError("role limits differ from the adaptive workflow policy")
        self.executor = executor
        self.routing_rules, self.recorder = routing_rules, recorder
        self.new_decision_id, self.new_delta_id, self.clock = new_decision_id, new_delta_id, clock
        self._decisions: list[RoutingObservation] = []
        self._stages: list[RoleProgress] = []
        self._decision_ids: set[str] = set()
        self._candidate: FullStructuredOutput | None = None
        self.result: AdaptiveResult | None = None
        context = self.executor.build_output_context()
        self._question = context.handoff_decision_requested
        if (
            self.policy.max_retrievals > context.policy.max_retrievals
            or self.policy.max_replans > context.policy.max_replans
            or self.policy.max_agent_calls > context.policy.max_agent_calls
        ):
            raise ValueError("router limits exceed the installed common output policy")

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
                decision_id=decision_id,
            ),
        )
        try:
            facts = RoutingFacts.model_validate(self.routing_rules.facts_from_state(state))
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
                    self.executor.trace, handle, "routing", status=TRACE_ACTION_CANCELLED, code=ACTION_CANCELLED_CODE
                )
            # Let the cancellation reach the caller if recording it fails.
            except (Exception, asyncio.CancelledError):  # noqa: BLE001
                cancelled.add_note("adaptive routing cancellation recording failed")
            raise
        # Report a routing error without details from the policy service.
        except Exception:  # noqa: BLE001
            failure(self.executor.trace, handle, "routing", status=TRACE_ACTION_ERROR, code=OPERATION_ERROR)
            raise RoleRunError("ROUTING_FACTS_FAILED", status="error") from None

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
            status=TRACE_ACTION_SUCCEEDED,
            result=RoutingResult(
                kind="routing",
                observation="available",
                decision=(
                    "retrieve"
                    if decision.action == ROUTE_READ_SOURCES
                    else "replan"
                    if decision.reason == "replan_needed"
                    else "finish_candidate"
                    if decision.action in (ROUTE_CONSIDER_FINISH, ROUTE_HANDOFF)
                    else "invoke_role"
                ),
                reason_codes=(
                    "policy_limit"
                    if decision.reason.endswith("limit")
                    else "uncertainty"
                    if decision.reason == ROUTE_REASON_UNKNOWN
                    else "conflict"
                    if decision.reason == "unchecked_conflict"
                    else "missing_information"
                    if decision.reason == "retrieval_needed"
                    else "verification_needed"
                    if decision.reason == "verification_needed"
                    else TRACE_ROUTE_POLICY_HANDOFF,
                ),
                related_action_ids=(),
            ),
        )
        return decision

    def _count_attempt(self, counter: Literal["retrieval", "replan"]) -> None:
        state = self.executor.state_session.current_state
        delta = StateDelta(
            schema_id=STATE_DELTA_KIND,
            delta_id=self.new_delta_id(),
            run_id=state.run_id,
            incident_id=state.incident_id,
            from_state_version=state.state_version,
            to_state_version=state.state_version + 1,
            actor=ROUTER_ACTOR,
            cause="Experimental router admitted a " + counter + " attempt.",
            created_at=self.clock().isoformat(),
            change_rule=OPEN_INCIDENT_CHANGE_RULE,
            references=DeltaReferences(evidence_refs=(), sop_refs=(), digital_twin_refs=()),
            changes=(IncrementRoutingCounter(op=INCREMENT_ROUTING_COUNTER, counter=counter),),
        )
        handle = self.executor.trace.begin(
            actor=ComponentActor(kind="component", component_id="adaptive-router"),
            basis=state_basis(state),
            operation=StateOperation(
                kind="state_transition",
                operation="evaluate_delta",
                delta=DeltaRef(
                    schema_id=delta.schema_id,
                    delta_id=delta.delta_id,
                    change_rule=delta.change_rule,
                ),
            ),
        )
        try:
            self.executor.state_session.record_routing_attempt(delta)
        # A trace write failure must not cause a second state change.
        except Exception:  # noqa: BLE001
            failure(
                self.executor.trace, handle, "state_transition", code=STATE_TRANSITION_REJECTED
            )
            raise RoleRunError("ROUTING_COUNTER_FAILED") from None
        finish_delta(self.executor.trace, handle, self.executor.state_session.current_state)

    def _build_result(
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
            self.executor.acceptance,
            self._question,
            self.executor.trace.read_trace(),
        )

    async def run(self) -> AdaptiveResult:
        self.executor.state_session.begin(ROLE_SET[0])
        try:
            status: Literal["application_outcome", "handoff_proposal", "failed", "cancelled"]
            reason: str
            while True:
                decision = self._route()
                if decision.action == ROUTE_HANDOFF:
                    status, reason = "handoff_proposal", decision.reason
                    break
                if decision.action == ROUTE_CONSIDER_FINISH:
                    # The trial returns actual a5 acceptance below. A nominated a6 on
                    # entry has no independently executed gates and cannot authorize itself.
                    status, reason = "handoff_proposal", "COMMON_ACCEPTANCE_REQUIRED"
                    break
                if decision.action == ROUTE_READ_SOURCES:
                    self._count_attempt(RETRIEVAL_COUNTER)
                elif decision.reason == "replan_needed":
                    self._count_attempt(REPLAN_COUNTER)
                role_id = role_for_route(decision.action)
                if role_id is None:
                    raise RoleRunError(ROUTING_ROLE_REQUIRED)
                progress = RoleProgress(role_definition(role_id))
                self._stages.append(progress)
                if decision.action == ROUTE_VERIFY:
                    if self._candidate is None or not isinstance(
                        self._candidate.basis, StateOutputBasis
                    ):
                        raise RoleRunError("CURRENT_OUTPUT_CANDIDATE_REQUIRED")
                    verify_state_binding(
                        self._candidate.basis.state,
                        self.executor.state_session.current_state,
                    )
                    await self.executor.verify(self._candidate, progress)
                    acceptance = self.executor.acceptance
                    status = (
                        ADAPTIVE_RUN_FAILED
                        if acceptance is None or acceptance.outcome == ACCEPTANCE_FAILED
                        else "application_outcome"
                    )
                    reason = (
                        "common_acceptance"
                        if acceptance is not None and acceptance.output is not None
                        else "common_gate_result"
                    )
                    break
                output = await self.executor.run_role(progress)
                if output is not None:
                    self._candidate = output
        except asyncio.CancelledError as cancelled:
            try:
                self.result = self._build_result(ADAPTIVE_RUN_CANCELLED, "CANCELLED")
                self.recorder.record(self.result)
            # Keep the cancellation even if recording it fails.
            except (Exception, asyncio.CancelledError):  # noqa: BLE001
                cancelled.add_note("adaptive workflow cancellation recording failed")
            raise
        except RoleRunError as exc:
            status, reason = ADAPTIVE_RUN_FAILED, exc.code
        # Report the failed dependency without its error details.
        except Exception:  # noqa: BLE001
            status, reason = ADAPTIVE_RUN_FAILED, "ADAPTIVE_DEPENDENCY_FAILURE"
        self.result = self._build_result(status, reason)
        self.recorder.record(self.result)
        return self.result
