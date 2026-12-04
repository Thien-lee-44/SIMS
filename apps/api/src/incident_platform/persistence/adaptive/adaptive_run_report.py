"""Read saved B4 routing choices, role calls, and outcomes for review."""

from dataclasses import dataclass
from typing import Literal

from incident_platform.agents.role_ids import ROLE_VERIFICATION, RoleId
from incident_platform.agents.route_choices import ROUTE_READ_SOURCES
from incident_platform.agents.router import Reason, RouterAction, RoutingFacts, role_for_route
from incident_platform.common.json_bytes import write_model_json
from incident_platform.experiments.storage.run_records import CostMeasurement
from incident_platform.inference.model import (
    CALL_MEASUREMENTS_MISSING,
    CALL_RESULTS_MISSING,
    Measurement,
)
from incident_platform.output.policy_handoff import StopExecutionReference
from incident_platform.persistence.adaptive.adaptive_role_call import child_outcome
from incident_platform.persistence.adaptive.adaptive_role_records import (
    SingleRoleExecution,
    SingleRoleProfile,
)
from incident_platform.persistence.adaptive.adaptive_run_acceptance import source_request
from incident_platform.persistence.adaptive.adaptive_run_records import (
    AdaptiveHistory,
    EpisodeObserved,
    RouteAdmitted,
    replay_adaptive,
)
from incident_platform.persistence.adaptive.adaptive_workflow_records import (
    B4_RESULT_FINISHED_AFTER_REVIEW,
    B4_RESULT_POLICY_HANDOFF,
    B4_RESULT_UNFINISHED,
    AdaptiveRunResult,
    adaptive_identity,
    fallback_disposition,
)
from incident_platform.persistence.decisions.final_decision_commands import _digest, _wire
from incident_platform.persistence.decisions.final_decision_records import (
    DECISION_COMMITTED,
    DECISION_NOT_FINISHED,
)
from incident_platform.persistence.decisions.policy_handoff_commands import (
    source_request as policy_source_request,
)
from incident_platform.persistence.roles.role_execution_records import digest
from incident_platform.persistence.roles.role_tool_history import (
    ToolEpisodeHistory,
    replay_single_role,
)
from incident_platform.persistence.roles.role_tool_records import (
    SourceToolObserved,
    SourceToolReserved,
    ToolCallObserved,
    ToolCallReserved,
)
from incident_platform.state.binding import StateBinding, StateHashRef
from incident_platform.state.delta import REPLAN_COUNTER, RETRIEVAL_COUNTER
from incident_platform.state.final_state import (
    IncidentDecisionBinding,
    bind_incident_decision_state,
)
from incident_platform.state.policy_handoff_state import (
    PolicyHandoffBinding,
    bind_policy_handoff_state,
    policy_hash,
)


@dataclass(frozen=True)
class RoutingDecisionObservation:
    event_sequence: int
    decision_id: str
    before: StateBinding
    after: StateBinding
    facts: RoutingFacts
    action: RouterAction
    reason: Reason
    disposition: Literal[
        "role_ready", "handoff_proposal", "verify_plan_next",
        "finish_candidate", "acceptance_required",
    ]
    source_receipt_ids: tuple[str, ...]
    counter_kind: Literal["retrieval", "replan"] | None
    counter_receipt_id: str | None
    remaining_calls: int
    remaining_handlers: int


@dataclass(frozen=True)
class RoutingEpisodeObservation:
    decision_id: str
    child_execution_id: str
    role_id: RoleId
    outcome: Literal["completed", "failed", "cancelled"] | None
    child_history_available: bool
    agent_calls: int | None
    provider_calls: int | None
    handler_calls: int | None
    input_tokens: Measurement
    output_tokens: Measurement
    provider_latency_ms: Measurement
    wall_duration_ms: Measurement
    provider_cost: CostMeasurement


@dataclass(frozen=True)
class AdaptiveRoutingAudit:
    """List saved routing events and their recorded counts."""

    execution_id: str
    trace_id: str
    profile_hash: StateHashRef
    policy_id: str
    decisions: tuple[RoutingDecisionObservation, ...]
    episodes: tuple[RoutingEpisodeObservation, ...]
    retrieval_admissions: int
    replan_admissions: int
    observed_provider_calls: int
    observed_handler_calls: int
    stopped: bool
    unfinished_step_decision_id: str | None


@dataclass(frozen=True)
class AdaptiveChildUsageTotals:
    """Only original routed child episodes; verifier/final work is not included."""

    child_count: int
    available_child_histories: int
    provider_calls: Measurement
    handler_calls: Measurement
    input_tokens: Measurement
    output_tokens: Measurement
    provider_latency_ms: Measurement
    wall_duration_ms: Measurement
    provider_cost: CostMeasurement


def _total_child_count(values: tuple[int | None, ...]) -> Measurement:
    if any(value is None for value in values):
        return Measurement.unavailable("one-or-more-child-counts-unavailable")
    return Measurement.reported(sum(value for value in values if value is not None))


def _total_child_measurement(values: tuple[Measurement, ...]) -> Measurement:
    if any(value.value is None for value in values):
        return Measurement.unavailable("one-or-more-child-measurements-unavailable")
    return Measurement.reported(sum(value.value for value in values if value.value is not None))


def inspect_adaptive_child_usage(audit: AdaptiveRoutingAudit) -> AdaptiveChildUsageTotals:
    """Aggregate replay-checked child observations without inventing run-wide usage.

    A missing child is not a zero. If no child was admitted, measured child usage
    is genuinely zero; parent verification and final consumption are separate.
    """
    episodes = audit.episodes
    return AdaptiveChildUsageTotals(
        child_count=len(episodes),
        available_child_histories=sum(item.child_history_available for item in episodes),
        provider_calls=_total_child_count(tuple(item.provider_calls for item in episodes)),
        handler_calls=_total_child_count(tuple(item.handler_calls for item in episodes)),
        input_tokens=_total_child_measurement(tuple(item.input_tokens for item in episodes)),
        output_tokens=_total_child_measurement(tuple(item.output_tokens for item in episodes)),
        provider_latency_ms=_total_child_measurement(
            tuple(item.provider_latency_ms for item in episodes)
        ),
        wall_duration_ms=_total_child_measurement(tuple(item.wall_duration_ms for item in episodes)),
        provider_cost=CostMeasurement.unavailable(
            "the inference port reports no provider cost"
        ),
    )


@dataclass(frozen=True)
class AdaptiveObservedUsageTotals:
    """Sourceful child plus independent verifier port, not benchmark RunUsage."""

    children: AdaptiveChildUsageTotals
    verifier_calls: Measurement
    provider_calls: Measurement
    handler_calls: Measurement
    input_tokens: Measurement
    output_tokens: Measurement
    provider_latency_ms: Measurement
    wall_duration_ms: Measurement
    provider_cost: CostMeasurement


def _add_observations(left: Measurement, right: Measurement) -> Measurement:
    if left.value is None or right.value is None:
        return Measurement.unavailable("one-or-more-original-observations-unavailable")
    return Measurement.reported(left.value + right.value)


def inspect_adaptive_observed_usage(
    history: AdaptiveHistory, children: AdaptiveChildUsageTotals
) -> AdaptiveObservedUsageTotals:
    """Add the verifier's model calls to the calls from the roles.

    A verifier call without a saved result has unknown usage.
    """
    observed = history.verification_result
    if observed is not None:
        result = observed.result
        verifier_calls = Measurement.reported(int(result.adapter_invoked))
        input_tokens = result.usage.input_tokens
        output_tokens = result.usage.output_tokens
        provider_latency = result.usage.provider_latency_ms
        wall_duration = Measurement.reported(result.timing.duration_ms)
    elif history.verification_started or history.verification_request is not None:
        verifier_calls = Measurement.unavailable("verification_result_unknown")
        input_tokens = Measurement.unavailable("verification_result_unknown")
        output_tokens = Measurement.unavailable("verification_result_unknown")
        provider_latency = Measurement.unavailable("verification_result_unknown")
        wall_duration = Measurement.unavailable("verification_result_unknown")
    else:
        verifier_calls = Measurement.reported(0)
        input_tokens = Measurement.reported(0)
        output_tokens = Measurement.reported(0)
        provider_latency = Measurement.reported(0)
        wall_duration = Measurement.reported(0)

    provider_calls = _add_observations(children.provider_calls, verifier_calls)
    if (
        provider_calls.value is not None
        and provider_calls.value != history.provider_calls
    ):
        raise ValueError("The recorded B4 model call count differs from the original total.")
    if (
        children.handler_calls.value is not None
        and children.handler_calls.value != history.handler_calls
    ):
        raise ValueError("The recorded B4 tool handler count differs from the original total.")
    return AdaptiveObservedUsageTotals(
        children=children,
        verifier_calls=verifier_calls,
        provider_calls=provider_calls,
        handler_calls=children.handler_calls,
        input_tokens=_add_observations(children.input_tokens, input_tokens),
        output_tokens=_add_observations(children.output_tokens, output_tokens),
        provider_latency_ms=_add_observations(
            children.provider_latency_ms, provider_latency
        ),
        wall_duration_ms=_add_observations(children.wall_duration_ms, wall_duration),
        provider_cost=CostMeasurement.unavailable(
            "the inference port reports no provider cost"
        ),
    )


@dataclass(frozen=True)
class AdaptiveCompletionObservation:
    """Return the original saved completion result without inferring acceptance or delivery."""

    lane: Literal["assessed", "policy"] | None
    command_id: str | None
    disposition: Literal["committed", "not_finished", "failed", "cancelled"] | None
    state: IncidentDecisionBinding | PolicyHandoffBinding | None
    active_basis: StateBinding | None
    reason: str | None
    assessment_id: str | None
    source_receipt_ids: tuple[str, ...]
    evidence_ids: tuple[str, ...]
    sop_evaluation_ids: tuple[str, ...]
    dt_context_ids: tuple[str, ...]
    unresolved_conflict_ids: tuple[str, ...]
    mandatory_missing_information_ids: tuple[str, ...]
    unverified_claim_ids: tuple[str, ...]
    operator_audit_ids: tuple[str, ...]
    failure_code: str | None


@dataclass(frozen=True)
class AdaptiveWorkflowAudit:
    workflow_id: str
    run_id: str
    incident_id: str
    trace_id: str
    routing: AdaptiveRoutingAudit
    workflow_disposition: Literal[
        "ready", "unfinished", "failed", "cancelled", "finished_after_review", "policy_handoff"
    ]
    completion: AdaptiveCompletionObservation


def _child_measurement(
    results: tuple[ToolCallObserved, ...],
    field: Literal["input_tokens", "output_tokens", "provider_latency_ms"],
    *,
    complete: bool,
) -> Measurement:
    if not complete:
        return Measurement.unavailable(CALL_RESULTS_MISSING)
    values = tuple(getattr(item.result.usage, field) for item in results)
    if any(value.value is None for value in values):
        return Measurement.unavailable(CALL_MEASUREMENTS_MISSING)
    return Measurement.reported(sum(value.value for value in values if value.value is not None))


def _unknown_child_measurement() -> Measurement:
    return Measurement.unavailable("child-history-not-supplied")


def inspect_adaptive_routing(
    history: AdaptiveHistory,
    children: tuple[ToolEpisodeHistory, ...] = (),
) -> AdaptiveRoutingAudit:
    """Check saved routing decisions and read usage from the role histories.

    Check the order, hashes, state links and role results. Report calls, tokens
    and time when a role history includes them. The source readers and services
    that save the final result check sources and permissions separately.
    """
    replayed = replay_adaptive(history.execution, history.events)
    if replayed != history:
        raise ValueError("routing inspection requires the exact replayed adaptive history")

    route_events: list[tuple[int, RouteAdmitted]] = []
    observed_children: dict[str, EpisodeObserved] = {}
    for event in replayed.events:
        observation = event.observation
        if isinstance(observation, RouteAdmitted):
            route_events.append((event.sequence, observation))
        elif isinstance(observation, EpisodeObserved):
            observed_children[observation.child_execution_id] = observation

    child_by_id: dict[str, ToolEpisodeHistory] = {}
    for supplied_child in children:
        if not isinstance(supplied_child.execution, SingleRoleExecution):
            raise TypeError("adaptive routing inspection requires single-role children")
        child_id = supplied_child.execution.execution_id
        if child_id in child_by_id:
            raise ValueError("adaptive child histories must have unique execution identities")
        replayed_child = replay_single_role(supplied_child.execution, supplied_child.events)
        if replayed_child != supplied_child:
            raise ValueError("adaptive child inspection requires the exact replayed history")
        child_by_id[child_id] = supplied_child

    expected_child_ids = {
        route.child_execution_id
        for _, route in route_events
        if route.child_execution_id is not None
    }
    if not set(child_by_id).issubset(expected_child_ids):
        raise ValueError("adaptive child history is not selected by this routing history")

    decisions: list[RoutingDecisionObservation] = []
    episodes: list[RoutingEpisodeObservation] = []
    retrievals = replans = 0
    for sequence, route in route_events:
        counter_kind: Literal["retrieval", "replan"] | None = None
        if route.counter_receipt_id is not None:
            counter_kind = RETRIEVAL_COUNTER if route.action == ROUTE_READ_SOURCES else REPLAN_COUNTER
            if counter_kind == RETRIEVAL_COUNTER:
                retrievals += 1
            else:
                replans += 1
        decisions.append(
            RoutingDecisionObservation(
                event_sequence=sequence,
                decision_id=route.decision_id,
                before=route.before,
                after=route.after,
                facts=route.facts,
                action=route.action,
                reason=route.reason,
                disposition=route.disposition,
                source_receipt_ids=route.source_receipt_ids,
                counter_kind=counter_kind,
                counter_receipt_id=route.counter_receipt_id,
                remaining_calls=route.remaining_calls,
                remaining_handlers=route.remaining_handlers,
            )
        )
        if route.child_execution_id is not None:
            observed = observed_children.get(route.child_execution_id)
            child = child_by_id.get(route.child_execution_id)
            role_id = role_for_route(route.action)
            if role_id is None or role_id == ROLE_VERIFICATION:
                raise ValueError("adaptive child route does not select a role action")
            if child is not None:
                profile = child.execution.profile
                if not isinstance(profile, SingleRoleProfile):
                    raise TypeError("adaptive routing inspection requires a single-role profile")
                if (
                    profile.roles[0].role_id != role_id
                    or child.execution.profile_hash != route.child_profile_hash
                    or child.execution.initial_basis != route.after
                    or profile.parent_execution_id != replayed.execution.execution_id
                    or profile.parent_decision_id != route.decision_id
                ):
                    raise ValueError("adaptive child differs from its original route")
                if observed is not None and (
                    observed.child_last_hash != child.last_hash
                    or observed.after != child.basis
                    or observed.provider_calls != child.provider_calls
                    or observed.handler_calls != child.handler_calls
                    or observed.outcome != child_outcome(child)
                ):
                    raise ValueError("adaptive child history differs from its parent observation")
                call_results = tuple(
                    event.observation
                    for event in child.events
                    if isinstance(event.observation, ToolCallObserved)
                )
                call_requests = tuple(
                    event.observation
                    for event in child.events
                    if isinstance(event.observation, ToolCallReserved)
                )
                complete_calls = len(call_requests) == len(call_results)
                source_reservations = sum(
                    isinstance(event.observation, SourceToolReserved)
                    for event in child.events
                )
                source_observations = sum(
                    isinstance(event.observation, SourceToolObserved)
                    for event in child.events
                )
                complete_handlers = source_reservations == source_observations
                input_tokens = _child_measurement(
                    call_results, "input_tokens", complete=complete_calls
                )
                output_tokens = _child_measurement(
                    call_results, "output_tokens", complete=complete_calls
                )
                provider_latency = _child_measurement(
                    call_results, "provider_latency_ms", complete=complete_calls
                )
                wall_duration = (
                    Measurement.reported(
                        sum(item.result.timing.duration_ms for item in call_results)
                    )
                    if complete_calls
                    else Measurement.unavailable(CALL_RESULTS_MISSING)
                )
            else:
                call_requests = ()
                call_results = ()
                complete_calls = complete_handlers = False
                input_tokens = _unknown_child_measurement()
                output_tokens = _unknown_child_measurement()
                provider_latency = _unknown_child_measurement()
                wall_duration = _unknown_child_measurement()
            episodes.append(
                RoutingEpisodeObservation(
                    decision_id=route.decision_id,
                    child_execution_id=route.child_execution_id,
                    role_id=role_id,
                    outcome=(
                        observed.outcome
                        if observed is not None
                        else child_outcome(child)
                        if child is not None
                        else None
                    ),
                    child_history_available=child is not None,
                    agent_calls=None if child is None else len(call_requests),
                    provider_calls=(
                        None
                        if child is not None and not complete_calls
                        else observed.provider_calls
                        if observed is not None
                        else child.provider_calls
                        if child is not None
                        else None
                    ),
                    handler_calls=(
                        None
                        if child is not None and not complete_handlers
                        else observed.handler_calls
                        if observed is not None
                        else child.handler_calls
                        if child is not None
                        else None
                    ),
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    provider_latency_ms=provider_latency,
                    wall_duration_ms=wall_duration,
                    provider_cost=CostMeasurement.unavailable(
                        "the inference port reports no provider cost"
                    ),
                )
            )

    unfinished_decision_id = None if replayed.step_to_finish is None else replayed.step_to_finish.decision_id
    return AdaptiveRoutingAudit(
        execution_id=replayed.execution.execution_id,
        trace_id=replayed.execution.trace_id,
        profile_hash=replayed.execution.profile_hash,
        policy_id=replayed.execution.profile.policy.policy_id,
        decisions=tuple(decisions),
        episodes=tuple(episodes),
        retrieval_admissions=retrievals,
        replan_admissions=replans,
        observed_provider_calls=replayed.provider_calls,
        observed_handler_calls=replayed.handler_calls,
        stopped=replayed.stopped,
        unfinished_step_decision_id=unfinished_decision_id,
    )


def inspect_adaptive_workflow_result(
    result: AdaptiveRunResult,
    children: tuple[ToolEpisodeHistory, ...] = (),
) -> AdaptiveWorkflowAudit:
    """Join exact replayed routing with the original assessed/policy final result.

    Replay the supplied child histories and match each to its saved
    route before provider, handler and timing observations are reported.
    Missing child histories remain explicitly unavailable.

    This checks the structure and identity of saved records. Current source access,
    permissions, outbox delivery and authenticated operator decisions remain with
    the installed services that check them.
    """
    run_status = result.run_status
    history = run_status.history
    if (
        run_status.execution.adaptive_execution_id != history.execution.execution_id
        or run_status.execution.trace_id != history.execution.trace_id
        or run_status.execution.profile.adaptive != history.execution.profile
        or run_status.execution.initial_basis != history.execution.initial_basis
        or run_status.execution.service_id != history.execution.service_id
        or run_status.execution.source_receipt_ids
        != history.execution.initial_receipt_ids
        or run_status.execution.adaptive_execution_id
        != adaptive_identity(
            run_status.execution.service_id,
            run_status.execution.execution_id,
        )
        or run_status.execution.profile_hash
        != digest(write_model_json(run_status.execution.profile))
        or len(set(run_status.execution.source_receipt_ids))
        != len(run_status.execution.source_receipt_ids)
    ):
        raise ValueError("workflow inspection requires its exact adaptive execution")
    routing = inspect_adaptive_routing(history, children)
    if result.assessed is not None and result.policy is not None:
        raise ValueError("A workflow result must have only one completion result.")

    if result.assessed is not None:
        assessed_outcome = result.assessed
        if history.verification is None:
            raise ValueError("assessed final inspection requires its original verification entry")
        assessed_request = source_request(history)
        if (
            assessed_outcome.command_id != assessed_request.command_id
            or assessed_outcome.request_hash != _digest(_wire(assessed_request))
        ):
            raise ValueError("assessed final outcome differs from its exact request")
        assessed_disposition = (
            B4_RESULT_FINISHED_AFTER_REVIEW
            if assessed_outcome.disposition == DECISION_COMMITTED
            else B4_RESULT_UNFINISHED
            if assessed_outcome.disposition == DECISION_NOT_FINISHED
            else assessed_outcome.disposition
        )
        if result.disposition != assessed_disposition:
            raise ValueError("The workflow result differs from the saved assessment result.")
        assessed_state = assessed_outcome.state
        if assessed_state is not None and assessed_state.active_basis != history.basis:
            raise ValueError("assessed state with a final decision differs from the adaptive final basis")
        context = history.verification.entry.context
        final_decision = None if assessed_state is None else assessed_state.final_decision
        observed = AdaptiveCompletionObservation(
            lane="assessed",
            command_id=assessed_outcome.command_id,
            disposition=assessed_outcome.disposition,
            state=None if assessed_state is None else bind_incident_decision_state(assessed_state),
            active_basis=None if assessed_state is None else assessed_state.active_basis,
            reason=None if final_decision is None else final_decision.reason,
            assessment_id=None if final_decision is None else final_decision.assessment.assessment_id,
            source_receipt_ids=history.verification.entry.source_receipt_ids,
            evidence_ids=tuple(ref.evidence_id for ref in context.evidence_sources),
            sop_evaluation_ids=tuple(ref.evaluation_id for ref in context.sop_evaluations),
            dt_context_ids=tuple(ref.context_id for ref in context.dt_contexts),
            unresolved_conflict_ids=(
                () if final_decision is None else final_decision.unresolved_conflict_ids
            ),
            mandatory_missing_information_ids=(
                () if final_decision is None else final_decision.mandatory_missing_information_ids
            ),
            unverified_claim_ids=(() if final_decision is None else final_decision.unverified_claim_ids),
            operator_audit_ids=(
                ()
                if assessed_state is None
                else tuple(audit.audit_id for audit in assessed_state.operator_audits)
            ),
            failure_code=assessed_outcome.failure_code,
        )
    elif result.policy is not None:
        policy_outcome = result.policy
        policy_selector = StopExecutionReference(
            service_id=history.execution.service_id,
            execution_id=history.execution.execution_id,
            event_sequence=len(history.events) - 1,
            event_hash=history.last_hash,
        )
        policy_request = policy_source_request(
            run_status.execution.profile.policy_handoff,
            policy_selector,
        )
        if (
            policy_outcome.command_id != policy_request.command_id
            or policy_outcome.request_hash != policy_hash(policy_request)
        ):
            raise ValueError("policy final outcome differs from its exact request")
        policy_disposition = (
            B4_RESULT_POLICY_HANDOFF
            if policy_outcome.disposition == DECISION_COMMITTED
            else policy_outcome.disposition
        )
        if result.disposition != policy_disposition:
            raise ValueError("The workflow result differs from the saved policy stop result.")
        policy_state = policy_outcome.state
        if policy_state is not None and policy_state.active_basis != history.basis:
            raise ValueError("policy state with a final decision differs from the adaptive final basis")
        observation = None if policy_state is None else policy_state.observation
        observed = AdaptiveCompletionObservation(
            lane="policy",
            command_id=policy_outcome.command_id,
            disposition=policy_outcome.disposition,
            state=None if policy_state is None else bind_policy_handoff_state(policy_state),
            active_basis=None if policy_state is None else policy_state.active_basis,
            reason=None if observation is None else observation.trigger,
            assessment_id=None,
            source_receipt_ids=(() if observation is None else observation.source_receipt_ids),
            evidence_ids=(),
            sop_evaluation_ids=(),
            dt_context_ids=(),
            unresolved_conflict_ids=(
                () if observation is None else observation.unresolved_conflict_ids
            ),
            mandatory_missing_information_ids=(
                () if observation is None else observation.mandatory_missing_information_ids
            ),
            unverified_claim_ids=(),
            operator_audit_ids=(
                ()
                if policy_state is None
                else tuple(audit.audit_id for audit in policy_state.operator_audits)
            ),
            failure_code=policy_outcome.failure_code,
        )
    else:
        if result.disposition in (B4_RESULT_FINISHED_AFTER_REVIEW, B4_RESULT_POLICY_HANDOFF):
            raise ValueError("A finished workflow requires the original saved result.")
        if result.disposition != fallback_disposition(history):
            raise ValueError("workflow disposition differs from its exact adaptive history")
        observed = AdaptiveCompletionObservation(
            lane=None,
            command_id=None,
            disposition=None,
            state=None,
            active_basis=None,
            reason=None,
            assessment_id=None,
            source_receipt_ids=(),
            evidence_ids=(),
            sop_evaluation_ids=(),
            dt_context_ids=(),
            unresolved_conflict_ids=(),
            mandatory_missing_information_ids=(),
            unverified_claim_ids=(),
            operator_audit_ids=(),
            failure_code=None,
        )
    return AdaptiveWorkflowAudit(
        workflow_id=run_status.execution.execution_id,
        run_id=run_status.execution.initial_basis.run_id,
        incident_id=run_status.execution.initial_basis.incident_id,
        trace_id=run_status.execution.trace_id,
        routing=routing,
        workflow_disposition=result.disposition,
        completion=observed,
    )
