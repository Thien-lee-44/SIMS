"""Read-only B4 routing inventory from the original ADR0044 adaptive journal.

This is structural DEV instrumentation for #98, not a route-policy evaluator,
an owner-backed source proof, authenticated operator/outbox audit or empirical
B3/B4 efficiency evidence.
"""

from dataclasses import dataclass
from typing import Literal, cast

from incident_platform.agents.roles import RoleId
from incident_platform.agents.router import Reason, RouterAction, RoutingFacts
from incident_platform.experiments.records import CostMeasurement
from incident_platform.inference.model import Measurement
from incident_platform.output.policy_handoff import StopExecutionReference
from incident_platform.persistence.adaptive_acceptance import source_request
from incident_platform.persistence.adaptive_child import ROLE_ACTIONS, child_outcome
from incident_platform.persistence.adaptive_child_records import (
    SingleRoleExecution,
    SingleRoleProfile,
)
from incident_platform.persistence.adaptive_records import (
    AdaptiveHistory,
    EpisodeObserved,
    RouteAdmitted,
    replay_adaptive,
)
from incident_platform.persistence.adaptive_workflow import (
    OwnedAdaptiveWorkflowResult,
    adaptive_identity,
    fallback_disposition,
)
from incident_platform.persistence.policy_handoff_commands import (
    source_request as policy_source_request,
)
from incident_platform.persistence.role_execution_records import digest, exact_bytes
from incident_platform.persistence.role_tool_history import (
    ToolEpisodeHistory,
    replay_single_role,
)
from incident_platform.persistence.role_tool_records import (
    SourceToolObserved,
    SourceToolReserved,
    ToolCallObserved,
    ToolCallReserved,
)
from incident_platform.persistence.terminal_commands import _digest, _wire
from incident_platform.state.binding import StateBinding, StateHashRef
from incident_platform.state.policy_terminal import (
    PolicyTerminalBinding,
    bind_policy_terminal,
    policy_hash,
)
from incident_platform.state.terminal import TerminalBinding, bind_terminal_state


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
        "episode_pending", "handoff_proposal", "verification_pending",
        "terminal_candidate", "acceptance_required",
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
    """An exact journal inventory; not an accepted routing or cost measurement."""

    execution_id: str
    trace_id: str
    profile_hash: StateHashRef
    policy_id: str
    policy_version: str
    decisions: tuple[RoutingDecisionObservation, ...]
    episodes: tuple[RoutingEpisodeObservation, ...]
    retrieval_admissions: int
    replan_admissions: int
    observed_provider_calls: int
    observed_handler_calls: int
    stopped: bool
    pending_decision_id: str | None


@dataclass(frozen=True)
class AdaptiveChildUsageTotals:
    """Only original routed child episodes; verifier/terminal work is not included."""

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
    is genuinely zero; parent verification and terminal consumption are separate.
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
    """Reconcile original child port calls with the separately owned verifier.

    A verifier reservation without its retained result is unknown, not zero.
    This never equates child-only counts with the full adaptive owner counts.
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
        verifier_calls = Measurement.unavailable("verifier-observation-pending")
        input_tokens = Measurement.unavailable("verifier-observation-pending")
        output_tokens = Measurement.unavailable("verifier-observation-pending")
        provider_latency = Measurement.unavailable("verifier-observation-pending")
        wall_duration = Measurement.unavailable("verifier-observation-pending")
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
        raise ValueError("observed B4 calls differ from the original owner totals")
    if (
        children.handler_calls.value is not None
        and children.handler_calls.value != history.handler_calls
    ):
        raise ValueError("observed B4 handlers differ from the original owner totals")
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
class AdaptiveTerminalObservation:
    """Original terminal owner result; never an inferred acceptance or delivery."""

    lane: Literal["assessed", "policy"] | None
    command_id: str | None
    disposition: Literal["committed", "not_terminal", "failed", "cancelled"] | None
    state: TerminalBinding | PolicyTerminalBinding | None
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
        "ready", "nonterminal", "failed", "cancelled", "assessed_terminal", "policy_terminal"
    ]
    terminal: AdaptiveTerminalObservation


def _child_measurement(
    results: tuple[ToolCallObserved, ...],
    field: Literal["input_tokens", "output_tokens", "provider_latency_ms"],
    *,
    complete: bool,
) -> Measurement:
    if not complete:
        return Measurement.unavailable("one-or-more-call-results-unavailable")
    values = tuple(getattr(item.result.usage, field) for item in results)
    if any(value.value is None for value in values):
        return Measurement.unavailable("one-or-more-call-measurements-unavailable")
    return Measurement.reported(sum(value.value for value in values if value.value is not None))


def _unknown_child_measurement() -> Measurement:
    return Measurement.unavailable("child-history-not-supplied")


def inspect_adaptive_routing(
    history: AdaptiveHistory,
    children: tuple[ToolEpisodeHistory, ...] = (),
) -> AdaptiveRoutingAudit:
    """Reconcile recorded decisions and child usage without dispatch or inference.

    Replaying the immutable journal checks its sequence, hashes, State bindings,
    counter admissions and child outcomes. Exact supplied child histories add
    per-role call, token and timing observations; absent histories remain explicitly
    unavailable and provider cost remains unavailable because the inference port
    does not report it. This does *not* independently verify current source
    ownership, routing-policy authorization, complete action-trace coverage or any
    terminal State2/State3 publication. Those checks remain with the installed
    owners and #98/#131 acceptance gates.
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
            counter_kind = "retrieval" if route.action == "a3" else "replan"
            if counter_kind == "retrieval":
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
            selected_role = ROLE_ACTIONS.get(route.action)
            if selected_role is None:
                raise ValueError("adaptive child route does not select a role action")
            role_id = cast(RoleId, selected_role)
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
                    else Measurement.unavailable("one-or-more-call-results-unavailable")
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

    pending_id = None if replayed.pending is None else replayed.pending.decision_id
    return AdaptiveRoutingAudit(
        execution_id=replayed.execution.execution_id,
        trace_id=replayed.execution.trace_id,
        profile_hash=replayed.execution.profile_hash,
        policy_id=replayed.execution.profile.policy.policy_id,
        policy_version=replayed.execution.profile.policy.policy_version,
        decisions=tuple(decisions),
        episodes=tuple(episodes),
        retrieval_admissions=retrievals,
        replan_admissions=replans,
        observed_provider_calls=replayed.provider_calls,
        observed_handler_calls=replayed.handler_calls,
        stopped=replayed.stopped,
        pending_decision_id=pending_id,
    )


def inspect_adaptive_workflow_result(
    result: OwnedAdaptiveWorkflowResult,
    children: tuple[ToolEpisodeHistory, ...] = (),
) -> AdaptiveWorkflowAudit:
    """Join exact replayed routing with the original assessed/policy terminal result.

    Supplied original child histories are replayed and bound to each admitted
    route before provider, handler and timing observations are reported.
    Missing child histories remain explicitly unavailable.

    This checks retained structural identity only. Current source ownership,
    permissions, outbox delivery and authenticated operator decisions remain with
    their installed owners and are not granted by this inspection.
    """
    snapshot = result.snapshot
    history = snapshot.history
    if (
        snapshot.execution.adaptive_execution_id != history.execution.execution_id
        or snapshot.execution.trace_id != history.execution.trace_id
        or snapshot.execution.profile.adaptive != history.execution.profile
        or snapshot.execution.initial_basis != history.execution.initial_basis
        or snapshot.execution.owner_id != history.execution.owner_id
        or snapshot.execution.source_receipt_ids
        != history.execution.initial_receipt_ids
        or snapshot.execution.adaptive_execution_id
        != adaptive_identity(
            snapshot.execution.owner_id,
            snapshot.execution.execution_id,
        )
        or snapshot.execution.profile_hash
        != digest(exact_bytes(snapshot.execution.profile))
        or len(set(snapshot.execution.source_receipt_ids))
        != len(snapshot.execution.source_receipt_ids)
    ):
        raise ValueError("workflow inspection requires its exact adaptive execution")
    routing = inspect_adaptive_routing(history, children)
    if result.assessed is not None and result.policy is not None:
        raise ValueError("workflow result cannot contain both terminal owner lanes")

    if result.assessed is not None:
        assessed_outcome = result.assessed
        if history.verification is None:
            raise ValueError("assessed terminal inspection requires its original verification entry")
        assessed_request = source_request(history)
        if (
            assessed_outcome.command_id != assessed_request.command_id
            or assessed_outcome.request_hash != _digest(_wire(assessed_request))
        ):
            raise ValueError("assessed terminal outcome differs from its exact request")
        assessed_disposition = (
            "assessed_terminal"
            if assessed_outcome.disposition == "committed"
            else "nonterminal"
            if assessed_outcome.disposition == "not_terminal"
            else assessed_outcome.disposition
        )
        if result.disposition != assessed_disposition:
            raise ValueError("workflow disposition differs from assessed terminal owner")
        assessed_state = assessed_outcome.state
        if assessed_state is not None and assessed_state.active_basis != history.basis:
            raise ValueError("assessed terminal State differs from the adaptive terminal basis")
        context = history.verification.entry.context
        terminal = None if assessed_state is None else assessed_state.terminal
        observed = AdaptiveTerminalObservation(
            lane="assessed",
            command_id=assessed_outcome.command_id,
            disposition=assessed_outcome.disposition,
            state=None if assessed_state is None else bind_terminal_state(assessed_state),
            active_basis=None if assessed_state is None else assessed_state.active_basis,
            reason=None if terminal is None else terminal.reason,
            assessment_id=None if terminal is None else terminal.assessment.assessment_id,
            source_receipt_ids=history.verification.entry.source_receipt_ids,
            evidence_ids=tuple(ref.evidence_id for ref in context.evidence_sources),
            sop_evaluation_ids=tuple(ref.evaluation_id for ref in context.sop_evaluations),
            dt_context_ids=tuple(ref.context_id for ref in context.dt_contexts),
            unresolved_conflict_ids=(
                () if terminal is None else terminal.unresolved_conflict_ids
            ),
            mandatory_missing_information_ids=(
                () if terminal is None else terminal.mandatory_missing_information_ids
            ),
            unverified_claim_ids=(() if terminal is None else terminal.unverified_claim_ids),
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
            owner_id=history.execution.owner_id,
            execution_id=history.execution.execution_id,
            event_sequence=len(history.events) - 1,
            event_hash=history.last_hash,
        )
        policy_request = policy_source_request(
            snapshot.execution.profile.policy_terminal,
            policy_selector,
        )
        if (
            policy_outcome.command_id != policy_request.command_id
            or policy_outcome.request_hash != policy_hash(policy_request)
        ):
            raise ValueError("policy terminal outcome differs from its exact request")
        policy_disposition = (
            "policy_terminal"
            if policy_outcome.disposition == "committed"
            else policy_outcome.disposition
        )
        if result.disposition != policy_disposition:
            raise ValueError("workflow disposition differs from policy terminal owner")
        policy_state = policy_outcome.state
        if policy_state is not None and policy_state.active_basis != history.basis:
            raise ValueError("policy terminal State differs from the adaptive terminal basis")
        observation = None if policy_state is None else policy_state.observation
        observed = AdaptiveTerminalObservation(
            lane="policy",
            command_id=policy_outcome.command_id,
            disposition=policy_outcome.disposition,
            state=None if policy_state is None else bind_policy_terminal(policy_state),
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
        if result.disposition in ("assessed_terminal", "policy_terminal"):
            raise ValueError("terminal workflow disposition requires its original owner outcome")
        if result.disposition != fallback_disposition(history):
            raise ValueError("workflow disposition differs from its exact adaptive history")
        observed = AdaptiveTerminalObservation(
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
        workflow_id=snapshot.execution.execution_id,
        run_id=snapshot.execution.initial_basis.run_id,
        incident_id=snapshot.execution.initial_basis.incident_id,
        trace_id=snapshot.execution.trace_id,
        routing=routing,
        workflow_disposition=result.disposition,
        terminal=observed,
    )
