"""Strict progression of owned live observations; replay proves consistency only."""

from dataclasses import dataclass
from typing import NoReturn

import rfc8785
from pydantic import JsonValue, ValidationError

from incident_platform.agents.responses import RoleResponse, load_role_response
from incident_platform.contracts.envelope import EnvelopeError
from incident_platform.contracts.errors import ArtifactRejectedError
from incident_platform.contracts.strict_json import InvalidJsonError
from incident_platform.inference.model import InferenceRequest, InferenceResult
from incident_platform.persistence.errors import PersistenceError
from incident_platform.persistence.role_execution_records import (
    AcceptanceObserved,
    AcceptanceStarted,
    CallObserved,
    CallReserved,
    OwnedRoleEvent,
    OwnedRoleExecution,
    digest,
    exact_bytes,
)
from incident_platform.state.binding import StateHashRef


def reject(message: str) -> NoReturn:
    raise PersistenceError("OWNED_ROLE_PROGRESS_REJECTED", message)


def same(left: dict[str, JsonValue], right: dict[str, JsonValue]) -> bool:
    return rfc8785.dumps(left) == rfc8785.dumps(right)


@dataclass(frozen=True)
class RoleExecutionHistory:
    execution: OwnedRoleExecution
    events: tuple[OwnedRoleEvent, ...]
    pending: CallReserved | None
    requests: tuple[InferenceRequest, ...]
    results: tuple[InferenceResult, ...]
    acceptance: AcceptanceStarted | None
    completed: AcceptanceObserved | None
    verifier_calls: int

    @property
    def provider_calls(self) -> int:
        """Observed invocations only; pending calls have unknown additional usage."""
        return sum(result.adapter_invoked for result in self.results)

    @property
    def last_hash(self) -> StateHashRef:
        return digest(exact_bytes(self.events[-1] if self.events else self.execution))

    @property
    def blocked(self) -> bool:
        for result in self.results:
            if (
                result.status != "completed"
                or result.tool_requests
                or result.completion_text is None
            ):
                return True
            try:
                response = load_role_response(result.completion_text)
            except (
                ArtifactRejectedError,
                EnvelopeError,
                InvalidJsonError,
                ValidationError,
                TypeError,
                ValueError,
            ):
                return True
            if (
                response.role_id != result.context.role
                or response.basis != self.execution.basis
                or response.proposals
            ):
                return True
        return False

    def candidate(self) -> RoleResponse:
        if not self.results or self.results[-1].context.role != "planning":
            reject("acceptance requires the actual final planning response")
        result = self.results[-1]
        if result.status != "completed" or result.completion_text is None or result.tool_requests:
            reject("planning result is not complete usable output")
        response = load_role_response(result.completion_text)
        if (
            response.role_id != "planning"
            or response.basis != self.execution.basis
            or response.output is None
        ):
            reject("planning response differs from original owned role/basis")
        return response


def check_request(execution: OwnedRoleExecution, observation: CallReserved) -> None:
    request, profile = observation.request, execution.profile
    role = next((r for r in profile.resources.roles if r.role_id == request.context.role), None)
    if role is None or request.context.role == "sop_context_retrieval":
        reject("foundation has no durable retrieval episode adapter")
    if (
        request.context.run_id,
        request.context.incident_id,
        request.context.state_version,
        request.context.trace_id,
    ) != (
        execution.basis.run_id,
        execution.basis.incident_id,
        execution.basis.state_version,
        execution.trace_id,
    ):
        reject("request scope differs from owned execution")
    if (
        not same(request.model.model_dump(mode="json"), profile.model.model_dump(mode="json"))
        or not same(
            request.settings.model_dump(mode="json"), profile.settings.model_dump(mode="json")
        )
        or request.prompt != role.prompt
        or request.allowed_tools != role.allowed_tools
        or request.timeout_ms != profile.timeout_ms
    ):
        reject("request differs from actual frozen role/model/resources")
    if (observation.phase == "verification") != (role.role_id == "verification"):
        reject("verifier must be the explicit single acceptance tail")


def replay_owned_execution(
    execution: OwnedRoleExecution, events: tuple[OwnedRoleEvent, ...]
) -> RoleExecutionHistory:
    pending = None
    requests: list[InferenceRequest] = []
    results: list[InferenceResult] = []
    acceptance = None
    completed = None
    tail = 0
    previous = digest(exact_bytes(execution))
    for index, event in enumerate(events):
        if (event.sequence, event.execution_id, event.previous_hash) != (
            index,
            execution.execution_id,
            previous,
        ):
            reject("observation chain has a gap, rewrite, or foreign execution")
        if completed is not None:
            reject("completed acceptance cannot be extended")
        observation = event.observation
        history = RoleExecutionHistory(
            execution,
            events[:index],
            pending,
            tuple(requests),
            tuple(results),
            acceptance,
            completed,
            tail,
        )
        if isinstance(observation, CallReserved):
            check_request(execution, observation)
            if pending is not None or history.blocked:
                reject("pending/failed invocation cannot be redispatched or hidden")
            if observation.request.call_id in {r.call_id for r in requests}:
                reject("duplicate call identity")
            if history.provider_calls >= execution.profile.acceptance.policy.max_agent_calls:
                reject("provider-call budget exhausted")
            if observation.phase == "verification":
                if acceptance is None or tail:
                    reject("only one verifier call may extend an acceptance prefix")
                tail += 1
            elif acceptance is not None:
                reject("reasoning cannot extend a frozen acceptance prefix")
            # No-tool foundation has one admission per supported reasoning role;
            # additional planning episodes require the later durable replan adapter.
            elif observation.request.context.role in {r.context.role for r in requests}:
                reject("additional role episodes require durable admission")
            pending = observation
            requests.append(observation.request)
        elif isinstance(observation, CallObserved):
            if pending is None:
                reject("result has no independently owned reservation")
            request, result = pending.request, observation.result
            if (result.call_id, result.context) != (request.call_id, request.context) or not same(
                result.requested_model.model_dump(mode="json"),
                request.model.model_dump(mode="json"),
            ):
                reject("result differs from its original request")
            results.append(result)
            pending = None
        elif isinstance(observation, AcceptanceStarted):
            if acceptance is not None or pending is not None or history.blocked:
                reject("acceptance cannot start from unresolved execution")
            response = history.candidate()
            if (observation.prefix_hash, observation.prefix_provider_calls) != (
                previous,
                history.provider_calls,
            ):
                reject("acceptance entry count/hash differs from actual completed prefix")
            if (
                response.output != observation.candidate
                or observation.context.basis.kind != "state"
                or observation.context.basis.state != execution.basis
            ):
                reject("acceptance changed the actual candidate/basis")
            if (
                observation.context.counts.agent_call_count != history.provider_calls
                or observation.context.counts.retrieval_count
                or observation.context.counts.replan_count
            ):
                reject(
                    "foundation context must retain actual prefix calls and zero routing episodes"
                )
            if (
                observation.context.policy != execution.profile.acceptance.policy
                or observation.context.handoff_decision_requested
                != execution.profile.acceptance.handoff_decision_requested
            ):
                reject("acceptance context differs from frozen policy")
            acceptance = observation
        else:
            if acceptance is None or pending is not None:
                reject("acceptance completion cannot hide an unresolved call")
            if observation.final_provider_calls != history.provider_calls:
                reject("final count differs from original observed invocations")
            observed = observation.acceptance.observation
            if (
                observed.kind != "output2"
                or observed.candidate != acceptance.candidate
                or observed.context != acceptance.context
                or not same(
                    observed.policy.model_dump(mode="json"),
                    execution.profile.acceptance.model_dump(mode="json"),
                )
            ):
                reject("acceptance completion changed its original entry observation")
            if observation.acceptance.outcome in {"accepted_recommendation", "human_handoff"} and (
                tail != 1 or history.blocked
            ):
                reject("terminal semantics require one complete actual verifier tail")
            completed = observation
        previous = digest(exact_bytes(event))
    return RoleExecutionHistory(
        execution, events, pending, tuple(requests), tuple(results), acceptance, completed, tail
    )
