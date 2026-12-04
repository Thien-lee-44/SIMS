"""Check the order and links of the recorded role calls and their results."""

from dataclasses import dataclass
from typing import NoReturn

from pydantic import JsonValue, ValidationError

from incident_platform.agents.responses import RoleResponse, load_role_response
from incident_platform.agents.role_ids import (
    ROLE_PLANNING,
    ROLE_SOP_CONTEXT_RETRIEVAL,
    ROLE_VERIFICATION,
)
from incident_platform.common.json_bytes import write_model_json, write_stable_json
from incident_platform.contracts.envelope import EnvelopeError
from incident_platform.contracts.errors import ArtifactRejectedError
from incident_platform.contracts.incident_reply import ACCEPTED_RECOMMENDATION, HUMAN_HANDOFF
from incident_platform.contracts.strict_json import InvalidJsonError
from incident_platform.inference.model import CALL_COMPLETED, InferenceRequest, InferenceResult
from incident_platform.output.model import OutputKind
from incident_platform.persistence.errors import PersistenceError
from incident_platform.persistence.roles.role_execution_records import (
    AcceptanceObserved,
    AcceptanceStarted,
    CallObserved,
    CallReserved,
    RoleRunEvent,
    RoleRunRecord,
    digest,
)
from incident_platform.state.binding import StateHashRef


def reject(message: str) -> NoReturn:
    raise PersistenceError("ROLE_PROGRESS_REJECTED", message)


def same(left: dict[str, JsonValue], right: dict[str, JsonValue]) -> bool:
    return write_stable_json(left) == write_stable_json(right)


@dataclass(frozen=True)
class RoleExecutionHistory:
    execution: RoleRunRecord
    events: tuple[RoleRunEvent, ...]
    call_without_result: CallReserved | None
    requests: tuple[InferenceRequest, ...]
    results: tuple[InferenceResult, ...]
    acceptance: AcceptanceStarted | None
    completed: AcceptanceObserved | None
    verifier_calls: int

    @property
    def provider_calls(self) -> int:
        """Count calls with a result that records whether the adapter ran."""
        return sum(result.adapter_invoked for result in self.results)

    @property
    def last_hash(self) -> StateHashRef:
        return digest(write_model_json(self.events[-1] if self.events else self.execution))

    @property
    def blocked(self) -> bool:
        for result in self.results:
            if (
                result.status != CALL_COMPLETED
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
        if not self.results or self.results[-1].context.role != ROLE_PLANNING:
            reject("acceptance requires the actual final planning response")
        result = self.results[-1]
        if result.status != CALL_COMPLETED or result.completion_text is None or result.tool_requests:
            reject("planning result is not complete usable output")
        response = load_role_response(result.completion_text)
        if (
            response.role_id != ROLE_PLANNING
            or response.basis != self.execution.basis
            or response.output is None
        ):
            reject("The planning reply differs from the original role or starting state.")
        return response


def check_request(execution: RoleRunRecord, observation: CallReserved) -> None:
    request, profile = observation.request, execution.profile
    role = next((r for r in profile.resources.roles if r.role_id == request.context.role), None)
    if role is None or request.context.role == ROLE_SOP_CONTEXT_RETRIEVAL:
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
        reject("The request scope differs from the original run.")
    if (
        not same(request.model.model_dump(mode="json"), profile.model.model_dump(mode="json"))
        or not same(
            request.settings.model_dump(mode="json"), profile.settings.model_dump(mode="json")
        )
        or request.prompt != role.prompt
        or request.allowed_tools != role.allowed_tools
        or request.timeout_ms != profile.timeout_ms
    ):
        reject("The request does not match the role, model or tools in the run settings.")
    if (observation.phase == "verification") != (role.role_id == ROLE_VERIFICATION):
        reject("verifier must be the explicit single acceptance tail")


def replay_role_run(
    execution: RoleRunRecord, events: tuple[RoleRunEvent, ...]
) -> RoleExecutionHistory:
    call_without_result = None
    requests: list[InferenceRequest] = []
    results: list[InferenceResult] = []
    acceptance = None
    completed = None
    tail = 0
    previous = digest(write_model_json(execution))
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
            call_without_result,
            tuple(requests),
            tuple(results),
            acceptance,
            completed,
            tail,
        )
        if isinstance(observation, CallReserved):
            check_request(execution, observation)
            if call_without_result is not None or history.blocked:
                reject("call_without_result/failed invocation cannot be redispatched or hidden")
            if observation.request.call_id in {r.call_id for r in requests}:
                reject("duplicate call identity")
            if history.provider_calls >= execution.profile.acceptance.policy.max_agent_calls:
                reject("provider-call budget exhausted")
            if observation.phase == "verification":
                if acceptance is None or tail:
                    reject("only one verifier call may extend an acceptance prefix")
                tail += 1
            elif acceptance is not None:
                reject("The saved reasoning calls cannot change once the output check starts.")
            # No-tool foundation has one admission per supported reasoning role;
            # additional planning episodes require the later durable replan adapter.
            elif observation.request.context.role in {r.context.role for r in requests}:
                reject("additional role episodes require durable admission")
            call_without_result = observation
            requests.append(observation.request)
        elif isinstance(observation, CallObserved):
            if call_without_result is None:
                reject("The result has no matching reservation in the store.")
            request, result = call_without_result.request, observation.result
            if (result.call_id, result.context) != (request.call_id, request.context) or not same(
                result.requested_model.model_dump(mode="json"),
                request.model.model_dump(mode="json"),
            ):
                reject("result differs from its original request")
            results.append(result)
            call_without_result = None
        elif isinstance(observation, AcceptanceStarted):
            if acceptance is not None or call_without_result is not None or history.blocked:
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
                    "The initial context needs the calls already made and a routing count of zero."
                )
            if (
                observation.context.policy != execution.profile.acceptance.policy
                or observation.context.handoff_decision_requested
                != execution.profile.acceptance.handoff_decision_requested
            ):
                reject("The output check inputs do not match the saved rules.")
            acceptance = observation
        else:
            if acceptance is None or call_without_result is not None:
                reject("acceptance completion cannot hide an unresolved call")
            if observation.final_provider_calls != history.provider_calls:
                reject("final count differs from original observed invocations")
            observed = observation.acceptance.observation
            if (
                observed.kind != OutputKind.STATE
                or observed.candidate != acceptance.candidate
                or observed.context != acceptance.context
                or not same(
                    observed.policy.model_dump(mode="json"),
                    execution.profile.acceptance.model_dump(mode="json"),
                )
            ):
                reject("acceptance completion changed its original entry observation")
            if observation.acceptance.outcome in {ACCEPTED_RECOMMENDATION, HUMAN_HANDOFF} and (
                tail != 1 or history.blocked
            ):
                reject("final semantics require one complete actual verifier tail")
            completed = observation
        previous = digest(write_model_json(event))
    return RoleExecutionHistory(
        execution, events, call_without_result, tuple(requests), tuple(results), acceptance, completed, tail
    )
