"""Exact continuation progression; parsing never supplies producer/State authority."""

from collections.abc import Sequence
from dataclasses import dataclass

from incident_platform.agents.responses import RoleResponse, load_role_response
from incident_platform.agents.role_ids import ROLE_SOP_CONTEXT_RETRIEVAL, ROLE_VERIFICATION
from incident_platform.agents.source_role_response import (
    CommonRoleResponse,
    load_source_role_response,
)
from incident_platform.agents.verification_source_choices import (
    load_verification_source_reply,
    requested_claim_sources,
)
from incident_platform.common.json_bytes import write_model_json, write_stable_json
from incident_platform.contracts.incident_reply import ACCEPTED_RECOMMENDATION, HUMAN_HANDOFF
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.inference.model import CALL_COMPLETED
from incident_platform.output.model import OutputKind
from incident_platform.output.semantic_payload import bind_semantic_payload
from incident_platform.output.shared_verifier import (
    NeutralVerifierInput,
    NeutralVerifierResponse,
    verifier_system_message,
)
from incident_platform.persistence.adaptive.adaptive_role_records import (
    SingleRoleEvent,
    SingleRoleExecution,
    SingleRoleProfile,
)
from incident_platform.persistence.roles.five_role_records import (
    CommonAcceptanceStarted,
    FiveRoleCallReserved,
    FiveRoleEvent,
    FiveRoleExecution,
)
from incident_platform.persistence.roles.role_episode_history import reject
from incident_platform.persistence.roles.role_episode_records import (
    EpisodeAdmitted,
    ResponseConsumed,
)
from incident_platform.persistence.roles.role_execution_records import AcceptanceObserved, digest
from incident_platform.persistence.roles.role_tool_records import (
    SopRefreshRequest,
    SourceRefreshObserved,
    SourceRefreshReserved,
    SourceToolCommitted,
    SourceToolObserved,
    SourceToolRefreshed,
    SourceToolReserved,
    ToolCallObserved,
    ToolCallReserved,
    ToolEpisodeEvent,
    ToolEpisodeExecution,
)
from incident_platform.persistence.roles.shared_verifier_run_records import (
    NeutralRoleEvent,
    NeutralRoleExecution,
)
from incident_platform.state.binding import StateBinding, StateHashRef
from incident_platform.tools.model import TOOL_CALL_SUCCEEDED
from incident_platform.tracing.inference import _observation
from incident_platform.tracing.model import (
    INCIDENT_STATE_TRACE_BASIS,
    TRACE_ACTION_SUCCEEDED,
    AgentActor,
    AvailableRequest,
    FinishedEvent,
    InputRef,
    LlmOperation,
    LlmResult,
    StartedEvent,
    StateBasis,
    ToolResult,
)


def call_record_complete(reserved: ToolCallReserved, observed: ToolCallObserved) -> bool:
    events = observed.events
    if len(events) != 2:
        return False
    start, finish = events
    if not isinstance(start, StartedEvent) or not isinstance(finish, FinishedEvent):
        return False
    if (start.action_id != finish.action_id or not isinstance(start.details.operation, LlmOperation)
        or not isinstance(finish.details.result, LlmResult)):
        return False
    request = reserved.request
    actual = start.details.operation.request
    if (not isinstance(actual, AvailableRequest) or not isinstance(start.actor, AgentActor)
        or start.actor.role is None or start.actor.role.role_id != request.context.role
        or (start.run_id, start.trace_id, start.incident_id) != (
            request.context.run_id, request.context.trace_id, request.context.incident_id)
        or start.basis != StateBasis(kind=INCIDENT_STATE_TRACE_BASIS, state=reserved.material.selection.state)
        or (finish.run_id, finish.trace_id, finish.incident_id, finish.actor, finish.basis) != (
            start.run_id, start.trace_id, start.incident_id, start.actor, start.basis)
        or actual.call_id != request.call_id or actual.model != request.model
        or actual.prompt != request.prompt or actual.settings_id != request.settings.settings_id
        or actual.allowed_tools != request.allowed_tools
        or actual.input != InputRef(input_id=request.call_id, representation="inference_request")):
        return False
    expected = _observation(observed.result, reserved.request, start.details.operation.request)
    return finish.details.result == expected.result and finish.details.status == expected.status


@dataclass(frozen=True)
class ToolEpisodeHistory:
    execution: ToolEpisodeExecution | FiveRoleExecution | NeutralRoleExecution | SingleRoleExecution
    events: tuple[ToolEpisodeEvent | FiveRoleEvent | NeutralRoleEvent | SingleRoleEvent, ...]
    basis: StateBinding
    admissions: tuple[EpisodeAdmitted, ...]
    reservation: ToolCallReserved | None
    result: ToolCallObserved | None
    tool_reserved: SourceToolReserved | None
    tool_observed: SourceToolObserved | None
    tool_committed: SourceToolCommitted | None
    tool_refreshed: SourceToolRefreshed | None
    refresh_reservation: SourceRefreshReserved | None
    refresh_observed: SourceRefreshObserved | None
    consumption: ResponseConsumed | None
    provider_calls: int
    handler_calls: int
    tool_attempts: int
    role_rounds: int
    tool_rounds: int
    last_hash: StateHashRef
    acceptance: CommonAcceptanceStarted | None = None
    completion: AcceptanceObserved | None = None

    def response(self) -> RoleResponse | CommonRoleResponse:
        return _response(self.execution, self.admissions, self.reservation, self.result)


def _response(
    execution: ToolEpisodeExecution | FiveRoleExecution | NeutralRoleExecution | SingleRoleExecution,
    admissions: Sequence[EpisodeAdmitted],
    reservation: ToolCallReserved | None,
    observed: ToolCallObserved | None,
) -> RoleResponse | CommonRoleResponse:
    if observed is None or reservation is None or not admissions:
        reject("actual original role response unavailable")
    if not call_record_complete(reservation, observed):
        reject("an unfinished call cannot approve a proposal")
    result = observed.result
    if result.status != CALL_COMPLETED or result.completion_text is None or result.tool_requests:
        reject("only completed non-tool response supplies State proposals")
    response = (load_source_role_response(result.completion_text) if isinstance(execution, (FiveRoleExecution, NeutralRoleExecution, SingleRoleExecution))
                else load_role_response(result.completion_text))
    role = execution.profile.roles[admissions[-1].ordinal]
    if (response.role_id != role.role_id or response.role_profile != role.version
        or response.basis != reservation.material.selection.state
        or (isinstance(response, RoleResponse) and response.output is not None)
        or response.claim_checks or response.role_id == ROLE_VERIFICATION
        or len(response.proposals) > execution.profile.role_execution.max_proposals_per_response):
        reject("The role reply does not match the rules for an open incident.")
    return response


def replay_tool_episodes(
    execution: object, events: tuple[ToolEpisodeEvent | FiveRoleEvent | NeutralRoleEvent | SingleRoleEvent, ...],
) -> ToolEpisodeHistory:
    # Use this reader for records in its declared format.
    return _replay(ToolEpisodeExecution.model_validate(execution),
                   tuple(ToolEpisodeEvent.model_validate(event) for event in events))


def replay_five_roles(
    execution: object, events: tuple[ToolEpisodeEvent | FiveRoleEvent | NeutralRoleEvent | SingleRoleEvent, ...],
) -> ToolEpisodeHistory:
    return _replay(FiveRoleExecution.model_validate(execution),
                   tuple(FiveRoleEvent.model_validate(event) for event in events))


def replay_neutral_roles(
    execution: object, events: tuple[ToolEpisodeEvent | FiveRoleEvent | NeutralRoleEvent | SingleRoleEvent, ...],
) -> ToolEpisodeHistory:
    return _replay(NeutralRoleExecution.model_validate(execution),
                   tuple(NeutralRoleEvent.model_validate(event) for event in events))


def replay_single_role(
    execution: SingleRoleExecution,
    events: tuple[ToolEpisodeEvent | FiveRoleEvent | NeutralRoleEvent | SingleRoleEvent, ...],
) -> ToolEpisodeHistory:
    """Read the history of one adaptive role linked to its parent run."""

    return _replay(
        SingleRoleExecution.model_validate(execution),
        tuple(SingleRoleEvent.model_validate(event) for event in events),
    )


def _replay(
    execution: ToolEpisodeExecution | FiveRoleExecution | NeutralRoleExecution | SingleRoleExecution,
    events: tuple[ToolEpisodeEvent | FiveRoleEvent | NeutralRoleEvent | SingleRoleEvent, ...],
) -> ToolEpisodeHistory:
    profile = execution.profile
    previous, basis = digest(write_model_json(execution)), execution.initial_basis
    admissions: list[EpisodeAdmitted] = []
    reservation = None
    result = None
    tool_reserved = None
    tool_observed = None
    tool_committed = None
    tool_refreshed = None
    refresh_reservation = refresh_observed = consumption = None
    provider_calls = handler_calls = tool_attempts = role_rounds = tool_rounds = 0
    acceptance = None
    completion = None
    verifier_calls = 0
    call_ids: set[str] = set()
    used_ids: set[str] = set()
    for index, event in enumerate(events):
        if (event.execution_id, event.sequence, event.previous_hash) != (
            execution.execution_id, index, previous,
        ):
            reject("The role or tool event order differs from the saved record.")
        observed = event.observation
        if completion is not None:
            reject("The saved completion ends the run. Later calls and state changes are invalid.")
        if isinstance(observed, EpisodeAdmitted):
            ordinal = len(admissions)
            if ((admissions and consumption is None) or ordinal >= len(profile.roles)
                or observed.ordinal != ordinal or observed.before != basis
                or observed.episode_id in used_ids):
                reject("fixed role admission requires completed prior episode")
            if profile.roles[ordinal].role_id == ROLE_VERIFICATION and acceptance is None:
                reject("only the original output check can call the verifier")
            retrieval = (not isinstance(execution, SingleRoleExecution)
                         and profile.roles[ordinal].role_id == ROLE_SOP_CONTEXT_RETRIEVAL)
            if retrieval != (observed.counter_receipt_id is not None):
                reject("Only starting a retrieval role can advance the saved retrieval counter.")
            if retrieval:
                if (observed.after.run_id, observed.after.incident_id, observed.after.state_version) != (
                    basis.run_id, basis.incident_id, basis.state_version + 1,
                ):
                    reject("The source read must record the state change that occurred.")
            elif observed.after != basis:
                reject("other role admission cannot change State")
            used_ids.add(observed.episode_id)
            admissions.append(observed)
            basis = observed.after
            reservation = result = tool_reserved = tool_observed = tool_committed = tool_refreshed = consumption = None
            refresh_reservation = refresh_observed = None
            role_rounds = tool_rounds = 0
        elif isinstance(observed, ToolCallReserved):
            if (not admissions or consumption is not None
                or (reservation is not None and tool_refreshed is None)):
                reject("approve the call against the current state or confirm it continues the original source read")
            role = profile.roles[admissions[-1].ordinal]
            request = observed.request
            if acceptance is not None and (role.role_id != ROLE_VERIFICATION or verifier_calls):
                reject("one verifier may extend the immutable acceptance prefix")
            if isinstance(execution, (FiveRoleExecution, NeutralRoleExecution, SingleRoleExecution)) and (
                not isinstance(observed, FiveRoleCallReserved)
                or observed.payload_scope.context.basis.kind != "state"
                or observed.payload_scope.context.basis.state != basis
                or observed.payload_scope.context.counts.agent_call_count != provider_calls + (profile.prior_provider_calls if isinstance(profile, SingleRoleProfile) else 0)
                or write_model_json(observed.payload_scope.context.bundle) != write_model_json(execution.profile.acceptance)
            ):
                reject("The saved request must keep the incident state, call count, and output check settings.")
            if (request.call_id in call_ids or request.context.role != role.role_id
                or (request.context.run_id, request.context.incident_id, request.context.trace_id,
                    request.context.state_version) != (
                        basis.run_id, basis.incident_id, execution.trace_id, basis.state_version)
                or write_stable_json(request.model.model_dump(mode="json")) != write_stable_json(profile.model.model_dump(mode="json"))
                or write_stable_json(request.settings.model_dump(mode="json")) != write_stable_json(profile.settings.model_dump(mode="json"))
                or request.prompt != role.prompt or request.timeout_ms != profile.timeout_ms
                or request.allowed_tools != role.allowed_tools
                or observed.material.selection.state != basis
                or write_model_json(observed.source_profile) != write_model_json(profile.source_profile)
                or len(set(observed.source_receipt_ids)) != len(observed.source_receipt_ids)
                or provider_calls >= profile.run_limits.max_agent_calls
                or role_rounds >= profile.role_execution.max_rounds_per_role):
                reject("call differs from exact effective resources, scope or budget")
            if tool_refreshed is not None and not set(tool_refreshed.receipt_ids).issubset(observed.source_receipt_ids):
                reject("continuation is missing the first source reads")
            call_ids.add(request.call_id)
            reservation = observed
            result = tool_reserved = tool_observed = tool_committed = tool_refreshed = None
            refresh_reservation = refresh_observed = None
            role_rounds += 1
        elif isinstance(observed, ToolCallObserved):
            if reservation is None or result is not None or consumption is not None:
                reject("A result needs an original call that has no saved result yet.")
            actual, request = observed.result, reservation.request
            if (actual.call_id != request.call_id or actual.context != request.context
                or actual.requested_model != request.model):
                reject("result differs from actual original invocation")
            provider_calls += int(actual.adapter_invoked)
            if request.context.role == ROLE_VERIFICATION:
                verifier_calls += 1
            result = observed
        elif isinstance(observed, SourceToolReserved):
            if (reservation is None or result is None or tool_reserved is not None
                or consumption is not None or result.result.status != CALL_COMPLETED
                or not call_record_complete(reservation, result)
                or len(result.result.tool_requests) != 1 or observed.call_id != result.result.call_id
                or tool_rounds >= profile.role_execution.max_tool_rounds
                or tool_attempts >= profile.tool_limits.max_attempts):
                reject("one actual selected source request and remaining tool budget required")
            # A tool response may not smuggle State proposals alongside its tool call.
            if result.result.completion_text:
                response = (load_source_role_response(result.result.completion_text)
                            if isinstance(execution, (FiveRoleExecution, NeutralRoleExecution, SingleRoleExecution)) else load_role_response(result.result.completion_text))
                role = profile.roles[admissions[-1].ordinal]
                reply_output = response.payload if isinstance(response, CommonRoleResponse) else response.output
                if (response.proposals or reply_output is not None or response.claim_checks
                    or response.role_id != role.role_id or response.role_profile != role.version
                    or response.basis != reservation.material.selection.state):
                    reject("A tool request must keep the original role and inputs, with no proposal or reply.")
            ids = (observed.observation_receipt_id, observed.command_id, observed.refresh_receipt_id)
            if len(set(ids)) != len(ids) or any(value in used_ids for value in ids):
                reject("Tool operation IDs must be distinct.")
            used_ids.update(ids)
            tool_reserved = observed
            tool_rounds += 1
            tool_attempts += 1
        elif isinstance(observed, SourceToolObserved):
            if (tool_reserved is None or tool_observed is not None
                or observed.call_id != tool_reserved.call_id):
                reject("A tool result needs its original dispatch with no recorded result yet.")
            if observed.status == TOOL_CALL_SUCCEEDED and (
                len(observed.events) != 2 or not isinstance(observed.events[-1], FinishedEvent)
                or observed.events[-1].action_id != observed.action_id
                or observed.events[-1].details.status != TRACE_ACTION_SUCCEEDED
                or not isinstance(observed.events[-1].details.result, ToolResult)
            ):
                reject("successful tool requires its original completed actual trace")
            handler_calls += int(observed.handler_invoked)
            tool_observed = observed
        elif isinstance(observed, SourceToolCommitted):
            if (tool_observed is None or tool_committed is not None or tool_reserved is None
                or tool_observed.status != TOOL_CALL_SUCCEEDED or observed.call_id != tool_reserved.call_id
                or observed.before != basis
                or (observed.state_receipt_id is not None and observed.state_receipt_id != tool_reserved.command_id)):
                reject("source command requires actual successful original production")
            tool_committed = observed
            basis = observed.after
        elif isinstance(observed, SourceRefreshReserved):
            if (tool_committed is None or tool_reserved is None or tool_refreshed is not None
                or tool_committed.state_receipt_id is None
                or refresh_reservation is not None
                or observed.call_id != tool_reserved.call_id):
                reject("the state must change and the earlier read must have a known result")
            if tool_observed is None or tool_observed.result is None or (
                observed.resource_id != tool_observed.result.resource_id
                or observed.operation != tool_observed.result.operation
                or observed.receipt_id != tool_reserved.refresh_receipt_id
            ):
                reject("refresh must repeat only the selected source operation at the new basis")
            selected_basis = (observed.request.input.state if isinstance(observed.request, SopRefreshRequest)
                              else observed.request.query.state)
            if selected_basis != basis:
                reject("refresh selector must bind actual new State")
            refresh_reservation, refresh_observed = observed, None
        elif isinstance(observed, SourceRefreshObserved):
            if (refresh_reservation is None or refresh_observed is not None
                or observed.receipt_id != refresh_reservation.receipt_id
                or observed.observation.resource_id != refresh_reservation.resource_id
                or observed.observation.operation != refresh_reservation.operation):
                reject("the new source read does not match the saved request")
            refresh_observed = observed
        elif isinstance(observed, SourceToolRefreshed):
            if (tool_committed is None or tool_refreshed is not None or tool_reserved is None
                or observed.call_id != tool_reserved.call_id
                or (tool_committed.state_receipt_id is not None and refresh_observed is None)
                or not observed.receipt_ids
                or len(set(observed.receipt_ids)) != len(observed.receipt_ids)):
                reject("continuation requires confirmed complete current source production")
            if tool_committed.state_receipt_id is None:
                if tool_reserved.observation_receipt_id not in observed.receipt_ids:
                    reject("When state stays the same, the source reply must match the original.")
            elif tool_reserved.observation_receipt_id in observed.receipt_ids:
                reject("new-basis refresh cannot relabel original source")
            tool_refreshed = observed
        elif isinstance(observed, CommonAcceptanceStarted):
            if (not isinstance(execution, (FiveRoleExecution, NeutralRoleExecution, SingleRoleExecution)) or acceptance is not None
                or len(admissions) != 4 or consumption is None or result is None
                or not isinstance(reservation, FiveRoleCallReserved)
                or observed.planning_call_id != result.result.call_id
                or observed.prefix_hash != previous or observed.prefix_provider_calls != provider_calls
                or provider_calls >= profile.run_limits.max_agent_calls):
                reject("The output check requires the completed planning records and verification permission.")
            response = load_source_role_response(result.result.completion_text or "")
            if response.payload is None:
                reject("actual original planning payload required")
            assembled = bind_semantic_payload(response.payload, reservation.payload_scope)
            if (write_model_json(assembled) != write_model_json(observed.candidate)
                or observed.context.basis != assembled.basis
                or observed.context.counts.agent_call_count != provider_calls
                or observed.context.counts.retrieval_count != sum(a.counter_receipt_id is not None for a in admissions)
                or observed.context.counts.replan_count != 0
                or write_model_json(observed.context.bundle) != write_model_json(execution.profile.acceptance)
                or observed.source_receipt_ids != reservation.source_receipt_ids
                or write_model_json(observed.context.model_copy(update={"counts": reservation.payload_scope.context.counts}))
                   != write_model_json(reservation.payload_scope.context)):
                reject("acceptance changed original payload binding, source scope or actual counts")
            acceptance = observed
        elif isinstance(observed, AcceptanceObserved):
            if (not isinstance(execution, (FiveRoleExecution, NeutralRoleExecution, SingleRoleExecution)) or acceptance is None
                or observed.final_provider_calls != provider_calls):
                reject("The completion requires its original output check entry.")
            observation = observed.acceptance.observation
            if (observation.kind != OutputKind.WITH_CONTEXT or observation.candidate != acceptance.candidate
                or write_model_json(observation.context) != write_model_json(acceptance.context)
                or (reservation is not None and reservation.request.context.role == ROLE_VERIFICATION and result is None)):
                reject("The completion must keep the original output check and account for any verifier call without a result.")
            if observed.acceptance.outcome in {ACCEPTED_RECOMMENDATION, HUMAN_HANDOFF}:
                if (verifier_calls != 1 or result is None or reservation is None
                    or result.result.status != CALL_COMPLETED or not result.result.adapter_invoked
                    or not call_record_complete(reservation, result)):
                    reject("final acceptance requires one actual complete verifier result")
                if isinstance(execution, NeutralRoleExecution):
                    request = reservation.request
                    if (len(request.messages) != 2 or request.messages[0].role != "system"
                        or request.messages[0].content != verifier_system_message()
                        or request.messages[1].role != "user"):
                        reject("The verifier must use the exact inputs shared by the configurations.")
                    value = NeutralVerifierInput.model_validate(strict_json_loads(request.messages[1].content))
                    neutral = NeutralVerifierResponse.model_validate(strict_json_loads(result.result.completion_text or ""))
                    material = strict_json_loads(acceptance.source_material)
                    if (not isinstance(material, dict) or value.claim_material_json != material.get("claims")
                        or write_model_json(value.context) != write_model_json(acceptance.context)
                        or write_model_json(value.candidate) != write_model_json(acceptance.candidate)
                        or write_model_json(neutral.basis) != write_model_json(acceptance.context.basis)
                        or neutral.claim_checks != observation.claim_checks):
                        reject("The unfinished check results differ from the saved entry and reply.")
                else:
                    text = result.result.completion_text or ""
                    response = (
                        load_verification_source_reply(text, acceptance.source_material)
                        if isinstance(execution, FiveRoleExecution)
                        and requested_claim_sources(reservation.request, acceptance.source_material)
                        else load_source_role_response(text)
                    )
                    if (response.role_id != ROLE_VERIFICATION or response.basis != basis
                        or response.claim_checks != observation.claim_checks):
                        reject("The final check results differ from the original verifier reply.")
            completion = observed
        else:
            if result is None or reservation is None or consumption is not None or tool_reserved is not None:
                reject("response consumption requires original completed non-tool call")
            # These locals already contain the fully checked preceding prefix.
            response = _response(execution, admissions, reservation, result)
            if (observed.call_id != result.result.call_id or observed.before != basis
                or len(observed.proposal_receipt_ids) != len(response.proposals)
                or len(set(observed.proposal_receipt_ids)) != len(observed.proposal_receipt_ids)
                or (observed.after.run_id, observed.after.incident_id, observed.after.state_version) != (
                    basis.run_id, basis.incident_id, basis.state_version + len(response.proposals))
                or (not response.proposals and observed.after != basis)):
                reject("entire exact original proposal sequence required")
            basis, consumption = observed.after, observed
        previous = digest(write_model_json(event))
    return ToolEpisodeHistory(
        execution, events, basis, tuple(admissions), reservation, result,
        tool_reserved, tool_observed, tool_committed, tool_refreshed, refresh_reservation, refresh_observed, consumption,
        provider_calls, handler_calls, tool_attempts, role_rounds, tool_rounds, previous, acceptance, completion,
    )
