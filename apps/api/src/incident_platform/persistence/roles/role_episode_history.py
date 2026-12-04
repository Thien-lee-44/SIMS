"""Check exact event order. The store supplies the original records."""

from dataclasses import dataclass
from typing import NoReturn

from incident_platform.agents.responses import RoleResponse, load_role_response
from incident_platform.agents.role_ids import ROLE_SOP_CONTEXT_RETRIEVAL
from incident_platform.common.json_bytes import write_model_json, write_stable_json
from incident_platform.inference.model import CALL_COMPLETED
from incident_platform.persistence.errors import ROLE_HISTORY_INVALID, PersistenceError
from incident_platform.persistence.roles.role_episode_records import (
    SCHEDULE,
    EpisodeAdmitted,
    EpisodeCallObserved,
    EpisodeCallReserved,
    EpisodeEvent,
    EpisodeExecution,
    ResponseConsumed,
)
from incident_platform.persistence.roles.role_execution_records import digest
from incident_platform.state.binding import StateBinding, StateHashRef


def reject(message: str) -> NoReturn:
    raise PersistenceError(ROLE_HISTORY_INVALID, message)


@dataclass(frozen=True)
class EpisodeHistory:
    execution: EpisodeExecution
    events: tuple[EpisodeEvent, ...]
    basis: StateBinding
    admissions: tuple[EpisodeAdmitted, ...]
    reservation: EpisodeCallReserved | None
    result: EpisodeCallObserved | None
    consumption: ResponseConsumed | None
    provider_calls: int
    last_hash: StateHashRef

    def response(self) -> RoleResponse:
        if self.result is None or self.reservation is None or not self.admissions:
            reject("The original reply is unavailable.")
        assert self.result is not None and self.reservation is not None
        result = self.result.result
        if result.status != CALL_COMPLETED or result.completion_text is None or result.tool_requests:
            reject("failed or tool-requested response cannot supply State proposals")
        response = load_role_response(result.completion_text)
        role = self.execution.profile.resources.roles[self.admissions[-1].ordinal]
        if (
            response.role_id != role.role_id
            or response.role_profile != role.version
            or response.basis != self.admissions[-1].after
            or response.output is not None
            or response.claim_checks
            or len(response.proposals)
            > self.execution.profile.role_execution.max_proposals_per_response
        ):
            reject("response differs from original role/basis or active role and call limits")
        return response


def replay_episodes(
    execution: EpisodeExecution, events: tuple[EpisodeEvent, ...]
) -> EpisodeHistory:
    execution = EpisodeExecution.model_validate(execution)
    previous = digest(write_model_json(execution))
    basis = execution.initial_basis
    admissions: list[EpisodeAdmitted] = []
    reservation = None
    result = None
    consumption = None
    calls = 0
    call_ids: set[str] = set()
    episode_ids: set[str] = set()
    for index, event in enumerate(events):
        if (
            event.execution_id != execution.execution_id
            or event.sequence != index
            or event.previous_hash != previous
        ):
            reject("The saved role steps differ from the original order.")
        value = event.observation
        if isinstance(value, EpisodeAdmitted):
            if (admissions and consumption is None) or len(admissions) >= len(SCHEDULE):
                reject("prior response must be consumed before fixed next episode")
            if (
                value.ordinal != len(admissions)
                or value.before != basis
                or value.episode_id in episode_ids
            ):
                reject("episode order/identity/basis differs")
            retrieval = SCHEDULE[value.ordinal] == ROLE_SOP_CONTEXT_RETRIEVAL
            if retrieval != (value.counter_receipt_id is not None):
                reject("only retrieval admission changes the fixed schedule counter")
            if retrieval:
                if (value.after.run_id, value.after.incident_id, value.after.state_version) != (
                    basis.run_id,
                    basis.incident_id,
                    basis.state_version + 1,
                ):
                    reject("Starting a source read must advance the saved state with its updated counter.")
            elif value.after != basis:
                reject("non-retrieval admission cannot change State")
            admissions.append(value)
            episode_ids.add(value.episode_id)
            basis = value.after
            reservation = result = consumption = None
        elif isinstance(value, EpisodeCallReserved):
            if not admissions or reservation is not None or consumption is not None:
                reject("reserve one original call for each role run")
            request = value.request
            profile = execution.profile
            role = profile.resources.roles[admissions[-1].ordinal]
            if (
                request.call_id in call_ids
                or request.context.role != role.role_id
                or (
                    request.context.run_id,
                    request.context.incident_id,
                    request.context.trace_id,
                    request.context.state_version,
                )
                != (basis.run_id, basis.incident_id, execution.trace_id, basis.state_version)
                or write_stable_json(request.model.model_dump(mode="json"))
                != write_stable_json(profile.model.model_dump(mode="json"))
                or write_stable_json(request.settings.model_dump(mode="json"))
                != write_stable_json(profile.settings.model_dump(mode="json"))
                or request.timeout_ms != profile.timeout_ms
                or request.prompt != role.prompt
                or request.allowed_tools
                or value.material.selection.state != basis
                or len(set(value.source_receipt_ids)) != len(value.source_receipt_ids)
                or calls >= profile.run_limits.max_agent_calls
            ):
                reject("The reserved call does not match the role or tools in the run settings.")
            reservation = value
            call_ids.add(request.call_id)
        elif isinstance(value, EpisodeCallObserved):
            if reservation is None or result is not None or consumption is not None:
                reject("result needs one unresolved original reservation")
            actual, request = value.result, reservation.request
            if (
                actual.call_id != request.call_id
                or actual.context != request.context
                or actual.requested_model != request.model
            ):
                reject("result differs from original port request")
            calls += int(actual.adapter_invoked)
            result = value
        else:
            if result is None or reservation is None or consumption is not None:
                reject("response cannot be consumed without actual original result")
            if (
                value.call_id != result.result.call_id
                or value.before != basis
                or len(set(value.proposal_receipt_ids)) != len(value.proposal_receipt_ids)
                or (value.after.run_id, value.after.incident_id, value.after.state_version)
                != (
                    basis.run_id,
                    basis.incident_id,
                    basis.state_version + len(value.proposal_receipt_ids),
                )
            ):
                reject("consumption differs from original response and exact State chain")
            prefix = EpisodeHistory(
                execution,
                events[:index],
                basis,
                tuple(admissions),
                reservation,
                result,
                None,
                calls,
                previous,
            )
            response = prefix.response()
            if len(response.proposals) != len(value.proposal_receipt_ids):
                reject("whole response must consume every original proposal")
            if not response.proposals and value.after != basis:
                reject("empty response cannot change State")
            basis, consumption = value.after, value
        previous = digest(write_model_json(event))
    return EpisodeHistory(
        execution,
        events,
        basis,
        tuple(admissions),
        reservation,
        result,
        consumption,
        calls,
        previous,
    )
