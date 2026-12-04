"""Read the decision saved for an adaptive workflow without running it again."""

from typing import NoReturn

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncConnection

from incident_platform.agents.route_choices import ROUTE_CONSIDER_FINISH, ROUTE_HANDOFF
from incident_platform.output.policy_handoff import StopExecutionReference
from incident_platform.persistence.adaptive.adaptive_run_acceptance import (
    source_request as review_request,
)
from incident_platform.persistence.adaptive.adaptive_run_records import (
    ROUTE_FINISH_CANDIDATE,
    ROUTE_HANDOFF_PROPOSAL,
    AdaptiveHistory,
    RouteAdmitted,
)
from incident_platform.persistence.adaptive.adaptive_workflow_records import (
    B4_RESULT_FINISHED_AFTER_REVIEW,
    B4_RESULT_POLICY_HANDOFF,
    B4_RESULT_UNFINISHED,
    AdaptiveRunRecord,
    AdaptiveRunResult,
    AdaptiveRunStatus,
    fallback_disposition,
)
from incident_platform.persistence.decisions.final_decision_commands import _document, _wire
from incident_platform.persistence.decisions.final_decision_records import (
    DECISION_COMMITTED,
    DECISION_NOT_FINISHED,
    DecisionCommandOutcome,
    DecisionCommandRequest,
)
from incident_platform.persistence.decisions.policy_handoff_commands import (
    source_request as handoff_request,
)
from incident_platform.persistence.decisions.policy_handoff_records import (
    PolicyHandoffOutcome,
    PolicyHandoffRequest,
)
from incident_platform.persistence.errors import PersistenceError
from incident_platform.persistence.records import checked_bytes
from incident_platform.persistence.roles.role_execution_records import digest
from incident_platform.persistence.schema import (
    commit_receipts,
    decision_commands,
    decision_outcomes,
    state_versions,
)
from incident_platform.state.final_state import IncidentDecisionState, decision_record_json_bytes
from incident_platform.state.policy_handoff_state import policy_bytes, policy_hash


async def read_adaptive_result(
    connection: AsyncConnection, header: AdaptiveRunRecord, history: AdaptiveHistory,
) -> AdaptiveRunResult:
    run = AdaptiveRunStatus(header, history)
    last = history.events[-1].observation if history.events else None
    if history.stopped and isinstance(last, RouteAdmitted):
        if last.action == ROUTE_CONSIDER_FINISH and last.disposition == ROUTE_FINISH_CANDIDATE:
            assessed = await _read_decision(connection, review_request(history), history)
            if isinstance(assessed, DecisionCommandOutcome):
                disposition = (
                    B4_RESULT_FINISHED_AFTER_REVIEW if assessed.disposition == DECISION_COMMITTED
                    else B4_RESULT_UNFINISHED if assessed.disposition == DECISION_NOT_FINISHED
                    else assessed.disposition
                )
                return AdaptiveRunResult(run, disposition, assessed=assessed)
        elif last.action == ROUTE_HANDOFF and last.disposition == ROUTE_HANDOFF_PROPOSAL:
            request = handoff_request(
                header.profile.policy_handoff,
                StopExecutionReference(
                    service_id=header.service_id, execution_id=history.execution.execution_id,
                    event_sequence=len(history.events) - 1, event_hash=history.last_hash,
                ),
            )
            handoff = await _read_decision(connection, request, history)
            if isinstance(handoff, PolicyHandoffOutcome):
                handoff_disposition = (
                    B4_RESULT_POLICY_HANDOFF if handoff.disposition == DECISION_COMMITTED else handoff.disposition
                )
                return AdaptiveRunResult(run, handoff_disposition, policy=handoff)
    return AdaptiveRunResult(run, fallback_disposition(history))


async def _read_decision(
    connection: AsyncConnection, request: DecisionCommandRequest | PolicyHandoffRequest,
    history: AdaptiveHistory,
) -> DecisionCommandOutcome | PolicyHandoffOutcome | None:
    command_id = request.command_id
    outcome_row = (await connection.execute(
        select(decision_outcomes).where(decision_outcomes.c.command_id == command_id)
    )).mappings().one_or_none()
    if outcome_row is None:
        return None

    command_row = (await connection.execute(
        select(decision_commands).where(decision_commands.c.command_id == command_id)
    )).mappings().one_or_none()
    if command_row is None:
        _different_decision()
    basis = history.basis
    if (command_row["run_id"], command_row["incident_id"], command_row["state_version"]) != (
        basis.run_id, basis.incident_id, basis.state_version,
    ):
        _different_decision()

    outcome: DecisionCommandOutcome | PolicyHandoffOutcome
    if isinstance(request, DecisionCommandRequest):
        if _document(command_row, DecisionCommandRequest) != request or request.before != basis:
            _different_decision()
        outcome = _document(outcome_row, DecisionCommandOutcome)
        request_hash = digest(_wire(request))
    else:
        if policy_bytes(_document(command_row, PolicyHandoffRequest)) != policy_bytes(request):
            _different_decision()
        outcome = _document(outcome_row, PolicyHandoffOutcome)
        request_hash = policy_hash(request)

    if (outcome.command_id, outcome.request_hash, outcome.disposition) != (
        command_id, request_hash, outcome_row["disposition"],
    ):
        _different_decision()

    state = outcome.state
    if state is None:
        if outcome_row["receipt_id"] is not None:
            _different_decision()
    else:
        if (state.active_basis != basis or state.state_version != basis.state_version + 1
                or outcome_row["receipt_id"] != command_id):
            _different_decision()
        if isinstance(state, IncidentDecisionState):
            if history.completion is None or state.final_decision != history.completion.completed.decision:
                _different_decision()
            data = decision_record_json_bytes(state)
            state_hash = digest(data)
        else:
            if (not isinstance(request, PolicyHandoffRequest)
                    or state.observation.execution != request.execution
                    or policy_bytes(state.observation.profile) != policy_bytes(request.profile)):
                _different_decision()
            data = policy_bytes(state)
            state_hash = policy_hash(state)
        await _check_written_state(connection, command_id, state.run_id, state.incident_id,
                                   state.state_version, data, state_hash.value)
    return outcome


async def _check_written_state(
    connection: AsyncConnection, command_id: str, run_id: str, incident_id: str,
    state_version: int, data: bytes, state_hash: str,
) -> None:
    receipt = (await connection.execute(
        select(commit_receipts).where(commit_receipts.c.receipt_id == command_id),
    )).mappings().one_or_none()
    state_row = (await connection.execute(
        select(state_versions).where(
            state_versions.c.run_id == run_id, state_versions.c.incident_id == incident_id,
            state_versions.c.state_version == state_version,
        ),
    )).mappings().one_or_none()
    if receipt is None or state_row is None:
        _different_decision()
    if (receipt["run_id"], receipt["incident_id"], receipt["to_state_version"], receipt["delta_id"]) != (
        run_id, incident_id, state_version, command_id,
    ) or (state_row["producing_delta_id"], state_row["state_hash"]) != (command_id, state_hash):
        _different_decision()
    if checked_bytes(state_row["document"], state_row["storage_sha256"]) != data:
        _different_decision()


def _different_decision() -> NoReturn:
    raise PersistenceError("BUILDING_DECISION_MISMATCH", "The saved result differs from the workflow decision.")
