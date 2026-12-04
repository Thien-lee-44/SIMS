"""Prepare and run the role selected by the adaptive workflow."""

from collections.abc import Callable
from typing import Literal

from sqlalchemy.ext.asyncio import AsyncConnection

from incident_platform.agents.role_ids import (
    ROLE_PLANNING,
    ROLE_SOP_CONTEXT_RETRIEVAL,
    ROLE_VERIFICATION,
)
from incident_platform.agents.role_settings import get_role_settings
from incident_platform.agents.roles import RoleDefinition, role_definition
from incident_platform.agents.router import role_for_route
from incident_platform.agents.source_role_response import CommonRoleResponse
from incident_platform.agents.source_roles import build_source_roles
from incident_platform.agents.state_session import RoleStateSession
from incident_platform.inference.model import CALL_CANCELLED, CALL_COMPLETED
from incident_platform.inference.port import InferenceAdapter
from incident_platform.output.semantic_payload import PayloadScope
from incident_platform.persistence.adaptive.adaptive_role_records import (
    SingleRoleEvent,
    SingleRoleExecution,
    SingleRoleProfile,
)
from incident_platform.persistence.adaptive.adaptive_run_records import (
    EPISODE_CANCELLED,
    EPISODE_COMPLETED,
    EPISODE_FAILED,
    AdaptiveHistory,
    RouteAdmitted,
)
from incident_platform.persistence.errors import ADAPTIVE_SOURCE_MISSING, PersistenceError
from incident_platform.persistence.observation_records import read_observation
from incident_platform.persistence.observations import SourceObservationStore
from incident_platform.persistence.roles.five_role_records import FiveRoleEvent, FiveRoleExecution
from incident_platform.persistence.roles.role_record_kinds import RoleRecordKind
from incident_platform.persistence.roles.role_tool_history import ToolEpisodeHistory, _replay
from incident_platform.persistence.roles.role_tool_producer import (
    RoleEpisodeRunner,
    RoleRequestSettings,
    RoleSourceSelectionFactory,
)
from incident_platform.persistence.roles.role_tool_records import (
    ToolEpisodeEvent,
    ToolEpisodeExecution,
)
from incident_platform.persistence.roles.role_tool_store import RoleToolStore
from incident_platform.persistence.roles.shared_verifier_run_records import (
    NeutralRoleEvent,
    NeutralRoleExecution,
)
from incident_platform.tools.checked_state_sources import SourceMaterial
from incident_platform.tools.model import TOOL_CALL_CANCELLED, TOOL_CALL_SUCCEEDED
from incident_platform.tracing.session import TraceSession


def child_profile(history: AdaptiveHistory, route: RouteAdmitted, receipts: tuple[str, ...]) -> SingleRoleProfile:
    role_id = role_for_route(route.action)
    if role_id is None or role_id == ROLE_VERIFICATION:
        raise PersistenceError("ADAPTIVE_CHILD_PROFILE", "this route does not start a reasoning role")
    role = next(role for role in build_source_roles() if role.role_id == role_id)
    document = history.execution.profile.episode.model_dump(mode="json")
    document.update(schema_id=RoleRecordKind.CHILD_PROFILE,
        roles=[get_role_settings(role).model_dump(mode="json")],
        parent_execution_id=history.execution.execution_id, parent_decision_id=route.decision_id,
        initial_receipt_ids=list(receipts), prior_provider_calls=history.provider_calls)
    document["run_limits"]["max_agent_calls"] = route.remaining_calls
    # Each tool round can invoke up to max_attempts handlers. Reserve its worst case,
    # count only actual observations; no child's physical allowance resets global usage.
    document["role_execution"]["max_tool_rounds"] = min(document["role_execution"]["max_tool_rounds"],
        route.remaining_handlers // document["tool_limits"]["max_attempts"])
    return SingleRoleProfile.model_validate(document)


class SingleRoleStore(RoleToolStore):
    profile_model = SingleRoleProfile
    execution_model = SingleRoleExecution
    event_model = SingleRoleEvent
    run_kind = RoleRecordKind.CHILD_RUN
    step_kind = RoleRecordKind.CHILD_STEP

    def replay(self, execution: ToolEpisodeExecution | FiveRoleExecution | NeutralRoleExecution | SingleRoleExecution,
               events: tuple[ToolEpisodeEvent | FiveRoleEvent | NeutralRoleEvent | SingleRoleEvent, ...]) -> ToolEpisodeHistory:
        return _replay(SingleRoleExecution.model_validate(execution), tuple(SingleRoleEvent.model_validate(e) for e in events))

    def proposal_role(self, history: ToolEpisodeHistory) -> RoleDefinition:
        return role_definition(history.execution.profile.roles[0].role_id)

    async def create(self, execution_id: str, run_id: str, incident_id: str, trace_id: str) -> ToolEpisodeHistory:
        raise PersistenceError("ADAPTIVE_PARENT_REQUIRED", "only atomic parent route admission creates this child")

    async def admit_next(self, execution_id: str) -> ToolEpisodeHistory:
        raise PersistenceError("ADAPTIVE_PARENT_REQUIRED", "The parent run has already admitted its one role step.")


def _build_child_scope(history: ToolEpisodeHistory, session: RoleStateSession, material: SourceMaterial) -> PayloadScope:
    from incident_platform.output.check_output_references import CommonSources
    from incident_platform.output.payload_scope import check_payload_scope
    from incident_platform.output.reference_output_context import CommonOutputContext
    from incident_platform.state.binding import bind_incident_state
    profile = history.execution.profile
    if not isinstance(profile, SingleRoleProfile):
        raise PersistenceError("ADAPTIVE_PROFILE", "exact single-role profile required")
    state = session.current_state
    context = CommonOutputContext.model_validate({
        "schema_id": "output_context",
        "run_id": state.run_id, "incident_id": state.incident_id,
        "basis": {"kind": "state", "state": bind_incident_state(state)},
        "evidence_sources": [{"run_id": ref.run_id, "evidence_id": ref.evidence_id,
            "schema_id": session.stored_evidence[(ref.run_id, ref.evidence_id)].schema_id} for ref in state.evidence_refs],
        "sop_evaluations": material.selection.evaluations, "dt_contexts": material.selection.contexts,
        "counts": {"agent_call_count": profile.prior_provider_calls + history.provider_calls,
            "retrieval_count": state.routing_metadata.retrieval_count, "replan_count": state.routing_metadata.replan_count},
        "bundle": profile.acceptance})
    return check_payload_scope(context, CommonSources(state_sources=session.source_reader,
        state_evaluation_reader=session.evaluation_reader, state_context=session.context_service), state)



async def _include_parent_receipts(
    connection: AsyncConnection, history: ToolEpisodeHistory, new_read_ids: tuple[str, ...],
) -> tuple[str, ...]:
    profile = history.execution.profile
    if not isinstance(profile, SingleRoleProfile):
        raise PersistenceError("ADAPTIVE_CHILD_PROFILE", "The role settings must match the original settings for this step.")
    completed_calls = []
    for identity in profile.initial_receipt_ids:
        original = await read_observation(connection, identity)
        if original is None:
            raise PersistenceError(ADAPTIVE_SOURCE_MISSING, "original source receipt unavailable")
        if original.basis == history.basis:
            completed_calls.append(identity)
    return tuple(dict.fromkeys((*completed_calls, *new_read_ids)))




def build_single_role_runner(
    sources: SourceObservationStore, *, service_id: str, profile: SingleRoleProfile,
    adapter: InferenceAdapter, new_call_id: Callable[[], str], clock: Callable[[], str],
    source_factory: RoleSourceSelectionFactory, trace: TraceSession,
) -> RoleEpisodeRunner:
    role_id = profile.roles[0].role_id
    roles = tuple(role for role in build_source_roles()[:-1] if role.role_id == role_id)
    state_roles = (role_definition(role_id),)
    settings = RoleRequestSettings(
        roles, roles, state_roles, CommonRoleResponse,
        frozenset({ROLE_SOP_CONTEXT_RETRIEVAL, ROLE_PLANNING, ROLE_VERIFICATION}), build_scope=_build_child_scope,
    )
    return RoleEpisodeRunner(
        sources, service_id=service_id, profile=profile, adapter=adapter, new_call_id=new_call_id,
        clock=clock, source_factory=source_factory, trace=trace, store_type=SingleRoleStore,
        request_settings=settings, include_prior_receipts=_include_parent_receipts,
    )


def child_outcome(history: ToolEpisodeHistory) -> Literal["completed", "failed", "cancelled"] | None:
    """Read the original saved observations. Missing records leave the result unresolved."""
    if history.consumption is not None:
        return EPISODE_COMPLETED
    if history.result is not None and history.result.result.status != CALL_COMPLETED:
        return EPISODE_CANCELLED if history.result.result.status == CALL_CANCELLED else EPISODE_FAILED
    if history.tool_observed is not None and history.tool_observed.status != TOOL_CALL_SUCCEEDED:
        return EPISODE_CANCELLED if history.tool_observed.status == TOOL_CALL_CANCELLED else EPISODE_FAILED
    # Mark the role step failed when the continuation budget runs out.
    # Leave out a reserved operation whose result is still unknown.
    if history.result is not None and history.result.result.status == CALL_COMPLETED:
        profile = history.execution.profile
        if history.result.result.tool_requests:
            if history.tool_reserved is None and (
                history.tool_rounds >= profile.role_execution.max_tool_rounds
                or history.tool_attempts >= profile.tool_limits.max_attempts
            ):
                return EPISODE_FAILED
            if history.tool_refreshed is not None and (
                history.provider_calls >= profile.run_limits.max_agent_calls
                or history.role_rounds >= profile.role_execution.max_rounds_per_role
            ):
                return EPISODE_FAILED
    return None
