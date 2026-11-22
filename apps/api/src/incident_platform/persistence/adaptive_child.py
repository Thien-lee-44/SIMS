"""Actual one-role producer selected only by the installed adaptive parent."""

from typing import Literal

from sqlalchemy.ext.asyncio import AsyncConnection

from incident_platform.agents.common_roles import common_roles
from incident_platform.agents.roles import ROLE_SET, RoleDefinition
from incident_platform.agents.state_session import RoleStateSession
from incident_platform.experiments.role_configuration import freeze_role
from incident_platform.experiments.semantic_payload import PayloadScope
from incident_platform.persistence.adaptive_child_records import (
    SingleRoleEvent,
    SingleRoleExecution,
    SingleRoleProfile,
)
from incident_platform.persistence.adaptive_records import AdaptiveHistory, RouteAdmitted
from incident_platform.persistence.errors import PersistenceError
from incident_platform.persistence.five_role_producer import OwnedFiveRoleProducer
from incident_platform.persistence.five_role_records import FiveRoleEvent, FiveRoleExecution
from incident_platform.persistence.neutral_role_records import (
    NeutralRoleEvent,
    NeutralRoleExecution,
)
from incident_platform.persistence.observations import _known
from incident_platform.persistence.role_tool_history import ToolEpisodeHistory, _replay
from incident_platform.persistence.role_tool_records import (
    ToolEpisodeEvent,
    ToolEpisodeExecution,
)
from incident_platform.persistence.role_tool_store import RoleToolStore
from incident_platform.tools.source_material import SourceMaterial

ROLE_ACTIONS = {"a1": "situation_assessment", "a2": "evidence_checking", "a3": "sop_context_retrieval", "a4": "planning"}


def child_profile(history: AdaptiveHistory, route: RouteAdmitted, receipts: tuple[str, ...]) -> SingleRoleProfile:
    role = next(r for r in common_roles()[:-1] if r.role_id == ROLE_ACTIONS[route.action])
    document = history.execution.profile.episode.model_dump(mode="json")
    document.update(schema_version="5.0.0", capability="parent-owned-single-role-source-tools-r1",
        counting_policy="parent-owned-admission-r1", roles=[freeze_role(role).model_dump(mode="json")],
        parent_execution_id=history.execution.execution_id, parent_decision_id=route.decision_id,
        initial_receipt_ids=list(receipts), prior_provider_calls=history.provider_calls)
    document["bounds"]["max_agent_calls"] = route.remaining_calls
    # Each tool round can invoke up to max_attempts handlers. Reserve its worst case,
    # count only actual observations; no child's physical allowance resets global usage.
    document["role_execution"]["max_tool_rounds"] = min(document["role_execution"]["max_tool_rounds"],
        route.remaining_handlers // document["tool_limits"]["max_attempts"])
    return SingleRoleProfile.model_validate(document)


class SingleRoleStore(RoleToolStore):
    profile_model = SingleRoleProfile
    execution_model = SingleRoleExecution
    event_model = SingleRoleEvent
    schema_version = "5.0.0"

    def replay(self, execution: ToolEpisodeExecution | FiveRoleExecution | NeutralRoleExecution | SingleRoleExecution,
               events: tuple[ToolEpisodeEvent | FiveRoleEvent | NeutralRoleEvent | SingleRoleEvent, ...]) -> ToolEpisodeHistory:
        return _replay(SingleRoleExecution.model_validate(execution), tuple(SingleRoleEvent.model_validate(e) for e in events))

    def proposal_role(self, history: ToolEpisodeHistory) -> RoleDefinition:
        return next(r for r in ROLE_SET if r.role_id == history.execution.profile.roles[0].role_id)

    async def create(self, execution_id: str, run_id: str, incident_id: str, trace_id: str) -> ToolEpisodeHistory:
        raise PersistenceError("ADAPTIVE_PARENT_REQUIRED", "only atomic parent route admission creates this child")

    async def admit_next(self, execution_id: str) -> ToolEpisodeHistory:
        raise PersistenceError("ADAPTIVE_PARENT_REQUIRED", "parent already owns the sole episode admission")


class OwnedSingleRoleProducer(OwnedFiveRoleProducer):
    store_type = SingleRoleStore

    def _roles(self) -> tuple[RoleDefinition, ...]:
        return tuple(r for r in common_roles()[:-1] if r.role_id == self._store.profile.roles[0].role_id)

    def _scope(self, history: ToolEpisodeHistory, session: RoleStateSession, material: SourceMaterial) -> PayloadScope:
        from incident_platform.experiments.payload_scope import freeze_payload_scope
        from incident_platform.output.common_context import CommonOutputContext
        from incident_platform.output.common_validator import CommonSources
        from incident_platform.state.binding import bind_incident_state
        profile = self._store.profile
        if not isinstance(profile, SingleRoleProfile):
            raise PersistenceError("ADAPTIVE_PROFILE", "exact single-role profile required")
        state = session.current_state
        context = CommonOutputContext.model_validate({
            "schema_id": "output_acceptance_context", "schema_version": "1.0.0",
            "run_id": state.run_id, "incident_id": state.incident_id,
            "basis": {"kind": "state", "state": bind_incident_state(state)},
            "evidence_sources": [{"run_id": ref.run_id, "evidence_id": ref.evidence_id,
                "schema_id": session.canonical_evidence[(ref.run_id, ref.evidence_id)].schema_id,
                "schema_version": session.canonical_evidence[(ref.run_id, ref.evidence_id)].schema_version} for ref in state.evidence_refs],
            "sop_evaluations": material.selection.evaluations, "dt_contexts": material.selection.contexts,
            "counts": {"agent_call_count": profile.prior_provider_calls + history.provider_calls,
                "retrieval_count": state.routing_metadata.retrieval_count, "replan_count": state.routing_metadata.replan_count},
            "bundle": profile.acceptance})
        return freeze_payload_scope(context, CommonSources(state_sources=session.source_reader,
            state_evaluation_owner=session.evaluation_owner, state_context=session.context_service), state)

    def _tool_role(self, history: ToolEpisodeHistory) -> RoleDefinition:
        return self._roles()[0]

    def _projection_role(self, history: ToolEpisodeHistory) -> RoleDefinition:
        return self._store.proposal_role(history)

    async def _receipt_ids(self, connection: AsyncConnection, history: ToolEpisodeHistory) -> tuple[str, ...]:
        profile = history.execution.profile
        if not isinstance(profile, SingleRoleProfile):
            raise PersistenceError("ADAPTIVE_CHILD_PROFILE", "exact owned single-role profile required")
        fresh = await super()._receipt_ids(connection, history)
        retained = []
        for identity in profile.initial_receipt_ids:
            original = await _known(connection, identity)
            if original is None:
                raise PersistenceError("ADAPTIVE_SOURCE_MISSING", "original source receipt unavailable")
            if original.basis == history.basis:
                retained.append(identity)
        return tuple(dict.fromkeys((*retained, *fresh)))


def child_outcome(history: ToolEpisodeHistory) -> Literal["completed", "failed", "cancelled"] | None:
    """Inspect actual owned observations; absence is never success or permission to retry."""
    if history.consumption is not None:
        return "completed"
    if history.result is not None and history.result.result.status != "completed":
        return "cancelled" if history.result.result.status == "cancelled" else "failed"
    if history.tool_observed is not None and history.tool_observed.status != "succeeded":
        return "cancelled" if history.tool_observed.status == "cancelled" else "failed"
    # An exhausted owned continuation is a failed episode, not an invented call.
    # A pending reserved operation is deliberately excluded: its outcome is unknown.
    if history.result is not None and history.result.result.status == "completed":
        profile = history.execution.profile
        if history.result.result.tool_requests:
            if history.tool_reserved is None and (
                history.tool_rounds >= profile.role_execution.max_tool_rounds
                or history.tool_attempts >= profile.tool_limits.max_attempts
            ):
                return "failed"
            if history.tool_refreshed is not None and (
                history.provider_calls >= profile.bounds.max_agent_calls
                or history.role_rounds >= profile.role_execution.max_rounds_per_role
            ):
                return "failed"
    return None
