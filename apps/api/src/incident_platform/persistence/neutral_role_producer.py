"""Neutral verification over the existing owned fixed-role scheduler and call journal."""

import json

import rfc8785

from incident_platform.agents.roles import RoleDefinition
from incident_platform.contracts.source_snapshot import source_snapshot
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.experiments.common_acceptance_record import common_acceptance_record
from incident_platform.inference.model import InferenceRequest, InferenceResult, RunContext, Message
from incident_platform.persistence.owned_role_source_budget import project_role_source_budget
from incident_platform.output.common_acceptance import (
    CommonAcceptanceResult,
    CommonAssessor,
    _claim_material,
)
from incident_platform.output.common_validator import CommonVerificationClaim
from incident_platform.output.neutral_verifier import OwnedNeutralAssessor
from incident_platform.persistence.errors import PersistenceError
from incident_platform.persistence.five_role_producer import OwnedFiveRoleProducer
from incident_platform.persistence.five_role_records import CommonAcceptanceStarted
from incident_platform.persistence.neutral_role_records import (
    NeutralAcceptanceObserved,
    NeutralRoleProfile,
    neutral_roles,
)
from incident_platform.persistence.role_execution_records import AcceptanceObserved
from incident_platform.persistence.role_tool_history import ToolEpisodeHistory
from incident_platform.persistence.role_tool_store import NeutralRoleStore


class OwnedNeutralRoleProducer(OwnedFiveRoleProducer):
    store_type = NeutralRoleStore
    _neutral_requests: dict[str, InferenceRequest]

    def _completion_observation(self, completed: AcceptanceObserved,
                                entry: CommonAcceptanceStarted,
                                result: CommonAcceptanceResult) -> AcceptanceObserved:
        return NeutralAcceptanceObserved.model_validate({
            **completed.model_dump(mode="json"),
            "original_acceptance": common_acceptance_record(entry.context, result),
        })

    def _roles(self) -> tuple[RoleDefinition, ...]:
        return neutral_roles()

    def _assessor(self, execution_id: str, entry: CommonAcceptanceStarted) -> CommonAssessor:
        return _NeutralVerifier(self, execution_id, entry)

    def _prepare_request(self, history: ToolEpisodeHistory, request: InferenceRequest) -> InferenceRequest:
        if request.context.role != "verification":
            # B3 r4: project committed source-call budget from this role journal.
            profile = history.execution.profile
            if (isinstance(profile, NeutralRoleProfile)
                and getattr(getattr(profile.verifier, "controls", None),
                            "response_framing", None) == "owned-typed-json-r4"):
                original = strict_json_loads(request.messages[1].content)
                if not isinstance(original, dict) or "owned_role_budget" in original:
                    raise PersistenceError("OWNED_B3_PROJECTION", "unexpected role input budget")
                original["owned_role_budget"] = project_role_source_budget(
                    role_id=request.context.role or "", max_agent_calls=profile.bounds.max_agent_calls,
                    provider_calls=history.provider_calls,
                    max_tool_rounds=profile.role_execution.max_tool_rounds,
                    consumed_tool_rounds=history.tool_rounds, retrieval_only=True)
                messages = (request.messages[0], Message(role="user", content=json.dumps(original)),
                            *request.messages[2:])
                return InferenceRequest.model_validate(source_snapshot(
                    request.model_copy(update={"messages": messages})))
            return request
        expected = self._neutral_requests.get(history.execution.execution_id) if hasattr(self, "_neutral_requests") else None
        if not isinstance(expected, InferenceRequest):
            raise PersistenceError("OWNED_NEUTRAL_ENTRY", "only original shared acceptance may invoke verification")
        if rfc8785.dumps(expected.context.model_dump(mode="json")) != rfc8785.dumps(request.context.model_dump(mode="json")):
            raise PersistenceError("OWNED_NEUTRAL_SCOPE", "neutral verifier belongs to another original scope")
        # No inherited State projection or third user message reaches this request.
        return InferenceRequest.model_validate(source_snapshot(expected))


class _NeutralVerifier:
    def __init__(self, producer: OwnedNeutralRoleProducer, execution_id: str,
                 entry: CommonAcceptanceStarted) -> None:
        self.producer, self.execution_id, self.entry = producer, execution_id, entry
        self._started = False

    async def assess(self, claims: tuple[CommonVerificationClaim, ...]) -> object:
        if self._started:
            raise PersistenceError("OWNED_NEUTRAL_STARTED", "original verification cannot be repeated")
        self._started = True
        material = strict_json_loads(self.entry.source_material)
        if not isinstance(material, dict) or material.get("claims") != _claim_material(claims).decode():
            raise PersistenceError("OWNED_COMMON_CLAIMS", "verifier must receive exact original material")
        history = await self.producer.admit_next(self.execution_id)
        profile = history.execution.profile
        if not isinstance(profile, NeutralRoleProfile) or self.entry.context.basis.kind != "state":
            raise PersistenceError("OWNED_NEUTRAL_PROFILE", "exact neutral State role capability required")
        basis = self.entry.context.basis.state

        async def invoke(request: InferenceRequest) -> InferenceResult:
            if not hasattr(self.producer, "_neutral_requests"):
                self.producer._neutral_requests = {}
            self.producer._neutral_requests[self.execution_id] = InferenceRequest.model_validate(source_snapshot(request))
            try:
                return await self.producer.invoke(self.execution_id)
            finally:
                self.producer._neutral_requests.pop(self.execution_id, None)

        assessor = OwnedNeutralAssessor(profile=profile.verifier,
            call_id=self.producer._new_call_id(), run_context=RunContext(
                run_id=basis.run_id, incident_id=basis.incident_id,
                trace_id=history.execution.trace_id, state_version=basis.state_version, role="verification"),
            candidate=self.entry.candidate, context=self.entry.context,
            invoke_owned_verifier=invoke)
        return await assessor.assess(claims)
