"""Run roles in order and use one verifier for raw evidence and state."""

from collections.abc import Awaitable, Callable

from incident_platform.agents.role_ids import ROLE_VERIFICATION
from incident_platform.common.json_bytes import write_stable_json
from incident_platform.contracts.reply_check_codes import VERIFIER_CLAIMS_MISMATCH
from incident_platform.contracts.source_copy import copy_source_values
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.inference.model import InferenceRequest, InferenceResult, RunContext
from incident_platform.inference.port import InferenceAdapter
from incident_platform.output.check_output_references import CommonVerificationClaim
from incident_platform.output.reference_acceptance import (
    CommonAcceptanceResult,
    CommonAssessor,
    _claim_material,
)
from incident_platform.output.shared_verifier import SharedClaimVerifier
from incident_platform.output.tool_run_acceptance import common_acceptance_record
from incident_platform.persistence.errors import PersistenceError
from incident_platform.persistence.observations import SourceObservationStore
from incident_platform.persistence.roles.five_role_producer import (
    FixedRoleRun,
    VerificationCalls,
    fixed_role_request_settings,
)
from incident_platform.persistence.roles.five_role_records import CommonAcceptanceStarted
from incident_platform.persistence.roles.role_execution_records import AcceptanceObserved
from incident_platform.persistence.roles.role_tool_history import ToolEpisodeHistory
from incident_platform.persistence.roles.role_tool_producer import RoleSourceSelectionFactory
from incident_platform.persistence.roles.role_tool_store import NeutralRoleStore
from incident_platform.persistence.roles.shared_verifier_run_records import (
    NeutralAcceptanceObserved,
    NeutralRoleProfile,
    neutral_roles,
)
from incident_platform.tracing.session import TraceSession


def _add_original_acceptance(completed: AcceptanceObserved,
                            entry: CommonAcceptanceStarted,
                            result: CommonAcceptanceResult) -> AcceptanceObserved:
    return NeutralAcceptanceObserved.model_validate({
        **completed.model_dump(mode="json"),
        "original_acceptance": common_acceptance_record(entry.context, result),
    })



class _VerificationRequests:
    def __init__(self) -> None:
        self.requests: dict[str, InferenceRequest] = {}

    def prepare_request(self, history: ToolEpisodeHistory, request: InferenceRequest) -> InferenceRequest:
        if request.context.role != ROLE_VERIFICATION:
            return request
        expected = self.requests.get(history.execution.execution_id)
        if not isinstance(expected, InferenceRequest):
            raise PersistenceError("ORIGINAL_OUTPUT_REVIEW_REQUIRED", "Verification requires the original output review.")
        if write_stable_json(expected.context.model_dump(mode="json")) != write_stable_json(request.context.model_dump(mode="json")):
            raise PersistenceError("VERIFIER_REQUEST_CONTEXT_MISMATCH", "The verifier request does not match the original run context.")
        # Send exactly the request prepared by the independent assessor.
        return InferenceRequest.model_validate(copy_source_values(expected))


class _NeutralVerifier:
    def __init__(
        self, calls: VerificationCalls, execution_id: str, entry: CommonAcceptanceStarted, *,
        requests: _VerificationRequests, new_call_id: Callable[[], str],
    ) -> None:
        self.calls, self.execution_id, self.entry = calls, execution_id, entry
        self.requests, self.new_call_id = requests, new_call_id
        self._started = False

    async def assess(self, claims: tuple[CommonVerificationClaim, ...]) -> object:
        if self._started:
            raise PersistenceError("VERIFICATION_ALREADY_STARTED", "Verification has already started.")
        self._started = True
        material = strict_json_loads(self.entry.source_material)
        if not isinstance(material, dict) or material.get("claims") != _claim_material(claims).decode():
            raise PersistenceError(VERIFIER_CLAIMS_MISMATCH, "verifier must receive exact original material")
        history = await self.calls.admit_next(self.execution_id)
        profile = history.execution.profile
        if not isinstance(profile, NeutralRoleProfile) or self.entry.context.basis.kind != "state":
            raise PersistenceError("STATE_VERIFIER_SETTINGS_REQUIRED", "The verifier needs its installed settings and the incident state.")
        basis = self.entry.context.basis.state

        async def invoke(request: InferenceRequest) -> InferenceResult:
            self.requests.requests[self.execution_id] = InferenceRequest.model_validate(copy_source_values(request))
            try:
                return await self.calls.invoke(self.execution_id)
            finally:
                self.requests.requests.pop(self.execution_id, None)

        assessor = SharedClaimVerifier(profile=profile.verifier,
            call_id=self.new_call_id(), run_context=RunContext(
                run_id=basis.run_id, incident_id=basis.incident_id,
                trace_id=history.execution.trace_id, state_version=basis.state_version, role=ROLE_VERIFICATION),
            candidate=self.entry.candidate, context=self.entry.context,
            call_installed_verifier=invoke)
        return await assessor.assess(claims)



def build_neutral_role_runner(
    sources: SourceObservationStore, *, service_id: str, profile: NeutralRoleProfile,
    adapter: InferenceAdapter, new_call_id: Callable[[], str], clock: Callable[[], str],
    source_factory: RoleSourceSelectionFactory, trace: TraceSession,
    verification_calls: VerificationCalls | None = None,
    before_completion: Callable[[str], None] | None = None,
    finish_role: Callable[[], None] | None = None,
    publish_history: Callable[[ToolEpisodeHistory], Awaitable[None]] | None = None,
    restore_trace: Callable[[ToolEpisodeHistory], None] | None = None,
) -> FixedRoleRun:
    requests = _VerificationRequests()

    def make_assessor(calls: VerificationCalls, execution_id: str, entry: CommonAcceptanceStarted) -> CommonAssessor:
        return _NeutralVerifier(calls, execution_id, entry, requests=requests, new_call_id=new_call_id)

    return FixedRoleRun(
        sources, service_id=service_id, profile=profile, adapter=adapter, new_call_id=new_call_id,
        clock=clock, source_factory=source_factory, trace=trace, store_type=NeutralRoleStore,
        request_settings=fixed_role_request_settings(neutral_roles(), prepare_request=requests.prepare_request),
        make_assessor=make_assessor, save_result=_add_original_acceptance,
        verification_calls=verification_calls, before_completion=before_completion, finish_role=finish_role,
        publish_history=publish_history, restore_trace=restore_trace,
    )
