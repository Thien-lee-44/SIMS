"""Apply role proposals through state and source checks."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final

from incident_platform.agents.responses import DomainGate, DtGate, RoleProposal, SopGate
from incident_platform.agents.role_input import EvidenceKey, build_role_input
from incident_platform.agents.roles import ROLE_SET, RoleDefinition
from incident_platform.contracts.errors import ContractViolation
from incident_platform.digital_twin.context_service import ContextService
from incident_platform.digital_twin.state_updates import apply_dt_context_delta
from incident_platform.evidence.loader import dump_evidence, parse_evidence
from incident_platform.evidence.model import AnyEvidenceRecord
from incident_platform.sop.source_interfaces import SopSourceReader
from incident_platform.sop.state_updates import (
    apply_sop_applicability_delta,
    apply_sop_missing_information_delta,
)
from incident_platform.state.binding import StateBinding, bind_incident_state
from incident_platform.state.change_error_codes import DUPLICATE_DELTA_ID
from incident_platform.state.delta import (
    AddMissingInformation,
    DeltaActor,
    IncrementRoutingCounter,
    ResolveMissingInformation,
    SetDigitalTwinContext,
    SetRecommendation,
    SetSopApplicability,
    StateDelta,
    revalidate_state_delta,
)
from incident_platform.state.loader import dump_incident_state, parse_incident_state
from incident_platform.state.model import PLAN_UNCERTAIN, IncidentState
from incident_platform.state.replay import replay_state_deltas
from incident_platform.state.transition import StateTransitionError, apply_state_delta
from incident_platform.tools.checked_state_sources import (
    SopEvaluationReader,
    SourceMaterialPolicy,
    SourceSelection,
    StateSourceFactory,
)

SOURCE_SCOPE_MISMATCH: Final = "SOURCE_SCOPE_MISMATCH"


ROUTER_ACTOR = DeltaActor(kind="service", actor_id="adaptive-router", role=None)


def role_actor(role: RoleDefinition) -> DeltaActor:
    return DeltaActor(kind="agent", actor_id="agent-" + role.role_id, role=role.role_id)


@dataclass(frozen=True)
class AcceptedRoleHistory:
    initial_state: IncidentState
    accepted_deltas: tuple[StateDelta, ...]
    current_state: IncidentState
    final_binding: StateBinding


class RoleStateSession:
    """Create one session for each workflow."""

    def __init__(
        self,
        state: IncidentState,
        stored_evidence: Mapping[EvidenceKey, AnyEvidenceRecord],
        *,
        source_reader: SopSourceReader,
        evaluation_reader: SopEvaluationReader,
        context_service: ContextService | None,
        source_material_policy: SourceMaterialPolicy,
    ) -> None:
        self._initial = self._state = parse_incident_state(dump_incident_state(state))
        self._evidence = {
            key: parse_evidence(dump_evidence(record)) for key, record in stored_evidence.items()
            if key in {(ref.run_id, ref.evidence_id) for ref in self._state.evidence_refs}
        }
        self.source_reader = source_reader
        self.evaluation_reader = evaluation_reader
        self.context_service = context_service
        self.source_factory = StateSourceFactory(
            policy=source_material_policy, source_reader=source_reader,
            evaluation_reader=evaluation_reader, context_service=context_service,
        )
        self._deltas: list[StateDelta] = []
        self._used = False

    @property
    def current_state(self) -> IncidentState:
        return self._state

    @property
    def stored_evidence(self) -> Mapping[EvidenceKey, AnyEvidenceRecord]:
        return {
            key: parse_evidence(dump_evidence(record)) for key, record in self._evidence.items()
        }

    @property
    def history(self) -> AcceptedRoleHistory:
        binding = bind_incident_state(self._state)
        replay_state_deltas(
            self._initial, tuple(self._deltas), expected_state_hash=binding.state_hash.value
        )
        return AcceptedRoleHistory(self._initial, tuple(self._deltas), self._state, binding)

    def begin(self, role: RoleDefinition) -> None:
        if self._used:
            _reject("ROLE_SESSION_ALREADY_USED", "Start a new session for each workflow.")
        build_role_input(role, self._state, self._evidence)
        self._used = True

    def record_routing_attempt(self, delta: StateDelta) -> StateDelta:
        """Count attempts in the app using the incident state counter."""
        checked = revalidate_state_delta(delta)
        if not self._used:
            _reject("ROLE_SESSION_NOT_STARTED", "routing requires a started application session")
        if checked.actor != ROUTER_ACTOR or len(checked.changes) != 1 or not isinstance(
            checked.changes[0], IncrementRoutingCounter
        ):
            _reject("ROUTING_COUNTER_ONLY", "router accounting permits one installed counter change")
        if any(previous.delta_id == checked.delta_id for previous in self._deltas):
            _reject(DUPLICATE_DELTA_ID, "an accepted delta identity cannot be reused")
        after = apply_state_delta(self._state, checked)
        self._deltas.append(checked)
        self._state = after
        return checked

    def accept(
        self, proposal: RoleProposal, role: RoleDefinition, *,
        source_scope: SourceSelection | None = None,
    ) -> StateDelta:
        """Source scope is application-selected access scope, never authority or a grant.

        The workflow supplies only the successful material selection delivered to
        this invocation. Direct application callers must explicitly select a scope;
        source checks and independent Digital Twin permissions remain mandatory.
        """
        if role not in ROLE_SET:
            _reject("UNREGISTERED_ROLE", "only the installed role definitions can propose")
        delta = revalidate_state_delta(proposal.delta)
        if delta.actor != role_actor(role):
            _reject("ROLE_ACTOR_MISMATCH", "proposal actor differs from the installed role actor")
        if any(change.op not in role.allowed_operations for change in delta.changes):
            _reject("ROLE_OPERATION_DENIED", "proposal exceeds the installed role permissions")
        if any(previous.delta_id == delta.delta_id for previous in self._deltas):
            _reject(DUPLICATE_DELTA_ID, "an accepted delta identity cannot be reused")
        available = {(ref.run_id, ref.evidence_id) for ref in self._state.evidence_refs}
        if any(
            (reference.run_id, reference.evidence_id) not in available
            for _, reference in delta._evidence_refs()
        ):
            _reject("UNAVAILABLE_ROLE_EVIDENCE", "proposal cites evidence outside accepted State")
        if any(
            isinstance(change, SetRecommendation)
            and change.recommendation_verification.verification_status != PLAN_UNCERTAIN
            for change in delta.changes
        ):
            _reject("SELF_VERIFICATION_DENIED", "planning cannot independently verify itself")
        gate = proposal.gate
        if isinstance(gate, SopGate | DtGate):
            if source_scope is None:
                _reject("SOURCE_SCOPE_REQUIRED", "source proposals require delivered application scope")
            checked_scope = SourceSelection.model_validate(source_scope)
            if (
                checked_scope.state != bind_incident_state(self._state)
                or len(checked_scope.evaluations) > self.source_factory.policy.max_evaluations
                or len(checked_scope.contexts) > self.source_factory.policy.max_contexts
            ):
                _reject(SOURCE_SCOPE_MISMATCH, "source scope differs from current incident state or configured limits")
            permitted = (
                gate.evaluation in checked_scope.evaluations if isinstance(gate, SopGate)
                else gate.context in checked_scope.contexts
            )
            if not permitted:
                _reject("SOURCE_NOT_DELIVERED", "proposal source was not in the delivered selection")
        if isinstance(gate, DomainGate):
            if any(isinstance(
                change, SetSopApplicability | SetDigitalTwinContext
                | AddMissingInformation | ResolveMissingInformation
            ) for change in delta.changes):
                _reject("VERIFIED_SOURCE_REQUIRED", "Check the source before changing a procedure result, Digital Twin result or missing item.")
            after = apply_state_delta(self._state, delta)
        elif isinstance(gate, DtGate):
            if self.context_service is None:
                _reject("VERIFIED_SOURCE_UNAVAILABLE", "no application context service is installed")
            assert self.context_service is not None
            after = apply_dt_context_delta(
                self._state, delta, gate.context, context_service=self.context_service
            ).state
        elif isinstance(gate, SopGate):
            evaluation = self.source_factory.evaluation(gate.evaluation)
            apply = (
                apply_sop_applicability_delta if gate.kind == "sop_applicability"
                else apply_sop_missing_information_delta
            )
            after = apply(
                self._state, delta, evaluation, source_reader=self.source_reader,
                context_service=self.context_service,
            ).state
        self._deltas.append(delta)
        self._state = after
        return delta


def _reject(code: str, message: str) -> None:
    raise StateTransitionError((ContractViolation(code, (), message),))
