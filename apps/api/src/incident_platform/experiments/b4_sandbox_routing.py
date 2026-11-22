"""Explicit synthetic, read-only B4 routing fixtures; not operational authority."""

from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Self

from pydantic import model_validator

from incident_platform.experiments import b4_deferred_sop
from incident_platform.agents.router import AdaptivePolicy, RoutingFacts, StateV1RoutingDeriver, Truth
from incident_platform.contracts.strict_json import InvalidJsonError, strict_json_loads
from incident_platform.experiments.dev30_catalog import DEV10_CASE_IDS, load_dev30_catalog
from incident_platform.experiments.observed_native_records import ObservedNativeConfig, ObservedRoleConfiguration, exact
from incident_platform.experiments.dev30_source_binding import bind_dev30_sources
from incident_platform.experiments.dev30_source_observations import Dev30ObservedSources, Dev30SourceReadReceipt
from incident_platform.experiments.identities import hash_event_sequence
from incident_platform.experiments.observed_native_plan import ObservedCampaignTemplate
from incident_platform.output.full_model import FullRecord, StateOutputBasis
from incident_platform.persistence.observed_role_records import ObservedAcceptanceCompleted, ObservedRoleRound
from incident_platform.sop.development_profile import memoize_development_source_inspection
from incident_platform.sop.location_models import SopEvaluationV2
from incident_platform.state.binding import StateBinding, bind_incident_state
from incident_platform.state.model import IncidentState

if TYPE_CHECKING:
    from incident_platform.persistence.observed_role_journal import ObservedRoleHistory

B4_SANDBOX_DERIVER_ID = "synthetic-advisory-only"
B4_SANDBOX_DERIVER_VERSION = "synthetic-advisory-only-r2"


class B4SandboxCase(FullRecord):
    case_id: str
    event_sequence_sha256: str
    source_profile_sha256: str


class B4SandboxFixture(FullRecord):
    schema_id: Literal["dev30_b4_sandbox_fixture"]
    schema_version: Literal["1.0.0"]
    authority: Literal["synthetic_advisory_only"]
    source_inventory: Literal["registered_sop_and_optional_dt"]
    policy_id: Literal["b4-experimental-state-router"]
    policy_version: Literal["report-3.7-trial-r1"]
    cases: tuple[B4SandboxCase, ...]

    @model_validator(mode="after")
    def _scope(self) -> Self:
        ids = {item.case_id for item in self.cases}
        if not ids or len(ids) != len(self.cases) or not ids <= DEV10_CASE_IDS:
            raise ValueError("B4 sandbox manifest requires distinct declared DEV10 cases")
        return self


def load_b4_sandbox_fixture(path: Path, root: Path) -> B4SandboxFixture:
    fixture = B4SandboxFixture.model_validate(strict_json_loads(path.read_bytes()))
    with memoize_development_source_inspection():
        cases = {case.case_id: case.scenario for case in load_dev30_catalog(root)}
        for scoped in fixture.cases:
            original = cases.get(scoped.case_id)
            if original is None or hash_event_sequence(original).value != scoped.event_sequence_sha256:
                raise ValueError("B4 sandbox fixture differs from the original scenario")
            binding = bind_dev30_sources(root, scoped.case_id, "off")
            if binding.source_profile_sha256 != scoped.source_profile_sha256:
                raise ValueError("B4 sandbox fixture differs from the original source profile")
    return fixture


def apply_b4_sandbox_profile(
    template: ObservedCampaignTemplate, fixture: B4SandboxFixture,
) -> ObservedCampaignTemplate:
    policy = template.adaptive_policy
    if (policy.policy_id, policy.policy_version, policy.derivation_id, policy.derivation_version) != (
        fixture.policy_id, fixture.policy_version, "state1-inspection", "state1-inspection-r1",
    ):
        raise ValueError("B4 sandbox fixture requires the pristine supported routing policy")
    scope = sha256(exact(fixture)).hexdigest()[:16]
    suite = template.suite_id + "-sandbox-" + scope
    return ObservedCampaignTemplate.model_validate(template.model_dump() | {
        "suite_id": suite, "dt_on_batch_id": suite + "-on", "dt_off_batch_id": suite + "-off",
        "adaptive_policy": policy.model_dump() | {
            "derivation_id": B4_SANDBOX_DERIVER_ID, "derivation_version": B4_SANDBOX_DERIVER_VERSION,
        },
    })


def require_b4_sandbox_config(config: ObservedNativeConfig, fixture: B4SandboxFixture) -> None:
    specific = config.configuration_specific
    if not isinstance(specific, ObservedRoleConfiguration) or not isinstance(specific.orchestration, AdaptivePolicy):
        raise ValueError("sandbox routing requires a B4 policy")
    policy = specific.orchestration
    if (policy.policy_id, policy.policy_version, policy.derivation_id, policy.derivation_version) != (
        fixture.policy_id, fixture.policy_version, B4_SANDBOX_DERIVER_ID, B4_SANDBOX_DERIVER_VERSION,
    ):
        raise ValueError("sandbox routing differs from the frozen B4 profile")
    case = next((case for case in fixture.cases if case.case_id == config.scenario.scenario_instance_id), None)
    if (case is None or config.scenario.event_sequence_identity.value != case.event_sequence_sha256
            or config.common_factors.source_profile_sha256 != case.source_profile_sha256):
        raise ValueError("sandbox routing manifest does not authorize the frozen synthetic case")


def _receipt_matches_retrieval(
    receipt: Dev30SourceReadReceipt, *,
    basis: StateBinding, trace_id: str, case_id: str, dt_mode: str, source_profile_sha256: str,
    retrieval_rounds: tuple[ObservedRoleRound, ...],
) -> bool:
    source = receipt.observation
    context = receipt.context
    tool_name = {"sop_evaluate": "source.sop.evaluate", "sop_missing": "source.sop.missing"}.get(source.operation)
    if (
        receipt.basis != StateOutputBasis(kind="state", state=basis)
        or (context.run_id, context.incident_id, context.trace_id, context.state_version, context.role)
        != (basis.run_id, basis.incident_id, trace_id, basis.state_version, "sop_context_retrieval")
        or (receipt.case_id, receipt.dt_mode, receipt.source_profile_sha256)
        != (case_id, dt_mode, source_profile_sha256)
        or tool_name is None
        or not isinstance(source.artifact, SopEvaluationV2)
    ):
        return False
    for round_ in retrieval_rounds:
        if round_.role_id != "sop_context_retrieval":
            continue
        for call in round_.calls:
            if call.request.context != context or call.result is None or call.result.status != "completed":
                continue
            for tool in call.result.tool_requests:
                if (tool.name, tool.version) != (tool_name, "2.0.0"):
                    continue
                try:
                    if strict_json_loads(tool.arguments_json) == {"resource_id": source.resource_id}:
                        return True
                except InvalidJsonError:
                    continue
    return False


async def _has_owned_sop_read(
    source_owner: Dev30ObservedSources, basis: StateBinding, trace_id: str,
    retrieval_rounds: tuple[ObservedRoleRound, ...],
) -> bool:
    if source_owner.basis != StateOutputBasis(kind="state", state=basis):
        return False
    delivered = frozenset(source_owner.delivered_receipt_ids)
    binding = source_owner.binding
    for receipt in source_owner.source_receipts:
        if receipt.receipt_id in delivered and _receipt_matches_retrieval(
            receipt, basis=basis, trace_id=trace_id, case_id=binding.case_id,
            dt_mode=binding.dt_mode, source_profile_sha256=binding.source_profile_sha256,
            retrieval_rounds=retrieval_rounds,
        ):
            return await source_owner.verify_receipt(receipt.receipt_id) == receipt
    return False


class B4SandboxRoutingDeriver:
    """Use exact owned roles in the bounded, no-actuation synthetic workflow."""

    def __init__(self, *, suite_id: str = "") -> None:
        self._defer_sop = b4_deferred_sop.enabled(suite_id)

    def derive(self, state: IncidentState) -> RoutingFacts:
        raise ValueError("synthetic B4 routing requires its authenticated role journal")

    async def derive_for_journal(
        self, state: IncidentState, history: "ObservedRoleHistory", source_owner: Dev30ObservedSources,
    ) -> RoutingFacts:
        basis = bind_incident_state(state)
        original = history.execution.initial_basis
        if (basis.run_id, basis.incident_id) != (original.run_id, original.incident_id):
            raise ValueError("synthetic B4 journal does not own the active State")
        rounds = tuple(event.observation for event in history.events
                       if isinstance(event.observation, ObservedRoleRound))
        completed = tuple(item for item in rounds if item.complete)
        done = {item.role_id for item in completed}
        planned = next((item for item in reversed(completed) if item.role_id == "planning"), None)
        plan_current = (planned is not None and planned.candidate is not None and planned.after == basis)
        accepted = next((event.observation for event in reversed(history.events)
                         if isinstance(event.observation, ObservedAcceptanceCompleted)), None)
        # Role-round receipt IDs prove domain mutations, not read delivery.
        # Verify the original delivered SOP read for this exact scoped State.
        retrieval_rounds = tuple(item for item in rounds if item.role_id == "sop_context_retrieval")
        retrieval = any(item.complete for item in retrieval_rounds)
        receipt_present = retrieval and await _has_owned_sop_read(
            source_owner, basis, history.execution.trace_id, retrieval_rounds,
        )
        deferred_ready = False
        if self._defer_sop and retrieval:
            original = next((item for item in retrieval_rounds if item.complete), None)
            ids = b4_deferred_sop.captured_deferral(original) if original is not None else ()
            if ids:
                receipt_present = False
                records = await source_owner.verify_basis(source_owner.basis, source_owner.evidence_sources)
                eligible = b4_deferred_sop.eligible_resources(records, source_owner, capacity=len(ids))
                if ids == eligible:
                    contexts = await b4_deferred_sop.authenticated_contexts(
                        source_owner, basis, history.execution.trace_id, retrieval_rounds, ids,
                    )
                    if contexts:
                        planning_rounds = tuple(item for item in rounds if item.role_id == "planning")
                        if not planning_rounds:
                            # Only the existing A4 route is now eligible, not A5/A6.
                            deferred_ready = True
                        else:
                            receipt_present = await b4_deferred_sop.authenticated_sop(
                                source_owner, basis, history.execution.trace_id, planning_rounds, contexts,
                            )
        source_exhaustion: Truth = "false" if not retrieval or receipt_present or deferred_ready else "unknown"
        base = StateV1RoutingDeriver().derive(state)
        return RoutingFacts.model_validate(base.model_dump() | {
            "derivation_id": B4_SANDBOX_DERIVER_ID, "derivation_version": B4_SANDBOX_DERIVER_VERSION,
            "provenance": "deterministic-synthetic-allowance-and-current-state",
            "source": "synthetic_benchmark_owned_journal",
            "handoff_required": "false",
            "sources_exhausted": source_exhaustion,
            "new_evidence": "true" if state.evidence_refs and "situation_assessment" not in done else "false",
            "unchecked_conflict": ("true" if "evidence_checking" not in done and
                                   any(item.status == "unresolved" for item in state.conflicts) else "false"),
            "retrieval_needed": "true" if not retrieval else "false",
            "replan_needed": ("true" if planned is not None and not plan_current else "false"),
            "plan_current": "true" if plan_current else "false",
            "verification_pending": "true" if plan_current and accepted is None else "false",
            "completion_candidate": "true" if plan_current and accepted is not None else "false",
        })
