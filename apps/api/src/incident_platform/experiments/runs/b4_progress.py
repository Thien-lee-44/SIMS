"""Read test-only case facts for B4 routing decisions."""

from pathlib import Path
from typing import TYPE_CHECKING, Literal, Self

from pydantic import model_validator

from incident_platform.agents.role_ids import (
    ROLE_EVIDENCE_CHECKING,
    ROLE_PLANNING,
    ROLE_SITUATION_ASSESSMENT,
    ROLE_SOP_CONTEXT_RETRIEVAL,
)
from incident_platform.agents.router import (
    ROUTE_FACT_FALSE,
    ROUTE_FACT_TRUE,
    ROUTE_FACT_UNKNOWN,
    STATE_FACT_RULES,
    TEST_RUN_FACT_RULES,
    AdaptivePolicy,
    FindRoutingFactsInState,
    RoutingFacts,
    RoutingPolicyId,
    Truth,
)
from incident_platform.common.content_hash import hash_bytes
from incident_platform.common.json_bytes import write_model_json
from incident_platform.contracts.source_operations import (
    CHECK_SOP,
    CHECK_SOP_MISSING,
    SOP_CHECK_TOOL,
    SOP_MISSING_FACTS_TOOL,
)
from incident_platform.contracts.strict_json import InvalidJsonError, strict_json_loads
from incident_platform.experiments.inputs.build_plan import ObservedCampaignTemplate
from incident_platform.experiments.inputs.digital_twin_conditions import DIGITAL_TWIN_OFF
from incident_platform.experiments.inputs.input_hashes import hash_event_sequence
from incident_platform.experiments.inputs.settings import (
    ObservedNativeConfig,
    ObservedRoleConfiguration,
)
from incident_platform.experiments.runs import b4_wait_for_context as b4_deferred_sop
from incident_platform.experiments.sources.case_catalog import load_comparison_cases
from incident_platform.experiments.sources.case_sources import load_case_sources
from incident_platform.experiments.sources.source_reads import (
    CaseSourceRead,
    CaseSourceReader,
)
from incident_platform.inference.model import CALL_COMPLETED, SourceToolKind
from incident_platform.output.full_model import FullRecord, StateOutputBasis
from incident_platform.persistence.roles.source_role_records import (
    ObservedAcceptanceCompleted,
    ObservedRoleRound,
)
from incident_platform.sop.location_models import StateCaseSopEvaluation
from incident_platform.sop.source_profile import reuse_case_source_checks
from incident_platform.state.binding import StateBinding, bind_incident_state
from incident_platform.state.model import CONFLICT_OPEN, IncidentState

if TYPE_CHECKING:
    from incident_platform.persistence.roles.source_role_history_store import ObservedRoleHistory

class B4RoutingTestCase(FullRecord):
    case_id: str
    event_sequence_sha256: str
    source_profile_sha256: str


class B4RoutingTestPlan(FullRecord):
    schema_id: Literal["b4_routing_test_cases"]
    authority: Literal["advice_only"]
    source_inventory: Literal["registered_sop_and_optional_dt"]
    policy_id: RoutingPolicyId

    cases: tuple[B4RoutingTestCase, ...]

    @model_validator(mode="after")
    def _scope(self) -> Self:
        ids = {item.case_id for item in self.cases}
        if not ids or len(ids) != len(self.cases):
            raise ValueError("Choose one or more B4 test cases with distinct names.")
        return self


def load_b4_routing_test_plan(path: Path, root: Path) -> B4RoutingTestPlan:
    routing_test_plan = B4RoutingTestPlan.model_validate(strict_json_loads(path.read_bytes()))
    with reuse_case_source_checks():
        cases = {
            case.case_id: case.scenario for case in load_comparison_cases(root) if case.in_standard_set
        }
        for scoped in routing_test_plan.cases:
            original = cases.get(scoped.case_id)
            if original is None:
                raise ValueError("Choose B4 test cases from the standard set.")
            if hash_event_sequence(original).value != scoped.event_sequence_sha256:
                raise ValueError("the B4 test case does not match the scenario file")
            binding = load_case_sources(root, scoped.case_id, DIGITAL_TWIN_OFF)
            if binding.source_profile_sha256 != scoped.source_profile_sha256:
                raise ValueError("the source settings do not match the B4 test case")
    return routing_test_plan


def use_b4_routing_test_rules(
    template: ObservedCampaignTemplate, routing_test_plan: B4RoutingTestPlan,
) -> ObservedCampaignTemplate:
    policy = template.adaptive_policy
    if (policy.policy_id, policy.fact_rules) != (
        routing_test_plan.policy_id, STATE_FACT_RULES,
    ):
        raise ValueError("use the standard B4 routing rules with these test cases")
    scope = hash_bytes(write_model_json(routing_test_plan))[:16]
    suite = template.suite_id + "-routing-check-" + scope
    return ObservedCampaignTemplate.model_validate(template.model_dump() | {
        "suite_id": suite, "dt_on_batch_id": suite + "-on", "dt_off_batch_id": suite + "-off",
        "adaptive_policy": policy.model_dump() | {
            "fact_rules": TEST_RUN_FACT_RULES,
        },
    })


def check_b4_routing_test_settings(config: ObservedNativeConfig, routing_test_plan: B4RoutingTestPlan) -> None:
    specific = config.configuration_specific
    if not isinstance(specific, ObservedRoleConfiguration) or not isinstance(specific.orchestration, AdaptivePolicy):
        raise ValueError("routing test cases require B4 rules")
    policy = specific.orchestration
    if (policy.policy_id, policy.fact_rules) != (
        routing_test_plan.policy_id, TEST_RUN_FACT_RULES,
    ):
        raise ValueError("the routing rules do not match the saved B4 settings")
    case = next((case for case in routing_test_plan.cases if case.case_id == config.scenario.scenario_instance_id), None)
    if (case is None or config.scenario.event_sequence_identity.value != case.event_sequence_sha256
            or config.common_factors.source_profile_sha256 != case.source_profile_sha256):
        raise ValueError("the selected case is missing from the approved routing test file")


def _sop_read_matches_round(
    receipt: CaseSourceRead, *,
    basis: StateBinding, trace_id: str, case_id: str, dt_mode: str, source_profile_sha256: str,
    retrieval_rounds: tuple[ObservedRoleRound, ...],
) -> bool:
    source = receipt.observation
    context = receipt.context
    tool_name = {CHECK_SOP: SOP_CHECK_TOOL, CHECK_SOP_MISSING: SOP_MISSING_FACTS_TOOL}.get(source.operation)
    if (
        receipt.basis != StateOutputBasis(kind="state", state=basis)
        or (context.run_id, context.incident_id, context.trace_id, context.state_version, context.role)
        != (basis.run_id, basis.incident_id, trace_id, basis.state_version, ROLE_SOP_CONTEXT_RETRIEVAL)
        or (receipt.case_id, receipt.dt_mode, receipt.source_profile_sha256)
        != (case_id, dt_mode, source_profile_sha256)
        or tool_name is None
        or not isinstance(source.artifact, StateCaseSopEvaluation)
    ):
        return False
    for round_ in retrieval_rounds:
        if round_.role_id != ROLE_SOP_CONTEXT_RETRIEVAL:
            continue
        for call in round_.calls:
            if call.request.context != context or call.result is None or call.result.status != CALL_COMPLETED:
                continue
            for tool in call.result.tool_requests:
                if tool.declaration.key != (tool_name, SourceToolKind.CASE):
                    continue
                try:
                    if strict_json_loads(tool.arguments_json) == {"resource_id": source.resource_id}:
                        return True
                except InvalidJsonError:
                    continue
    return False


async def _has_saved_sop_read(
    source_reader: CaseSourceReader, basis: StateBinding, trace_id: str,
    retrieval_rounds: tuple[ObservedRoleRound, ...],
) -> bool:
    if source_reader.basis != StateOutputBasis(kind="state", state=basis):
        return False
    delivered = frozenset(source_reader.delivered_receipt_ids)
    binding = source_reader.binding
    for receipt in source_reader.source_receipts:
        if receipt.receipt_id in delivered and _sop_read_matches_round(
            receipt, basis=basis, trace_id=trace_id, case_id=binding.case_id,
            dt_mode=binding.dt_mode, source_profile_sha256=binding.source_profile_sha256,
            retrieval_rounds=retrieval_rounds,
        ):
            return await source_reader.verify_receipt(receipt.receipt_id) == receipt
    return False


class B4ProgressReader:
    """Read routing facts for B4 test cases within the call limits."""

    def __init__(self, *, suite_id: str = "") -> None:
        self._defer_sop = b4_deferred_sop.enabled(suite_id)

    async def read_routing_facts(
        self, state: IncidentState, history: "ObservedRoleHistory",
        sources: CaseSourceReader | None,
    ) -> RoutingFacts:
        if sources is None:
            raise ValueError("Routing with a test model needs the source reader installed for this run.")
        basis = bind_incident_state(state)
        original = history.execution.initial_basis
        if (basis.run_id, basis.incident_id) != (original.run_id, original.incident_id):
            raise ValueError("The B4 test run records do not match the current incident state.")
        rounds = tuple(event.observation for event in history.events
                       if isinstance(event.observation, ObservedRoleRound))
        completed = tuple(item for item in rounds if item.complete)
        done = {item.role_id for item in completed}
        planned = next((item for item in reversed(completed) if item.role_id == ROLE_PLANNING), None)
        plan_current = (planned is not None and planned.candidate is not None and planned.after == basis)
        accepted = next((event.observation for event in reversed(history.events)
                         if isinstance(event.observation, ObservedAcceptanceCompleted)), None)
        # Check the saved SOP read for this run and state. Role-round IDs cover state changes.
        retrieval_rounds = tuple(item for item in rounds if item.role_id == ROLE_SOP_CONTEXT_RETRIEVAL)
        retrieval = any(item.complete for item in retrieval_rounds)
        has_sop_read = retrieval and await _has_saved_sop_read(
            sources, basis, history.execution.trace_id, retrieval_rounds,
        )
        deferred_ready = False
        if self._defer_sop and retrieval:
            finished_retrieval = next((item for item in retrieval_rounds if item.complete), None)
            ids = b4_deferred_sop.read_deferred_resources(finished_retrieval) if finished_retrieval is not None else ()
            if ids:
                has_sop_read = False
                records = await sources.verify_basis(sources.basis, sources.evidence_sources)
                eligible = b4_deferred_sop.eligible_resources(records, sources, capacity=len(ids))
                if ids == eligible:
                    contexts = await b4_deferred_sop.authenticated_contexts(
                        sources, basis, history.execution.trace_id, retrieval_rounds, ids,
                    )
                    if contexts:
                        planning_rounds = tuple(item for item in rounds if item.role_id == ROLE_PLANNING)
                        if not planning_rounds:
                            # Only the existing A4 route is now eligible, not A5/A6.
                            deferred_ready = True
                        else:
                            has_sop_read = await b4_deferred_sop.authenticated_sop(
                                sources, basis, history.execution.trace_id, planning_rounds, contexts,
                            )
        source_exhaustion: Truth = (ROUTE_FACT_FALSE if not retrieval or has_sop_read or deferred_ready else ROUTE_FACT_UNKNOWN)
        base = FindRoutingFactsInState().facts_from_state(state)
        return RoutingFacts.model_validate(base.model_dump() | {
            "fact_rules": TEST_RUN_FACT_RULES,
            "source": "incident_state_and_test_run",
            "handoff_required": ROUTE_FACT_FALSE,
            "sources_exhausted": source_exhaustion,
            "new_evidence": ROUTE_FACT_TRUE if state.evidence_refs and ROLE_SITUATION_ASSESSMENT not in done else ROUTE_FACT_FALSE,
            "unchecked_conflict": (ROUTE_FACT_TRUE if ROLE_EVIDENCE_CHECKING not in done and
                                   any(item.status == CONFLICT_OPEN for item in state.conflicts) else ROUTE_FACT_FALSE),
            "retrieval_needed": ROUTE_FACT_TRUE if not retrieval else ROUTE_FACT_FALSE,
            "replan_needed": (ROUTE_FACT_TRUE if planned is not None and not plan_current else ROUTE_FACT_FALSE),
            "plan_current": ROUTE_FACT_TRUE if plan_current else ROUTE_FACT_FALSE,
            "waiting_for_verification": ROUTE_FACT_TRUE if plan_current and accepted is None else ROUTE_FACT_FALSE,
            "completion_candidate": ROUTE_FACT_TRUE if plan_current and accepted is not None else ROUTE_FACT_FALSE,
        })
