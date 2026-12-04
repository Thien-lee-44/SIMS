"""Run the five roles with scripted model replies."""

import argparse
import json
import time
import uuid
from datetime import UTC, datetime

from pydantic import BaseModel

from incident_platform.agents.checked_role_workflow import verification_role_identity
from incident_platform.agents.role_ids import ROLE_PLANNING, ROLE_VERIFICATION
from incident_platform.agents.role_settings import read_role_resources
from incident_platform.agents.roles import RoleProfile
from incident_platform.agents.state_session import RoleStateSession
from incident_platform.agents.workflow import (
    RUN_ROLES_IN_FIXED_ORDER,
    FixedWorkflowPolicy,
    WorkflowTools,
)
from incident_platform.contracts.artifact_references import EvaluationRef, SopSourceRef
from incident_platform.contracts.claim_verdicts import CLAIM_UNCERTAIN
from incident_platform.contracts.incident_reply import HUMAN_HANDOFF
from incident_platform.digital_twin.query_model import GraphQuery, MapIdentity
from incident_platform.evidence.loader import dump_evidence
from incident_platform.experiments.commands.paired_runs import _demo_plan
from incident_platform.experiments.inputs.paired_plan import build_execution_configs
from incident_platform.experiments.inputs.role_hashes import build_five_role_config
from incident_platform.experiments.runs.role_runner import (
    RoleAttemptEnvironment,
    RoleRuntimeResources,
)
from incident_platform.experiments.runs.simulate_case_runs import _NoExternalSources
from incident_platform.experiments.storage.batch_export import _json_bytes
from incident_platform.experiments.storage.paired_records import B2ConfigurationSpecific
from incident_platform.experiments.storage.role_records import RoleExecutionPlan
from incident_platform.inference import (
    AdapterResponse,
    FakeInferenceAdapter,
    FakeReply,
    InferenceRequest,
    RunContext,
)
from incident_platform.inference.model import ROLE_INPUT_FIELD
from incident_platform.inference.port import InferencePort
from incident_platform.output.full_model import StateOutputBasis
from incident_platform.output.full_validator import FullOutputContext
from incident_platform.output.policy import (
    AcceptancePolicyBundle,
    AssessorIdentity,
    ExecutionCounts,
    OutputValidationPolicy,
)
from incident_platform.scenario.catalog import ValidatedCatalog
from incident_platform.scenario.model import SAMPLE_CASE_GROUP
from incident_platform.sop.evaluation_sources import EvidenceSourceRef
from incident_platform.state.binding import bind_incident_state
from incident_platform.state.evidence_session import EvidenceStateHistory
from incident_platform.state.model import IncidentState
from incident_platform.tools.builtins import read_only_registry
from incident_platform.tools.checked_state_sources import SourceMaterialPolicy
from incident_platform.tools.model import ToolLimits
from incident_platform.tracing.model import ToolPolicy, TraceLimits

PROFILE_ID = "simulated-fixed-b3"
NOTICE = "This run uses a scripted test model."
HANDOFF = "Obtain independent incident assessment; simulation cannot decide."


def selected_policy() -> OutputValidationPolicy:
    return OutputValidationPolicy(policy_id=PROFILE_ID, policy_version="fixed_roles_without_source_reads", max_retrievals=0,
                                  max_replans=0, max_agent_calls=5, max_raw_output_chars=20000)


class _Sources(_NoExternalSources):
    def __init__(self, run_id: str, history: EvidenceStateHistory) -> None:
        self.run_id = run_id
        self.records = {r.evidence_id: r for r in history.stored_evidence_records}

    def evidence_json(self, reference: EvidenceSourceRef) -> bytes | None:
        record = self.records.get(reference.evidence_id)
        if reference.run_id != self.run_id or record is None or reference.schema_id != record.schema_id:
            return None
        return _json_bytes(dump_evidence(record))


class _Unavailable:
    def load(self, reference: EvaluationRef) -> bytes | None:
        return None

    async def sop_json(self, context: RunContext, reference: SopSourceRef) -> bytes | None:
        return None

    async def map_json(self, context: RunContext, identity: MapIdentity) -> bytes | None:
        return None

    async def scope_for(self, context: RunContext, query: GraphQuery) -> None:
        return None


class _Permissions:
    def authorize(self, context: RunContext, tool: object, arguments: BaseModel) -> bool:
        return getattr(tool, "name", None) == "source.material.read"


def simulated_resources(context: RunContext, history: EvidenceStateHistory) -> RoleRuntimeResources:
    unavailable = _Unavailable()
    tools = WorkflowTools(
        read_only_registry(sources=unavailable, graph_policy=unavailable), _Permissions(),
        ToolLimits(max_input_chars=200000, max_output_bytes=200000, max_timeout_ms=5000, max_attempts=4),
        ToolPolicy(allowlist_id=PROFILE_ID, allowlist_version="no_tools",
                   permission_policy_id=PROFILE_ID, permission_policy_version="deny_tool_calls"), 5000,
    )

    def output_context(state: IncidentState, counts: ExecutionCounts) -> FullOutputContext:
        by_id = {r.evidence_id: r for r in history.stored_evidence_records}
        return FullOutputContext(
            run_id=state.run_id, incident_id=state.incident_id,
            basis=StateOutputBasis(kind="state", state=bind_incident_state(state)),
            evidence_sources=tuple(EvidenceSourceRef(
                schema_id=by_id[r.evidence_id].schema_id,
                run_id=r.run_id, evidence_id=r.evidence_id,
            ) for r in state.evidence_refs), sop_evaluations=(), dt_contexts=(), counts=counts,
            policy=selected_policy(), handoff_decision_requested=HANDOFF,
        )
    return RoleRuntimeResources(_Sources(context.run_id, history), unavailable, None, tools, output_context)


class SimulatedRoleAdapter:
    provider = "fake"

    def __init__(self) -> None:
        self.dispatches = 0

    async def generate(self, request: InferenceRequest) -> AdapterResponse:
        self.dispatches += 1
        content = json.loads(request.messages[1].content)
        role_input = content[ROLE_INPUT_FIELD]
        role = request.context.role
        reply: dict[str, object] = {
            "schema_id": "state_role_reply", "role_id": role,
            "role_profile": RoleProfile.FIXED_ORDER, "basis": role_input["basis"],
            "reason": NOTICE, "proposals": [], "output": None, "claim_checks": [],
        }
        if role == ROLE_PLANNING:
            evidence = [{"schema_id": r["schema_id"],
                         "run_id": request.context.run_id, "evidence_id": r["evidence_id"]}
                        for r in role_input["stored_evidence_records"]]
            reply["output"] = {
                "schema_id": "state_output",
                "run_id": request.context.run_id, "incident_id": request.context.incident_id,
                "basis": {"kind": "state", "state": role_input["basis"]},
                "assessment": {"summary": NOTICE, "claims": [{
                    "claim_id": "simulation-unassessed", "statement": NOTICE,
                    "evidence_refs": evidence, "sop_refs": [], "digital_twin_refs": [],
                }]}, "recommended_decision": HUMAN_HANDOFF, "proposed_actions": [],
                "unresolved_conflicts": [], "mandatory_missing_information": [],
                "outcome": {"status": HUMAN_HANDOFF, "reason": NOTICE,
                             "operator_decision_requested": HANDOFF},
            }
        elif role == ROLE_VERIFICATION:
            reply["claim_checks"] = [{
                "claim_id": claim["claim_id"], "status": CLAIM_UNCERTAIN, "reason": NOTICE,
                "evidence_refs": claim["original"]["evidence_refs"], "sop_refs": [], "digital_twin_refs": [],
            } for claim in content["material_claims"]]
        return await FakeInferenceAdapter([FakeReply(completion_text=json.dumps(reply))]).generate(request)


def simulated_plan(args: argparse.Namespace, catalog: ValidatedCatalog) -> RoleExecutionPlan:
    seed = catalog.find(args.scenario_id, args.scenario_input_id)
    if seed is None or seed.base.split != SAMPLE_CASE_GROUP:
        raise ValueError("Choose a case source for the B3 check.")
    plan = _demo_plan(args, catalog=catalog)
    document = plan.model_dump(mode="python", exclude_unset=True)
    common = document["case_plan"]["common_factors"]
    common["inference"]["limits"].update(max_tools=3, max_tool_requests=3, max_input_chars=300000)
    document["case_plan"]["suite_id"] = PROFILE_ID
    plan = type(plan).model_validate(document)
    configs = []
    for base, scenario in build_execution_configs(plan, catalog):
        specific = base.configuration_specific
        if not isinstance(specific, B2ConfigurationSpecific):
            continue
        initial = specific.initial_state_declarations.build("profile-admission", "profile-incident")
        history = EvidenceStateHistory(initial, (), initial, bind_incident_state(initial), (), (), ())
        scope = RunContext(run_id=initial.run_id, trace_id="profile-trace", incident_id=initial.incident_id,
                           state_version=0, role=None)
        runtime = simulated_resources(scope, history)
        source_policy = SourceMaterialPolicy(
                                           max_evaluations=0, max_contexts=0)
        session = RoleStateSession(initial, {}, source_reader=runtime.source_reader,
            evaluation_reader=runtime.evaluation_reader, context_service=None, source_material_policy=source_policy)
        resources = read_role_resources(runtime.tools, session, TraceLimits(
            max_events=1000, max_actions=400, max_total_bytes=4000000, max_event_bytes=200000,
            max_issues_per_action=20, max_source_links_per_action=100, max_parent_depth=20,
        ))
        last = resources.roles[-1]
        assessor = AssessorIdentity(kind="verification_role", implementation_id="fixed-role-verification",
            implementation_version=last.version, settings={
                "role": last.model_dump(mode="json"), "model": base.common_factors.model.model_dump(mode="json"),
                "settings": base.common_factors.inference.settings.model_dump(mode="json"),
                "timeout_ms": base.common_factors.inference.timeout_ms,
            })
        acceptance = AcceptancePolicyBundle(schema_id="state_output_policy",
            policy=selected_policy(), assessor=assessor, assessor_timeout_ms=5000,
            handoff_decision_requested=HANDOFF)
        config = build_five_role_config(base, scenario, resources=resources,
            orchestration=FixedWorkflowPolicy(policy_id=RUN_ROLES_IN_FIXED_ORDER,
                failure_policy="stop_on_failure", max_rounds_per_role=1, max_tool_rounds=0, max_proposals_per_response=0),
            acceptance=acceptance)
        assert config.common_factors.acceptance.assessor == verification_role_identity(config)
        configs.append(config)
    return RoleExecutionPlan(configs=tuple(configs), execution_scope="scripted_model")


def simulated_environment(plan: RoleExecutionPlan, catalog: ValidatedCatalog,
                          adapter: SimulatedRoleAdapter) -> RoleAttemptEnvironment:
    limits = plan.configs[0].common_factors.inference.limits
    return RoleAttemptEnvironment(catalog, lambda recorder: InferencePort(adapter, recorder=recorder, limits=limits),
        simulated_resources, datetime.fromisoformat(plan.configs[0].common_factors.replay.replay_origin),
        lambda: uuid.uuid4().hex, lambda: datetime.now(UTC), time.monotonic)
