"""Explicit no-network/no-spend five-role plumbing profile, never model quality."""

import argparse
import json
import time
import uuid
from datetime import UTC, datetime

from pydantic import BaseModel

from incident_platform.agents.roles import ROLE_SET_VERSION
from incident_platform.agents.state_session import RoleStateSession
from incident_platform.agents.workflow import FixedWorkflowPolicy, WorkflowTools
from incident_platform.contracts.artifact_references import EvaluationRef, SopSourceRef
from incident_platform.digital_twin.query_model import GraphQuery, SnapshotIdentity
from incident_platform.evidence.loader import dump_evidence
from incident_platform.experiments.b2 import B2StateHistory
from incident_platform.experiments.export import _json_bytes
from incident_platform.experiments.fixed_role_identities import configure_roles_v4
from incident_platform.experiments.fixed_role_workflow import verification_role_identity
from incident_platform.experiments.paired_cli import _demo_plan
from incident_platform.experiments.paired_plan import derive_execution_configs
from incident_platform.experiments.paired_records import B2ConfigurationSpecific
from incident_platform.experiments.role_configuration import freeze_role_resources
from incident_platform.experiments.role_records import RoleExecutionPlan
from incident_platform.experiments.role_runner import RoleAttemptEnvironment, RoleRuntimeResources
from incident_platform.experiments.simulated_dev import _NoExternalSources
from incident_platform.inference import (
    AdapterResponse,
    FakeInferenceAdapter,
    FakeReply,
    InferenceRequest,
    RunContext,
)
from incident_platform.inference.port import InferencePort
from incident_platform.output.full_model import StateOutputBasis
from incident_platform.output.full_validator import (
    ExecutionCounts,
    FullOutputContext,
    OutputValidationPolicy,
)
from incident_platform.output.policy import AcceptancePolicyBundle, AssessorIdentity
from incident_platform.scenario.catalog import ValidatedCatalog
from incident_platform.sop.evaluation_sources import EvidenceSourceRef
from incident_platform.state.binding import bind_incident_state
from incident_platform.state.model import IncidentState
from incident_platform.tools.builtins import read_only_registry
from incident_platform.tools.model import ToolLimits
from incident_platform.tools.source_material import SourceMaterialPolicy
from incident_platform.tracing.model import ToolPolicy, TraceLimits

PROFILE_ID = "simulated-fixed-b3"
NOTICE = "Engineering simulation only; no live inference, semantic quality or operational approval."
HANDOFF = "Obtain independent incident assessment; simulation cannot decide."


def selected_policy() -> OutputValidationPolicy:
    return OutputValidationPolicy(policy_id=PROFILE_ID, policy_version="r1", max_retrievals=0,
                                  max_replans=0, max_agent_calls=5, max_raw_output_chars=20000)


class _Sources(_NoExternalSources):
    def __init__(self, run_id: str, history: B2StateHistory) -> None:
        self.run_id = run_id
        self.records = {r.evidence_id: r for r in history.canonical_evidence_records}

    def evidence_json(self, reference: EvidenceSourceRef) -> bytes | None:
        record = self.records.get(reference.evidence_id)
        if reference.run_id != self.run_id or record is None or reference.schema_version != record.schema_version:
            return None
        return _json_bytes(dump_evidence(record))


class _Unavailable:
    def load(self, reference: EvaluationRef) -> bytes | None:
        return None

    async def sop_json(self, context: RunContext, reference: SopSourceRef) -> bytes | None:
        return None

    async def snapshot_json(self, context: RunContext, identity: SnapshotIdentity) -> bytes | None:
        return None

    async def scope_for(self, context: RunContext, query: GraphQuery) -> None:
        return None


class _Permissions:
    def authorize(self, context: RunContext, tool: object, arguments: BaseModel) -> bool:
        return getattr(tool, "name", None) == "source.material.read"


def simulated_resources(context: RunContext, history: B2StateHistory) -> RoleRuntimeResources:
    unavailable = _Unavailable()
    tools = WorkflowTools(
        read_only_registry(sources=unavailable, graph_policy=unavailable), _Permissions(),
        ToolLimits(max_input_chars=200000, max_output_bytes=200000, max_timeout_ms=5000, max_attempts=4),
        ToolPolicy(allowlist_id=PROFILE_ID, allowlist_version="r1",
                   permission_policy_id=PROFILE_ID, permission_policy_version="r1"), 5000,
    )

    def output_context(state: IncidentState, counts: ExecutionCounts) -> FullOutputContext:
        by_id = {r.evidence_id: r for r in history.canonical_evidence_records}
        return FullOutputContext(
            run_id=state.run_id, incident_id=state.incident_id,
            basis=StateOutputBasis(kind="state", state=bind_incident_state(state)),
            evidence_sources=tuple(EvidenceSourceRef(
                schema_id="evidence_record", schema_version=by_id[r.evidence_id].schema_version,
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
        projection = content["projection"]
        role = request.context.role
        reply: dict[str, object] = {
            "schema_id": "role_response", "schema_version": "1.0.0", "role_id": role,
            "role_version": ROLE_SET_VERSION, "basis": projection["basis"],
            "reason": NOTICE, "proposals": [], "output": None, "judgments": [],
        }
        if role == "planning":
            evidence = [{"schema_id": r["schema_id"], "schema_version": r["schema_version"],
                         "run_id": request.context.run_id, "evidence_id": r["evidence_id"]}
                        for r in projection["canonical_evidence_records"]]
            reply["output"] = {
                "schema_id": "structured_output", "schema_version": "2.0.0",
                "run_id": request.context.run_id, "incident_id": request.context.incident_id,
                "basis": {"kind": "state", "state": projection["basis"]},
                "assessment": {"summary": NOTICE, "claims": [{
                    "claim_id": "simulation-unassessed", "statement": NOTICE,
                    "evidence_refs": evidence, "sop_refs": [], "digital_twin_refs": [],
                }]}, "recommended_decision": "human_handoff", "proposed_actions": [],
                "unresolved_conflicts": [], "mandatory_missing_information": [],
                "terminal": {"status": "human_handoff", "reason": NOTICE,
                             "operator_decision_requested": HANDOFF},
            }
        elif role == "verification":
            reply["judgments"] = [{
                "claim_id": claim["claim_id"], "status": "uncertain", "reason": NOTICE,
                "evidence_refs": claim["original"]["evidence_refs"], "sop_refs": [], "digital_twin_refs": [],
            } for claim in content["material_claims"]]
        return await FakeInferenceAdapter([FakeReply(completion_text=json.dumps(reply))]).generate(request)


def simulated_plan(args: argparse.Namespace, catalog: ValidatedCatalog) -> RoleExecutionPlan:
    seed = catalog.find(args.scenario_id, args.scenario_version)
    if seed is None or seed.base.split != "development":
        raise ValueError("B3 smoke requires an explicit DEV source")
    plan = _demo_plan(args, catalog=catalog)
    document = plan.model_dump(mode="python", exclude_unset=True)
    common = document["pilot_plan"]["common_factors"]
    common["inference"]["limits"].update(max_tools=3, max_tool_requests=3, max_input_chars=300000)
    document["pilot_plan"]["suite_id"] = PROFILE_ID
    plan = type(plan).model_validate(document)
    configs = []
    for base, scenario in derive_execution_configs(plan, catalog):
        specific = base.configuration_specific
        if not isinstance(specific, B2ConfigurationSpecific):
            continue
        initial = specific.initial_state_declarations.build("profile-admission", "profile-incident")
        history = B2StateHistory(initial, (), initial, bind_incident_state(initial), (), (), ())
        scope = RunContext(run_id=initial.run_id, trace_id="profile-trace", incident_id=initial.incident_id,
                           state_version=0, role=None)
        runtime = simulated_resources(scope, history)
        source_policy = SourceMaterialPolicy(factory_id="state-source-material", factory_version="source-material-r1",
                                           max_evaluations=0, max_contexts=0)
        session = RoleStateSession(initial, {}, source_reader=runtime.source_reader,
            evaluation_owner=runtime.evaluation_owner, context_service=None, source_material_policy=source_policy)
        resources = freeze_role_resources(runtime.tools, session, TraceLimits(
            max_events=1000, max_actions=400, max_total_bytes=4000000, max_event_bytes=200000,
            max_diagnostics_per_action=20, max_source_links_per_action=100, max_parent_depth=20,
        ))
        last = resources.roles[-1]
        assessor = AssessorIdentity(kind="verification_role", implementation_id="fixed-role-verification",
            implementation_version=last.version, settings={
                "role": last.model_dump(mode="json"), "model": base.common_factors.model.model_dump(mode="json"),
                "settings": base.common_factors.inference.settings.model_dump(mode="json"),
                "timeout_ms": base.common_factors.inference.timeout_ms,
            })
        acceptance = AcceptancePolicyBundle(schema_id="acceptance_policy_bundle", schema_version="1.0.0",
            validator_version="full-output-validator-r1", output_schema_version="2.0.0",
            policy=selected_policy(), assessor=assessor, assessor_timeout_ms=5000,
            handoff_decision_requested=HANDOFF)
        config = configure_roles_v4(base, scenario, resources=resources,
            orchestration=FixedWorkflowPolicy(policy_id="b3-fixed-five-role", policy_version="fixed-workflow-r1",
                failure_policy="stop_on_failure", max_rounds_per_role=1, max_tool_rounds=0, max_proposals_per_response=0),
            acceptance=acceptance)
        assert config.common_factors.acceptance.assessor == verification_role_identity(config)
        configs.append(config)
    return RoleExecutionPlan(configs=tuple(configs), execution_scope="simulated_engineering")


def simulated_environment(plan: RoleExecutionPlan, catalog: ValidatedCatalog,
                          adapter: SimulatedRoleAdapter) -> RoleAttemptEnvironment:
    limits = plan.configs[0].common_factors.inference.limits
    return RoleAttemptEnvironment(catalog, lambda recorder: InferencePort(adapter, recorder=recorder, limits=limits),
        simulated_resources, datetime.fromisoformat(plan.configs[0].common_factors.replay.replay_origin),
        lambda: uuid.uuid4().hex, lambda: datetime.now(UTC), time.monotonic)
