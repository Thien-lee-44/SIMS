"""Prepare the installed model and its source tools for a check."""

from dataclasses import asdict, dataclass
from pathlib import Path

from pydantic import BaseModel

from incident_platform.agents.role_settings import SavedToolDefinition
from incident_platform.contracts.artifact_references import ArtifactHash, SopSourceRef
from incident_platform.contracts.claim_verdicts import CLAIM_UNCERTAIN
from incident_platform.contracts.incident_reply import (
    ADD_INCIDENT_DETAILS_TO_REPLY,
    INCIDENT_ANSWER_FIELDS,
)
from incident_platform.digital_twin.query_model import GraphQuery
from incident_platform.experiments.inputs.paired_hashes import build_raw_or_state_config
from incident_platform.experiments.inputs.reasoning_input import RUN_INPUT_INCIDENT_STATE
from incident_platform.experiments.inputs.tool_execution_settings import SingleAgentResources
from incident_platform.experiments.inputs.tool_run_hashes import build_tool_run_config
from incident_platform.experiments.inputs.tool_run_plan import SourceToolRunPlan
from incident_platform.experiments.runs.prepare_evidence_batch import (
    EvidenceRunPlan,
    build_evidence_run_settings,
)
from incident_platform.experiments.storage.paired_records import (
    B2ConfigurationSpecific,
    InitialStateDeclarations,
)
from incident_platform.experiments.storage.run_records import SEED_UNSUPPORTED, FactorReference
from incident_platform.inference import _transformers_tool_worker
from incident_platform.inference.model import (
    InferenceLimits,
    PromptReference,
    RunContext,
)
from incident_platform.inference.transformers_tool_adapter import (
    MAX_INPUT_CHARS,
    MAX_TIMEOUT_MS,
    MODEL,
)
from incident_platform.inference.transformers_tool_settings import (
    native_rendering_identity,
    tool_settings_id,
)
from incident_platform.output.check_output_references import CommonSources, CommonVerificationClaim
from incident_platform.output.model import OutputKind
from incident_platform.output.policy import AssessorIdentity, OutputValidationPolicy
from incident_platform.output.reference_acceptance import CommonAcceptanceBinding
from incident_platform.output.reference_output_context import CommonAcceptancePolicy
from incident_platform.scenario.catalog import (
    ValidatedCatalog,
    load_seed_catalog,
    select_scenario_inputs,
)
from incident_platform.scenario.model import BASE_REPORTS
from incident_platform.scenario.variants import generate_variant
from incident_platform.sop.definition_hash import hash_sop_definition
from incident_platform.sop.definition_io import load_sop_definition_json
from incident_platform.sop.definition_model import SopDefinition
from incident_platform.sop.source_profile import (
    CaseSourceSteps,
    InstalledCaseSources,
    ModelToolCase,
    install_case_sources,
)
from incident_platform.state.model import RISK_UNKNOWN
from incident_platform.tools.executor import ToolRegistry
from incident_platform.tools.model import ToolLimits
from incident_platform.tools.source_contracts import (
    SOURCE_TOOL_DECLARATIONS,
    SourceToolDataKind,
    source_tool_definition,
)
from incident_platform.tools.source_settings import (
    DtToolSelector,
    SopToolSelector,
    SourceToolProfile,
)
from incident_platform.tracing.model import ToolContract, ToolPolicy, TraceLimits

PROFILE_ID = "installed-model-source-tools"
ORIGIN = "2026-10-25T00:00:00.000000Z"
PROMPT = PromptReference(prompt_id="check-model-source-tools", instruction_set="read_sources_before_reply")
INSTRUCTIONS = (
    "Inspect only the supplied incident evidence and available source resources. "
    "The sample evidence has no authority to approve actions. "
    "You may request one registered source tool per response using its native tool syntax. "
    "Source resource identifiers are sop-main and dt-location. Use no more than two source calls. "
    "When ready, return exactly one JSON object matching semantic_response_contract, without "
    "Markdown. State every genuinely unresolved finding; never invent source facts, permissions "
    "or identifiers. The same instructions apply to raw evidence and incident state."
)
LIMITS = InferenceLimits(
    max_input_chars=MAX_INPUT_CHARS,
    max_tools=3,
    max_output_chars=65536,
    max_tool_requests=1,
    max_timeout_ms=MAX_TIMEOUT_MS,
)


async def _schema_only(context: RunContext, arguments: BaseModel) -> object:
    raise RuntimeError("transport schema registry has no execution authority")


def transport_registry() -> ToolRegistry:
    return ToolRegistry(source_tool_definition(d.name, _schema_only) for d in SOURCE_TOOL_DECLARATIONS)


def installed_tool_settings_id() -> str:
    return tool_settings_id(native_rendering_identity(transport_registry(), SOURCE_TOOL_DECLARATIONS))



class UncertainClaimChecker:
    """Use a fixed review reply for runs and checks of saved results."""

    async def assess(self, claims: tuple[CommonVerificationClaim, ...]) -> object:
        return [
            {
                "claim_id": c.claim_id,
                "status": CLAIM_UNCERTAIN,
                "reason": "The checker marks each claim as uncertain.",
                **{
                    name: getattr(c.original, name).copy()
                    if isinstance(getattr(c.original, name), list)
                    else getattr(c.original, name)
                    for name in ("evidence_refs", "sop_refs", "digital_twin_refs")
                },
            }
            for c in claims
        ]


def acceptance_policy() -> CommonAcceptancePolicy:
    return CommonAcceptancePolicy(
        schema_id="output_context_policy",
        policy=OutputValidationPolicy(
            policy_id=PROFILE_ID,
            policy_version="two_source_reads",
            max_retrievals=2,
            max_replans=0,
            max_agent_calls=3,
            max_raw_output_chars=65536,
        ),
        assessor=AssessorIdentity(
            kind="in_process",
            implementation_id="mark-claims-uncertain",
            implementation_version="mark_every_claim_uncertain",
            settings={"model_calls": 0, "semantic_quality": "not_assessed"},
        ),
        assessor_timeout_ms=1000,
        handoff_decision_requested="Review the synthetic incident observations.",
    )


def acceptance_binding() -> CommonAcceptanceBinding:
    policy = acceptance_policy()
    return CommonAcceptanceBinding(
        policy, policy.assessor, UncertainClaimChecker(), CommonSources()
    )


@dataclass(frozen=True)
class CaseSources:
    scenario_id: str
    scenario_input_id: str
    sop_bytes: bytes
    sop: SopDefinition
    sop_ref: SopSourceRef
    query: GraphQuery


def _model_tool_inputs(
    installed: InstalledCaseSources,
) -> tuple[tuple[ModelToolCase, CaseSourceSteps, bytes], ...]:
    cases = {
        case.scenario_id: (case, raw)
        for case, raw in zip(installed.document.cases, installed.baseline_sop_bytes, strict=True)
    }
    selections = installed.selection.model_tool_cases
    if not selections or len({item.scenario_id for item in selections}) != len(selections):
        raise ValueError("Choose distinct cases for the model tool check.")
    result = []
    for item in selections:
        if item.scenario_id not in cases:
            raise ValueError("A case for the model tool check is missing from the source profile.")
        case, raw = cases[item.scenario_id]
        if item.target_entity_id not in {query.query.target_entity_id for query in case.location_queries}:
            raise ValueError("The source profile must include the chosen location question.")
        result.append((item, case, raw))
    return tuple(result)


def model_tool_source_hashes(root: Path) -> dict[str, str]:
    installed = install_case_sources(root)
    checks = {installed.document.dt_file.path: installed.document.dt_file.sha256}
    for _, case, _ in _model_tool_inputs(installed):
        for file in (case.scenario_file, case.baseline_sop_file):
            checks[file.path] = file.sha256
    return checks


def installed_sources(root: Path) -> tuple[CaseSources, ...]:
    installed = install_case_sources(root)
    cases = []
    for selection, case, raw in _model_tool_inputs(installed):
        sop = load_sop_definition_json(raw)
        reference = SopSourceRef(
            schema_id="sop_definition",
            sop_id=sop.sop_id,
            step_set=sop.step_set,
            artifact_hash=ArtifactHash.model_validate(asdict(hash_sop_definition(sop))),
        )
        query = GraphQuery.model_validate(
            {
                "query_id": f"{case.scenario_id}_location",
                "map_ref": installed.document.map_ref,
                "kind": "location",
                "target_entity_id": selection.target_entity_id,
                "relation_types": ["contains", "located_in"],
                "selected_attribute_ids": [],
                "max_depth": 4,
                "max_nodes": 100,
                "as_of": installed.document.replay_origin,
                "map_age_limit": {
                    "policy_id": PROFILE_ID,
                    "max_age_ms": 0,
                },
            }
        )
        cases.append(CaseSources(case.scenario_id, case.scenario_input_id, raw, sop, reference, query))
    return tuple(cases)


def resources(case: CaseSources) -> SingleAgentResources:
    return SingleAgentResources(
        source_profile=SourceToolProfile(
            sop=(
                SopToolSelector(
                    resource_id="sop-main",
                    sop=case.sop_ref,
                    step_ids=tuple(s.step_id for s in case.sop.steps),
                ),
            ),
            digital_twin=(DtToolSelector(resource_id="dt-location", query=case.query),),
        ),
        source_transition_policy="refresh-source-check-counts",
        response_contract=INCIDENT_ANSWER_FIELDS,
        response_adapter=ADD_INCIDENT_DETAILS_TO_REPLY,
        prompt=PROMPT,
        instructions=INSTRUCTIONS,
        tools=tuple(
            SavedToolDefinition(
                declaration=d,
                input_contract=ToolContract(
                    schema_id=SourceToolDataKind.REQUEST
                ),
                output_contract=ToolContract(
                    schema_id=SourceToolDataKind.READ
                ),
                effects="read-only",
            )
            for d in SOURCE_TOOL_DECLARATIONS
        ),
        inference_limits=LIMITS,
        max_calls=3,
        max_tools_per_call=1,
        tool_limits=ToolLimits(
            max_input_chars=4096, max_output_bytes=262144, max_timeout_ms=5000, max_attempts=2
        ),
        tool_policy=ToolPolicy(
            allowlist_id=PROFILE_ID,
            allowlist_version="incident_source_tools",
            permission_policy_id="read-case-source-files",
            permission_policy_version="read_selected_case_files",
        ),
        tool_timeout_ms=5000,
        trace_limits=TraceLimits(
            max_actions=100,
            max_events=200,
            max_total_bytes=16777216,
            max_event_bytes=524288,
            max_issues_per_action=16,
            max_source_links_per_action=32,
            max_parent_depth=8,
        ),
    )


def build_model_tool_plan(root: Path, batch_id: str) -> tuple[SourceToolRunPlan, ValidatedCatalog]:
    cases = installed_sources(root)
    catalog = select_scenario_inputs(
        load_seed_catalog(root / "scenarios"), tuple((c.scenario_id, c.scenario_input_id) for c in cases)
    )
    configs = []
    for case in cases:
        base_plan = EvidenceRunPlan.model_validate(
            {
                "suite_id": PROFILE_ID,
                "batch_id": batch_id,
                "instances": [
                    {
                        "scenario_id": case.scenario_id,
                        "scenario_input_id": case.scenario_input_id,
                        "evidence_variant": BASE_REPORTS,
                    }
                ],
                "repetitions": 1,
                "seeds": [None],
                "seed_policy": "greedy-without-seed",
                "declared_seed_support": SEED_UNSUPPORTED,
                "prompt": PROMPT.model_dump(),
                "common_factors": {
                    "model": MODEL.model_dump(),
                    "inference": {
                        "settings": {
                            "settings_id": installed_tool_settings_id(),
                            "temperature": 0.0,
                            "top_p": None,
                            "max_output_tokens": _transformers_tool_worker.MAX_OUTPUT_TOKENS,
                            "seed": None,
                        },
                        "timeout_ms": MAX_TIMEOUT_MS,
                        "limits": LIMITS.model_dump(),
                        "retry": {
                            "policy_version": "no-retry",
                            "max_attempts": 1,
                            "retry_on": [],
                        },
                    },
                    "tool_registry": FactorReference.unresolved(
                        "set when the source tool run starts"
                    ).model_dump(),
                    "sop": FactorReference.resolved(
                        case.sop.sop_id, "sha256-" + case.sop_ref.artifact_hash.value
                    ).model_dump(),
                    "digital_twin": FactorReference.resolved(
                        case.query.map_ref.map_id, "sha256-" + case.query.map_ref.value
                    ).model_dump(),
                    "output": OutputKind.REPORT,
                    "validator": FactorReference.unresolved("set when the source tool run starts").model_dump(),
                    "evaluation": FactorReference.unresolved(
                        "check source tool calls"
                    ).model_dump(),
                    "replay": {"origin_policy": "fixed-utc-start", "replay_origin": case.query.as_of},
                },
            }
        )
        (base,) = build_evidence_run_settings(base_plan, catalog)
        seed = catalog.find(case.scenario_id, case.scenario_input_id)
        assert seed is not None
        scenario = generate_variant(seed.base, BASE_REPORTS).instance
        initial = InitialStateDeclarations.model_validate(
            {
                "hypotheses": [],
                "conflicts": [],
                "mandatory_missing_information": [],
                "sop_applicability": [],
                "digital_twin_context_refs": [],
                "current_plan": [],
                "recommendation_verification": None,
                "risk_severity": {"assessment": RISK_UNKNOWN},
                "routing_metadata": {
                    "rule_set": "single_agent",
                    "retrieval_count": 0,
                    "replan_count": 0,
                },
            }
        )
        state = B2ConfigurationSpecific(
            reasoning_input=RUN_INPUT_INCIDENT_STATE,
            agent="b2-single-agent",
            orchestration="single_agent",
            prompt=PROMPT,
            initial_state_declarations=initial,
        )
        for specific in (base.configuration_specific, state):
            configured = build_raw_or_state_config(base, scenario, specific)
            configs.append(
                build_tool_run_config(
                    configured, scenario, resources=resources(case), acceptance=acceptance_policy()
                )
            )
    return SourceToolRunPlan(
        policy_version="source-tool-run-plan", configs=tuple(configs)
    ), catalog
