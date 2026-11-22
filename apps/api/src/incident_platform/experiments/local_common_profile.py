"""Frozen engineering-only common-tool matrix. Constructing it authorizes no calls."""

from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path

from pydantic import BaseModel

from incident_platform.contracts.artifact_references import ArtifactHash, SopSourceRef
from incident_platform.digital_twin.canonical import hash_dt_snapshot
from incident_platform.digital_twin.loader import load_dt_snapshot_json
from incident_platform.digital_twin.query_model import GraphQuery
from incident_platform.experiments.common_plan import FrozenCommonPlan
from incident_platform.experiments.output_config_identity import configure_tools_v5
from incident_platform.experiments.paired_identities import configure_input_v3
from incident_platform.experiments.paired_records import (
    B2ConfigurationSpecific,
    InitialStateDeclarations,
)
from incident_platform.experiments.pilot_batch import PilotBatchPlanV2, plan_configs_v2
from incident_platform.experiments.records import FactorReference
from incident_platform.experiments.role_configuration import FrozenTool
from incident_platform.experiments.source_tool_model import source_tool_definition
from incident_platform.experiments.source_tool_profile import (
    DtToolSelector,
    SopToolSelector,
    SourceToolProfile,
)
from incident_platform.experiments.tool_resources import SingleAgentResources
from incident_platform.inference.local_tool_identity import (
    native_rendering_identity,
    native_settings_version,
)
from incident_platform.inference.local_tool_transformers import (
    MAX_INPUT_CHARS,
    MAX_OUTPUT_TOKENS,
    MAX_TIMEOUT_MS,
    MODEL,
)
from incident_platform.inference.model import (
    InferenceLimits,
    PromptReference,
    RunContext,
    ToolDeclaration,
)
from incident_platform.output.common_acceptance import CommonAcceptanceBinding
from incident_platform.output.common_context import CommonAcceptancePolicy
from incident_platform.output.common_validator import CommonSources, CommonVerificationClaim
from incident_platform.output.full_validator import OutputValidationPolicy
from incident_platform.output.policy import AssessorIdentity
from incident_platform.scenario.catalog import (
    ValidatedCatalog,
    load_seed_catalog,
    select_catalog_release,
)
from incident_platform.scenario.variants import generate_variant
from incident_platform.sop.canonical import hash_sop_definition
from incident_platform.sop.loader import load_sop_definition_json
from incident_platform.sop.model import SopDefinition
from incident_platform.tools.executor import ToolRegistry
from incident_platform.tools.model import ToolLimits
from incident_platform.tracing.model import ToolContract, ToolPolicy, TraceLimits

PROFILE_ID = "local-common-tools-smoke-r1"
ORIGIN = "2026-10-25T00:00:00.000000Z"
PROMPT = PromptReference(prompt_id="local-common-tools-engineering", prompt_version="r1")
INSTRUCTIONS = (
    "Inspect only the supplied incident evidence and available source resources. "
    "This is synthetic engineering research, not authority for physical action. "
    "You may request one registered source tool per response using its native tool syntax. "
    "Source resource identifiers are sop-main and dt-location. Use no more than two source calls. "
    "When ready, return exactly one JSON object matching semantic_response_contract, without "
    "Markdown. State every genuinely unresolved finding; never invent source facts, permissions "
    "or identifiers. The same instructions apply to raw evidence and canonical State."
)
LIMITS = InferenceLimits(
    max_input_chars=MAX_INPUT_CHARS,
    max_tools=3,
    max_output_chars=65536,
    max_tool_requests=1,
    max_timeout_ms=MAX_TIMEOUT_MS,
)
DECLARATIONS = tuple(
    ToolDeclaration(name=n, version="1.0.0")
    for n in ("source.dt.retrieve", "source.sop.evaluate", "source.sop.missing")
)


async def _schema_only(context: RunContext, arguments: BaseModel) -> object:
    raise RuntimeError("transport schema registry has no execution authority")


def transport_registry() -> ToolRegistry:
    return ToolRegistry(source_tool_definition(d.name, _schema_only) for d in DECLARATIONS)


def profile_settings_version() -> str:
    return native_settings_version(native_rendering_identity(transport_registry(), DECLARATIONS))


SOURCE_SHA256 = {
    "sops/synthetic-dev/fire-smoke/r1.json": "7850cc90d008fb1b77a22b3b9a97b084410329b7b317c10ba1217a6598471357",
    "sops/synthetic-dev/equipment-utility/r1.json": "ce96e5eaaa5f019ffe000324093439d0afb9b9db58cd42679da6c41269ed7da9",
    "digital_twin/seed/dev-campus/r1.json": "a7c1d1db03db1da33574b55d6bc98ba1612a1be3d7f0d8c884914a9e3314155c",
    "scenarios/fire/fire-smoke-room-01/r2.json": "cb5afc160b0b51a9b453067d7e29af698ac39a2405d71aefa7bd3bb9b8b8682c",
    "scenarios/equipment/equipment-ahu-fan-fault-01/r2.json": "76d35f3a1bb61f2c13c0712a5dca7c54229e340f240b7b5b028bd5741d6acf38",
}
CASES = (
    ("fire-smoke-room-01", "fire-smoke", "sd-201"),
    ("equipment-ahu-fan-fault-01", "equipment-utility", "ahu-3-controller"),
)


class EngineeringUncertaintyAssessor:
    """No semantic-quality judgment and no model/network call, including offline replay."""

    async def assess(self, claims: tuple[CommonVerificationClaim, ...]) -> object:
        return [
            {
                "claim_id": c.claim_id,
                "status": "uncertain",
                "reason": "Engineering transport profile does not assess semantic correctness.",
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
        schema_id="acceptance_policy_bundle",
        schema_version="2.0.0",
        validator_version="common-output-validator-r2",
        output_schema_version="3.0.0",
        policy=OutputValidationPolicy(
            policy_id=PROFILE_ID,
            policy_version="r1",
            max_retrievals=2,
            max_replans=0,
            max_agent_calls=3,
            max_raw_output_chars=65536,
        ),
        assessor=AssessorIdentity(
            kind="in_process",
            implementation_id="engineering-always-uncertain",
            implementation_version="r1",
            settings={"model_calls": 0, "semantic_quality": "not_assessed"},
        ),
        assessor_timeout_ms=1000,
        handoff_decision_requested="Review the synthetic incident observations.",
    )


def acceptance_binding() -> CommonAcceptanceBinding:
    policy = acceptance_policy()
    return CommonAcceptanceBinding(
        policy, policy.assessor, EngineeringUncertaintyAssessor(), CommonSources()
    )


@dataclass(frozen=True)
class CaseSources:
    scenario_id: str
    sop_bytes: bytes
    sop: SopDefinition
    sop_ref: SopSourceRef
    query: GraphQuery


def installed_sources(root: Path) -> tuple[CaseSources, ...]:
    originals = {path: (root / path).read_bytes() for path in SOURCE_SHA256}
    if any(
        sha256(originals[path]).hexdigest() != expected for path, expected in SOURCE_SHA256.items()
    ):
        raise ValueError("original local engineering source bytes differ")
    snapshot = load_dt_snapshot_json(originals["digital_twin/seed/dev-campus/r1.json"])
    identity = {
        "dt_snapshot_id": snapshot.dt_snapshot_id,
        "dt_snapshot_version": snapshot.dt_snapshot_version,
        **asdict(hash_dt_snapshot(snapshot)),
    }
    cases = []
    for scenario, family, target in CASES:
        raw = originals[f"sops/synthetic-dev/{family}/r1.json"]
        sop = load_sop_definition_json(raw)
        reference = SopSourceRef(
            schema_id="sop_definition",
            schema_version="1.0.0",
            sop_id=sop.sop_id,
            sop_data_version=sop.sop_data_version,
            artifact_hash=ArtifactHash.model_validate(asdict(hash_sop_definition(sop))),
        )
        query = GraphQuery.model_validate(
            {
                "query_id": "local-" + family + "-location",
                "snapshot": identity,
                "kind": "location",
                "target_entity_id": target,
                "relation_types": ["contains", "located_in"],
                "selected_attribute_ids": [],
                "max_depth": 4,
                "max_nodes": 100,
                "as_of": ORIGIN,
                "freshness_policy": {
                    "policy_id": PROFILE_ID,
                    "policy_version": "r1",
                    "max_age_ms": 0,
                },
            }
        )
        cases.append(CaseSources(scenario, raw, sop, reference, query))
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
        source_transition_policy="owned-source-count-refresh-r1",
        response_contract="incident-semantic-payload-r1",
        response_adapter="semantic-payload-output3-r1",
        prompt=PROMPT,
        instructions=INSTRUCTIONS,
        tools=tuple(
            FrozenTool(
                declaration=d,
                input_contract=ToolContract(
                    schema_id="source_tool_selection", schema_version="1.0.0"
                ),
                output_contract=ToolContract(
                    schema_id="source_tool_observation", schema_version="1.0.0"
                ),
                effects="read-only",
            )
            for d in DECLARATIONS
        ),
        inference_limits=LIMITS,
        max_calls=3,
        max_tools_per_call=1,
        tool_limits=ToolLimits(
            max_input_chars=4096, max_output_bytes=262144, max_timeout_ms=5000, max_attempts=2
        ),
        tool_policy=ToolPolicy(
            allowlist_id=PROFILE_ID,
            allowlist_version="r1",
            permission_policy_id="local-engineering-owned-read",
            permission_policy_version="r1",
        ),
        tool_timeout_ms=5000,
        trace_limits=TraceLimits(
            max_actions=100,
            max_events=200,
            max_total_bytes=16777216,
            max_event_bytes=524288,
            max_diagnostics_per_action=16,
            max_source_links_per_action=32,
            max_parent_depth=8,
        ),
    )


def frozen_plan(root: Path, batch_id: str) -> tuple[FrozenCommonPlan, ValidatedCatalog]:
    cases = installed_sources(root)
    catalog = select_catalog_release(
        load_seed_catalog(root / "scenarios"), tuple((c.scenario_id, "r2") for c in cases)
    )
    configs = []
    for case in cases:
        base_plan = PilotBatchPlanV2.model_validate(
            {
                "suite_id": PROFILE_ID,
                "batch_id": batch_id,
                "instances": [
                    {
                        "scenario_id": case.scenario_id,
                        "scenario_version": "r2",
                        "evidence_variant": "clean",
                    }
                ],
                "repetitions": 1,
                "seeds": [None],
                "seed_policy": "local-greedy-no-seed-r1",
                "declared_seed_support": "unsupported",
                "prompt": PROMPT.model_dump(),
                "common_factors": {
                    "model": MODEL.model_dump(),
                    "inference": {
                        "settings": {
                            "settings_version": profile_settings_version(),
                            "temperature": 0.0,
                            "top_p": None,
                            "max_output_tokens": MAX_OUTPUT_TOKENS,
                            "seed": None,
                        },
                        "timeout_ms": MAX_TIMEOUT_MS,
                        "limits": LIMITS.model_dump(),
                        "retry": {
                            "policy_version": "local-no-retry-r1",
                            "max_attempts": 1,
                            "retry_on": [],
                        },
                    },
                    "tool_registry": FactorReference.unresolved(
                        "constructed by config5"
                    ).model_dump(),
                    "sop": FactorReference.resolved(
                        case.sop.sop_id, "sha256-" + case.sop_ref.artifact_hash.value
                    ).model_dump(),
                    "digital_twin": FactorReference.resolved(
                        case.query.snapshot.dt_snapshot_id, "sha256-" + case.query.snapshot.value
                    ).model_dump(),
                    "output": FactorReference.resolved("structured_output", "1.0.0").model_dump(),
                    "validator": FactorReference.unresolved("constructed by config5").model_dump(),
                    "evaluation": FactorReference.unresolved(
                        "engineering-only; quality not assessed"
                    ).model_dump(),
                    "replay": {"origin_policy": "fixed-utc-r1", "replay_origin": ORIGIN},
                },
            }
        )
        (base,) = plan_configs_v2(base_plan, catalog)
        seed = catalog.find(case.scenario_id, "r2")
        assert seed is not None
        scenario = generate_variant(seed.base, "clean").instance
        initial = InitialStateDeclarations.model_validate(
            {
                "hypotheses": [],
                "conflicts": [],
                "mandatory_missing_information": [],
                "sop_applicability": [],
                "digital_twin_context_refs": [],
                "current_plan": [],
                "recommendation_verification": None,
                "risk_severity": {"assessment": "unknown"},
                "routing_metadata": {
                    "rules_version": PROFILE_ID,
                    "retrieval_count": 0,
                    "replan_count": 0,
                },
            }
        )
        state = B2ConfigurationSpecific(
            reasoning_input="canonical_incident_state",
            projection_version="b2-current-state-evidence-r1",
            agent="b2-single-agent",
            orchestration="single_agent",
            prompt=PROMPT,
            initial_state_declarations=initial,
        )
        for specific in (base.configuration_specific, state):
            configured = configure_input_v3(base, scenario, specific)
            configs.append(
                configure_tools_v5(
                    configured, scenario, resources=resources(case), acceptance=acceptance_policy()
                )
            )
    return FrozenCommonPlan(
        policy_version="common-output3-matrix-r1", configs=tuple(configs)
    ), catalog
