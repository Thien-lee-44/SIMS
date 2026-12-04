"""Build run settings for tests with a model double."""

from copy import deepcopy
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import rfc8785
from batch_cases import selected_config
from pydantic import BaseModel

from incident_platform.agents.role_settings import SavedToolDefinition
from incident_platform.agents.router import (
    PICK_NEXT_STEP_FROM_STATE,
    STATE_FACT_RULES,
    AdaptivePolicy,
)
from incident_platform.agents.workflow import (
    RUN_ROLES_IN_FIXED_ORDER,
    FixedWorkflowPolicy,
)
from incident_platform.contracts.baselines import B2
from incident_platform.experiments.inputs.build_plan import (
    COMPARISON_TEMPLATE,
    ObservedCampaignTemplate,
    ObservedRepetition,
    build_observed_plans,
)
from incident_platform.experiments.inputs.digital_twin_conditions import DIGITAL_TWIN_ON
from incident_platform.experiments.inputs.settings import (
    CampaignFactors,
    ObservedNativePlan,
)
from incident_platform.experiments.inputs.transport_settings import (
    ObservedResponsesTransport,
)
from incident_platform.experiments.runs.model_calls import ObservedCallResources
from incident_platform.experiments.sources.case_sources import load_case_sources
from incident_platform.experiments.sources.source_reads import build_case_read_settings
from incident_platform.experiments.storage.run_records import FactorReference
from incident_platform.inference.model import ModelIdentity, PromptReference, RunContext
from incident_platform.inference.openai_responses import ResponsesHTTPLimits
from incident_platform.output.check_source_claims import (
    ObservedVerifierProfile,
    observed_verifier_identity,
)
from incident_platform.output.source_output_settings import (
    ObservedAcceptancePolicy,
    observed_policy_version,
)
from incident_platform.tools.source_contracts import (
    CASE_SOURCE_TOOL_DECLARATIONS,
    case_source_tool_definition,
)

ROOT = Path(__file__).resolve().parents[2]


async def _no_dispatch(context: RunContext, arguments: BaseModel) -> object:
    raise AssertionError("Test data setup must not dispatch source tools.")


def observed_template(*, model_timeout_ms: int | None = None) -> ObservedCampaignTemplate:
    old, _ = selected_config(B2)
    common = old.common_factors
    inference = common.inference
    if model_timeout_ms is not None:
        limits = inference.limits.model_copy(update={
            "max_timeout_ms": max(inference.limits.max_timeout_ms, model_timeout_ms),
        })
        inference = inference.model_copy(update={"timeout_ms": model_timeout_ms, "limits": limits})
    binding = load_case_sources(ROOT, "smoke-in-corridor-complete-evidence", DIGITAL_TWIN_ON)
    model = ModelIdentity(provider="openai", model_id="synthetic-observed-test-model",
                          revision=None, revision_status="provider_managed")
    verifier = ObservedVerifierProfile(schema_id="observed_verifier_profile",
        implementation="check-source-claims", model=model, settings=common.verifier.settings, limits=inference.limits,
        timeout_ms=inference.timeout_ms)
    acceptance = ObservedAcceptancePolicy(schema_id="source_checked_output_policy",
        policy=common.acceptance.policy, assessor=observed_verifier_identity(verifier),
        assessor_timeout_ms=common.acceptance.assessor_timeout_ms,
        handoff_decision_requested=common.acceptance.handoff_decision_requested)
    definitions = tuple(case_source_tool_definition(tool.name, _no_dispatch) for tool in CASE_SOURCE_TOOL_DECLARATIONS)
    tools = tuple(sorted((SavedToolDefinition(declaration=value.declaration, input_contract=value.input_contract,
        output_contract=value.output_contract, effects=value.effects) for value in definitions), key=lambda item: item.declaration.name))
    resources = ObservedCallResources(model=model, settings=verifier.settings, limits=inference.limits,
        timeout_ms=inference.timeout_ms, max_calls=common.resources.max_calls,
        source_profile=build_case_read_settings(binding), tools=tools, tool_limits=common.resources.tool_limits,
        tool_policy=common.resources.tool_policy, tool_timeout_ms=common.resources.tool_timeout_ms)
    document = common.model_dump(mode="json")
    document.update(model=model.model_dump(mode="json"), inference=inference.model_dump(mode="json"),
        resources=resources.model_dump(mode="json"),
        acceptance=acceptance.model_dump(mode="json"), verifier=verifier.model_dump(mode="json"),
        trace_limits=common.resources.trace_limits.model_dump(mode="json"),
        source_profile_sha256=binding.source_profile_sha256,
        source_read_policy="case-source-reads",
        transport=ObservedResponsesTransport(kind="openai_responses", endpoint_url="https://api.openai.com/v1/responses",
            limits=ResponsesHTTPLimits(max_request_bytes=common.inference.limits.max_input_chars + 100000,
                                      max_response_bytes=common.inference.limits.max_output_chars + 100000)).model_dump(mode="json"),
        output="output_with_source_findings",
        validator=FactorReference.resolved("observed-output-acceptance", observed_policy_version(acceptance)).model_dump(mode="json"),
        tool_registry=FactorReference.resolved("observed-read-only-tools", "sha256-" + sha256(
            rfc8785.dumps([item.model_dump(mode="json") for item in tools])).hexdigest()).model_dump(mode="json"))
    role_limits = {"max_rounds_per_role": 2, "max_tool_rounds": 1, "max_proposals_per_response": 4}
    return ObservedCampaignTemplate(schema_id=COMPARISON_TEMPLATE,
        suite_id="sample-source-check", dt_on_batch_id="synthetic-on", dt_off_batch_id="synthetic-off",
        common_factors=CampaignFactors.model_validate(document),
        single_agent_prompt=PromptReference(prompt_id="single_agent_test", instruction_set="check_case"),
        single_agent_instructions="Read the selected sources and keep unresolved facts open.",
        initial_state_declarations=old.configuration_specific.initial_state_declarations,
        planning_instruction_set="check_sources",
        fixed_policy=FixedWorkflowPolicy(policy_id=RUN_ROLES_IN_FIXED_ORDER,
            failure_policy="stop_on_failure", **role_limits),
        adaptive_policy=AdaptivePolicy(policy_id=PICK_NEXT_STEP_FROM_STATE,
            fact_rules=STATE_FACT_RULES, unknown_policy="handoff_proposal",
            max_retrievals=acceptance.policy.max_retrievals, max_replans=acceptance.policy.max_replans,
            max_agent_calls=resources.max_calls, max_steps=10, **role_limits),
        repetitions=(ObservedRepetition(repetition_index=1, randomness=old.randomness),))


@lru_cache(maxsize=1)
def _observed_plan_pair() -> tuple[ObservedNativePlan, ObservedNativePlan]:
    return build_observed_plans(ROOT, observed_template())


def observed_plan_pair() -> tuple[ObservedNativePlan, ObservedNativePlan]:
    # Build the case list once. Each test receives a separate copy so a
    # tampering case cannot change another test's independently supplied plan.
    return deepcopy(_observed_plan_pair())
