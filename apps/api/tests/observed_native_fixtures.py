"""Explicit synthetic frozen native8 factors; never provider or quality evidence."""

from copy import deepcopy
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import rfc8785
from pydantic import BaseModel
from test_neutral_benchmark import selected_config

from incident_platform.agents.router import AdaptivePolicy
from incident_platform.agents.workflow import FixedWorkflowPolicy
from incident_platform.experiments.dev30_source_binding import bind_dev30_sources
from incident_platform.experiments.dev30_source_observations import dev30_source_profile
from incident_platform.experiments.observed_call_integration import ObservedCallResources
from incident_platform.experiments.observed_native_plan import (
    ObservedCampaignTemplate,
    ObservedRepetition,
    build_observed_plans,
)
from incident_platform.experiments.observed_native_records import (
    ObservedCommonFactorsV8,
    ObservedNativePlan,
)
from incident_platform.experiments.observed_transport import ObservedResponsesTransport
from incident_platform.experiments.records import FactorReference
from incident_platform.experiments.role_configuration import FrozenTool
from incident_platform.experiments.source_tool_model import (
    SOURCE_TOOL_DECLARATIONS_V2,
    source_tool_definition_v2,
)
from incident_platform.inference.model import ModelIdentity, PromptReference, RunContext
from incident_platform.inference.openai_responses import ResponsesHTTPLimits
from incident_platform.output.observed_context import (
    ObservedAcceptancePolicy,
    observed_policy_version,
)
from incident_platform.output.observed_verifier import (
    ObservedVerifierProfile,
    observed_verifier_identity,
)

ROOT = Path(__file__).resolve().parents[3]


async def _no_dispatch(context: RunContext, arguments: BaseModel) -> object:
    raise AssertionError("schema fixture cannot dispatch source tools")


def observed_template() -> ObservedCampaignTemplate:
    old, _ = selected_config("B2")
    common = old.common_factors
    binding = bind_dev30_sources(ROOT, "fire-corridor-smoke-01.clean", "on")
    model = ModelIdentity(provider="openai", model_id="synthetic-observed-test-model",
                          revision=None, revision_status="provider_managed")
    verifier = ObservedVerifierProfile(schema_id="observed_verifier_profile", schema_version="1.0.0",
        implementation="observed-common-verifier-r1", transport_version="shared-observed-projections-r1",
        model=model, settings=common.verifier.settings, limits=common.inference.limits,
        timeout_ms=common.inference.timeout_ms)
    acceptance = ObservedAcceptancePolicy(schema_id="acceptance_policy_bundle", schema_version="3.0.0",
        validator_version="observed-output-validator-r1", output_schema_version="4.0.0",
        policy=common.acceptance.policy, assessor=observed_verifier_identity(verifier),
        assessor_timeout_ms=common.acceptance.assessor_timeout_ms,
        handoff_decision_requested=common.acceptance.handoff_decision_requested)
    definitions = tuple(source_tool_definition_v2(tool.name, _no_dispatch) for tool in SOURCE_TOOL_DECLARATIONS_V2)
    tools = tuple(sorted((FrozenTool(declaration=value.declaration, input_contract=value.input_contract,
        output_contract=value.output_contract, effects=value.effects) for value in definitions), key=lambda item: item.declaration.name))
    resources = ObservedCallResources(model=model, settings=verifier.settings, limits=common.inference.limits,
        timeout_ms=common.inference.timeout_ms, max_calls=common.resources.max_calls,
        source_profile=dev30_source_profile(binding), tools=tools, tool_limits=common.resources.tool_limits,
        tool_policy=common.resources.tool_policy, tool_timeout_ms=common.resources.tool_timeout_ms)
    document = common.model_dump(mode="json")
    document.update(model=model.model_dump(mode="json"), resources=resources.model_dump(mode="json"),
        acceptance=acceptance.model_dump(mode="json"), verifier=verifier.model_dump(mode="json"),
        trace_limits=common.resources.trace_limits.model_dump(mode="json"),
        projection_version="shared-observed-projections-r1", source_profile_sha256=binding.source_profile_sha256,
        source_read_policy="dev30-owned-observation-only-r1",
        transport=ObservedResponsesTransport(kind="openai_responses", endpoint_url="https://api.openai.com/v1/responses",
            limits=ResponsesHTTPLimits(max_request_bytes=common.inference.limits.max_input_chars + 100000,
                                      max_response_bytes=common.inference.limits.max_output_chars + 100000)).model_dump(mode="json"),
        output=FactorReference.resolved("structured_output", "4.0.0").model_dump(mode="json"),
        validator=FactorReference.resolved("observed-output-acceptance", observed_policy_version(acceptance)).model_dump(mode="json"),
        tool_registry=FactorReference.resolved("observed-read-only-tools", "sha256-" + sha256(
            rfc8785.dumps([item.model_dump(mode="json") for item in tools])).hexdigest()).model_dump(mode="json"))
    role_bounds = {"max_rounds_per_role": 2, "max_tool_rounds": 1, "max_proposals_per_response": 4}
    return ObservedCampaignTemplate(schema_id="observed_campaign_template", schema_version="1.0.0",
        suite_id="synthetic-dev30", dt_on_batch_id="synthetic-on", dt_off_batch_id="synthetic-off",
        common_factors=ObservedCommonFactorsV8.model_validate(document),
        single_agent_prompt=PromptReference(prompt_id="synthetic-single-agent", prompt_version="r1"),
        single_agent_instructions="Read actual sources and preserve uncertainty; this is an offline fixture.",
        initial_state_declarations=old.configuration_specific.initial_state_declarations,
        role_profile_version="observed-output4-roles-r1",
        fixed_policy=FixedWorkflowPolicy(policy_id="b3-fixed-five-role", policy_version="fixed-workflow-r1",
            failure_policy="stop_on_failure", **role_bounds),
        adaptive_policy=AdaptivePolicy(policy_id="b4-experimental-state-router", policy_version="report-3.7-trial-r1",
            derivation_id="state1-inspection", derivation_version="state1-inspection-r1", unknown_policy="handoff_proposal",
            max_retrievals=acceptance.policy.max_retrievals, max_replans=acceptance.policy.max_replans,
            max_agent_calls=resources.max_calls, max_steps=10, **role_bounds),
        repetitions=(ObservedRepetition(repetition_index=1, randomness=old.randomness),))


@lru_cache(maxsize=1)
def _observed_plan_pair() -> tuple[ObservedNativePlan, ObservedNativePlan]:
    return build_observed_plans(ROOT, observed_template())


def observed_plan_pair() -> tuple[ObservedNativePlan, ObservedNativePlan]:
    # The complete matrix is frozen once; tests receive detached copies so a
    # tampering case cannot change another test's independently supplied plan.
    return deepcopy(_observed_plan_pair())
