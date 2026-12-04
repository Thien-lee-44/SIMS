"""Set up the tools and fixed settings for tests."""

from test_batch_runs_with_sources import TRACE_LIMITS, configuration
from test_inference_port import LIMITS
from test_raw_evidence_runs import CATALOG, PROMPT
from test_shared_output_acceptance import policy, raw_setup

from incident_platform.agents.role_settings import SavedToolDefinition
from incident_platform.contracts.baselines import B1
from incident_platform.contracts.incident_reply import (
    ADD_INCIDENT_DETAILS_TO_REPLY,
    INCIDENT_ANSWER_FIELDS,
)
from incident_platform.contracts.source_operations import (
    DIGITAL_TWIN_SOURCE_TOOL,
    SOP_CHECK_TOOL,
    SOP_MISSING_FACTS_TOOL,
)
from incident_platform.experiments.inputs.tool_execution_settings import SingleAgentResources
from incident_platform.experiments.inputs.tool_run_hashes import build_tool_run_config
from incident_platform.experiments.storage.output_run_records import SourceToolRunSettings
from incident_platform.inference.model import SourceToolKind, ToolDeclaration
from incident_platform.scenario.model import ScenarioDefinition
from incident_platform.scenario.variants import generate_variant
from incident_platform.tools.model import ToolLimits
from incident_platform.tools.source_contracts import SourceToolDataKind
from incident_platform.tracing.model import ToolContract, ToolPolicy


def resources() -> SingleAgentResources:
    env, *_ = raw_setup()
    from incident_platform.tools.source_settings import SopToolSelector, SourceToolProfile
    return SingleAgentResources(
        source_profile=SourceToolProfile(sop=(SopToolSelector(resource_id="sop-main", sop=env.selection.sop,
            step_ids=env.selection.step_ids),), digital_twin=()),
        source_transition_policy="refresh-source-check-counts",
        response_contract=INCIDENT_ANSWER_FIELDS, response_adapter=ADD_INCIDENT_DETAILS_TO_REPLY,
        prompt=PROMPT.prompt, instructions="Read actual sources; disclose unknown findings.",
        tools=tuple(SavedToolDefinition(
            declaration=ToolDeclaration(name=name, source_kind=SourceToolKind.INCIDENT),
            input_contract=ToolContract(schema_id=SourceToolDataKind.REQUEST),
            output_contract=ToolContract(schema_id=SourceToolDataKind.READ),
            effects="read-only",
        ) for name in (DIGITAL_TWIN_SOURCE_TOOL, SOP_CHECK_TOOL, SOP_MISSING_FACTS_TOOL)),
        inference_limits=LIMITS, max_calls=8, max_tools_per_call=1,
        tool_limits=ToolLimits(max_input_chars=100000, max_output_bytes=100000,
                               max_timeout_ms=1000, max_attempts=7),
        tool_policy=ToolPolicy(allowlist_id="common-source-tools", allowlist_version="registered-source-tools",
                               permission_policy_id="allowed-source-reads", permission_policy_version="source-read-rules"),
        tool_timeout_ms=1000, trace_limits=TRACE_LIMITS,
    )


def configured(flag: str = B1) -> tuple[SourceToolRunSettings, ScenarioDefinition]:
    base = configuration(flag)
    seed = CATALOG.find(base.scenario.scenario_id, base.scenario.scenario_input_id)
    assert seed is not None
    source = generate_variant(seed.base, base.scenario.evidence_variant).instance
    return build_tool_run_config(base, source, resources=resources().model_copy(update={"inference_limits": base.common_factors.inference.limits}), acceptance=policy()), source
