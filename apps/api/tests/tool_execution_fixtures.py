"""Shared deterministic common-tool configuration fixtures, never quality evidence."""

from test_b1_pilot_runner import CATALOG, PROMPT
from test_common_output3 import policy, raw_setup
from test_inference_port import LIMITS
from test_source_bound_batch_runner import TRACE_LIMITS, configuration

from incident_platform.experiments.output_config_identity import configure_tools_v5
from incident_platform.experiments.output_execution_records import ExperimentConfigV5
from incident_platform.experiments.role_configuration import FrozenTool
from incident_platform.experiments.tool_resources import SingleAgentResources
from incident_platform.inference.model import ToolDeclaration
from incident_platform.scenario.model import ScenarioDefinition
from incident_platform.scenario.variants import generate_variant
from incident_platform.tools.model import ToolLimits
from incident_platform.tracing.model import ToolContract, ToolPolicy


def resources() -> SingleAgentResources:
    env, *_ = raw_setup()
    from incident_platform.experiments.source_tool_profile import SopToolSelector, SourceToolProfile
    return SingleAgentResources(
        source_profile=SourceToolProfile(sop=(SopToolSelector(resource_id="sop-main", sop=env.selection.sop,
            step_ids=env.selection.step_ids),), digital_twin=()),
        source_transition_policy="owned-source-count-refresh-r1",
        response_contract="incident-semantic-payload-r1", response_adapter="semantic-payload-output3-r1",
        prompt=PROMPT.prompt, instructions="Read actual sources; disclose unknown findings.",
        tools=tuple(FrozenTool(
            declaration=ToolDeclaration(name=name, version="1.0.0"),
            input_contract=ToolContract(schema_id="source_tool_selection", schema_version="1.0.0"),
            output_contract=ToolContract(schema_id="source_tool_observation", schema_version="1.0.0"),
            effects="read-only",
        ) for name in ("source.dt.retrieve", "source.sop.evaluate", "source.sop.missing")),
        inference_limits=LIMITS, max_calls=8, max_tools_per_call=1,
        tool_limits=ToolLimits(max_input_chars=100000, max_output_bytes=100000,
                               max_timeout_ms=1000, max_attempts=7),
        tool_policy=ToolPolicy(allowlist_id="common-source-tools", allowlist_version="r1",
                               permission_policy_id="owned-source-selection", permission_policy_version="r1"),
        tool_timeout_ms=1000, trace_limits=TRACE_LIMITS,
    )


def configured(flag: str = "B1") -> tuple[ExperimentConfigV5, ScenarioDefinition]:
    base = configuration(flag)
    seed = CATALOG.find(base.scenario.scenario_id, base.scenario.scenario_version)
    assert seed is not None
    source = generate_variant(seed.base, base.scenario.evidence_variant).instance
    return configure_tools_v5(base, source, resources=resources().model_copy(update={"inference_limits": base.common_factors.inference.limits}), acceptance=policy()), source
