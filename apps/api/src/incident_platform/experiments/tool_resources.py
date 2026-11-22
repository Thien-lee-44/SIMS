"""One effective resource set shared by raw-B1 and State-B2 (ADR 0026)."""

from hashlib import sha256
from typing import Literal, Self

import rfc8785
from pydantic import model_validator

from incident_platform.contracts.text import NonBlankText
from incident_platform.experiments.records import FactorReference
from incident_platform.experiments.role_configuration import FrozenTool
from incident_platform.experiments.source_tool_profile import SourceToolProfile
from incident_platform.inference.model import InferenceLimits, PositiveInt, PromptReference
from incident_platform.output.full_model import FullRecord
from incident_platform.tools.executor import ToolRegistry
from incident_platform.tools.model import ToolLimits
from incident_platform.tracing.model import ToolPolicy, TraceLimits


class CommonExecutionResources(FullRecord):
    source_profile: SourceToolProfile
    source_transition_policy: Literal["owned-source-count-refresh-r1"]
    response_contract: Literal["incident-semantic-payload-r1"]
    response_adapter: Literal["semantic-payload-output3-r1"]
    tools: tuple[FrozenTool, ...]
    inference_limits: InferenceLimits
    max_calls: PositiveInt
    max_tools_per_call: PositiveInt
    tool_limits: ToolLimits
    tool_policy: ToolPolicy
    tool_timeout_ms: PositiveInt
    trace_limits: TraceLimits

    @model_validator(mode="after")
    def _bounds(self) -> Self:
        # One observation per call makes each B2 command's original State basis
        # explicit; a second source operation requires a new current-basis call.
        if self.max_tools_per_call != 1:
            raise ValueError("common source updates require one selected tool per call")
        names = tuple(tool.declaration.name for tool in self.tools)
        if names != tuple(sorted(set(names))):
            raise ValueError("tool contracts must have distinct sorted names")
        if self.tool_timeout_ms > self.tool_limits.max_timeout_ms:
            raise ValueError("tool timeout exceeds its frozen limit")
        return self

    def verify_registry(self, registry: ToolRegistry) -> None:
        for expected in self.tools:
            actual = registry.resolve(expected.declaration)
            if actual is None or FrozenTool(
                declaration=actual.declaration, input_contract=actual.input_contract,
                output_contract=actual.output_contract, effects=actual.effects,
            ) != expected:
                raise ValueError("installed tools differ from frozen contracts")


class SingleAgentResources(CommonExecutionResources):
    prompt: PromptReference
    instructions: NonBlankText


def single_agent_tool_factor(resources: CommonExecutionResources) -> FactorReference:
    checked = CommonExecutionResources.model_validate(
        resources.model_dump(mode="json", exclude={"prompt", "instructions"})
    )
    return FactorReference.resolved(
        "common-read-only-tools",
        "sha256-" + sha256(rfc8785.dumps([
            tool.model_dump(mode="json") for tool in checked.tools
        ])).hexdigest(),
    )
