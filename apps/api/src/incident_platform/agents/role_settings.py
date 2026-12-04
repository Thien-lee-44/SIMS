"""Save the role and tool settings used by both five-role workflows."""

from typing import Annotated, Literal, Self

from pydantic import AfterValidator, model_validator

from incident_platform.agents.role_ids import RoleId
from incident_platform.agents.roles import ROLE_SET, RoleDefinition
from incident_platform.agents.state_session import RoleStateSession
from incident_platform.agents.workflow import WorkflowTools
from incident_platform.common.content_hash import hash_bytes
from incident_platform.common.json_bytes import write_stable_json
from incident_platform.contracts.fields import StableId, reject_duplicates
from incident_platform.contracts.text import NonBlankText
from incident_platform.experiments.storage.run_records import FactorReference
from incident_platform.inference.model import PositiveInt, PromptReference, ToolDeclaration
from incident_platform.output.full_model import FullRecord
from incident_platform.tools.checked_state_sources import SourceMaterialPolicy, SourceSelection
from incident_platform.tools.model import ToolLimits
from incident_platform.tracing.model import ToolContract, ToolPolicy, TraceLimits


class SavedRoleDefinition(FullRecord):
    role_id: RoleId
    version: StableId
    prompt: PromptReference
    instructions: NonBlankText
    state_fields: Annotated[tuple[StableId, ...], AfterValidator(reject_duplicates)]
    allowed_tools: Annotated[tuple[ToolDeclaration, ...], AfterValidator(reject_duplicates)]
    allowed_operations: Annotated[tuple[StableId, ...], AfterValidator(reject_duplicates)]


def get_role_settings(role: RoleDefinition) -> SavedRoleDefinition:
    return SavedRoleDefinition(
        role_id=role.role_id, version=role.version, prompt=role.prompt,
        instructions=role.instructions, state_fields=role.state_fields,
        allowed_tools=role.allowed_tools, allowed_operations=role.allowed_operations,
    )


class SavedToolDefinition(FullRecord):
    declaration: ToolDeclaration
    input_contract: ToolContract
    output_contract: ToolContract
    effects: Literal["read-only"]


class RoleResources(FullRecord):
    roles: tuple[SavedRoleDefinition, ...]
    tools: tuple[SavedToolDefinition, ...]
    tool_limits: ToolLimits
    tool_policy: ToolPolicy
    tool_timeout_ms: PositiveInt
    source_material_policy: SourceMaterialPolicy
    trace_limits: TraceLimits

    @model_validator(mode="after")
    def _coverage(self) -> Self:
        if tuple(role.role_id for role in self.roles) != tuple(role.role_id for role in ROLE_SET):
            raise ValueError("exactly the five roles in their declared order are required")
        expected = {tool.key for role in self.roles for tool in role.allowed_tools}
        actual = [tool.declaration.key for tool in self.tools]
        if actual != sorted(expected, key=lambda tool: (tool[0], tool[1] or "")):
            raise ValueError("sorted tool contracts must exactly cover the role allowlists")
        if self.tool_timeout_ms > self.tool_limits.max_timeout_ms:
            raise ValueError("tool timeout exceeds the saved limit")
        return self


def read_role_resources(
    tools: WorkflowTools, session: RoleStateSession, trace_limits: TraceLimits,
) -> RoleResources:
    """Resolve installed definitions without calling handlers or granting permissions."""
    roles = tuple(get_role_settings(role) for role in ROLE_SET)
    wanted = {tool.key for role in roles for tool in role.allowed_tools}
    definitions: list[SavedToolDefinition] = []
    for name, source_kind in sorted(wanted, key=lambda tool: (tool[0], tool[1] or "")):
        declaration = ToolDeclaration(name=name, source_kind=source_kind)
        if declaration == session.source_factory.declaration:
            # The per-call selection changes with State. Its registered contracts do not.
            from incident_platform.state.binding import bind_incident_state

            selected = SourceSelection(
                schema_id="state_source_selection",
                state=bind_incident_state(session.current_state), evaluations=(), contexts=(),
            )
            definition = session.source_factory.definition(session.current_state, selected)
        else:
            resolved = tools.registry.resolve(declaration)
            if resolved is None:
                raise ValueError("a role's installed tool definition is missing")
            definition = resolved
        definitions.append(SavedToolDefinition(
            declaration=definition.declaration, input_contract=definition.input_contract,
            output_contract=definition.output_contract, effects=definition.effects,
        ))
    return RoleResources(
        roles=roles, tools=tuple(definitions), tool_limits=tools.limits,
        tool_policy=tools.policy, tool_timeout_ms=tools.timeout_ms,
        source_material_policy=session.source_factory.policy, trace_limits=trace_limits,
    )


def role_tool_registry_factor(resources: RoleResources) -> FactorReference:
    checked = RoleResources.model_validate(resources)
    content = [tool.model_dump(mode="json") for tool in checked.tools]
    return FactorReference.resolved(
        "role-read-only-tools", "sha256-" + hash_bytes(write_stable_json(content)),
    )
