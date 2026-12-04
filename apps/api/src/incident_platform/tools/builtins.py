"""Read-only SOP and graph tools composed with independent application sources/policy."""

from dataclasses import asdict, dataclass
from typing import Protocol

from pydantic import BaseModel

from incident_platform.contracts.artifact_references import ArtifactHash, SopSourceRef
from incident_platform.digital_twin.map_io import load_dt_map_json
from incident_platform.digital_twin.query import GraphScopeProvider, select_graph
from incident_platform.digital_twin.query_model import (
    GraphQuery,
    GraphScope,
    GraphSelection,
    MapIdentity,
)
from incident_platform.inference.model import RunContext, ToolDeclaration
from incident_platform.sop.definition_hash import hash_sop_definition
from incident_platform.sop.definition_io import load_sop_definition_json
from incident_platform.sop.definition_model import SopDefinition
from incident_platform.tools.executor import ToolRegistry
from incident_platform.tools.model import ToolAccessDenied, ToolDefinition
from incident_platform.tracing.model import ToolContract


class ReadOnlySources(Protocol):
    async def sop_json(self, context: RunContext, reference: SopSourceRef) -> bytes | None: ...

    async def map_json(
        self, context: RunContext, identity: MapIdentity
    ) -> bytes | None: ...


class ReadOnlyGraphPolicy(Protocol):
    async def scope_for(self, context: RunContext, query: GraphQuery) -> GraphScope | None: ...


@dataclass(frozen=True, slots=True)
class _SelectedScope(GraphScopeProvider):
    scope: GraphScope

    def scope_for(self, query: GraphQuery) -> GraphScope | None:
        return self.scope if self.scope.allowed_query == query else None


def read_only_registry(
    *,
    sources: ReadOnlySources,
    graph_policy: ReadOnlyGraphPolicy,
) -> ToolRegistry:
    """No State, actuation, filesystem, URL, or arbitrary tool dispatch capability.

    GraphSelection remains scoped computation, not a verified dt_context or a
    permission receipt. Applications separately save and check again trusted context.
    """

    async def read_sop(context: RunContext, arguments: BaseModel) -> SopDefinition:
        reference = SopSourceRef.model_validate(arguments)
        raw = await sources.sop_json(context, reference)
        if not isinstance(raw, bytes):
            raise TypeError("registered SOP is unavailable")
        source = load_sop_definition_json(raw)
        if (source.sop_id, source.step_set) != (
            reference.sop_id,
            reference.step_set,
        ) or ArtifactHash(**asdict(hash_sop_definition(source))) != reference.artifact_hash:
            raise ValueError("registered SOP identity mismatch")
        return source

    async def read_graph(context: RunContext, arguments: BaseModel) -> GraphSelection:
        query = GraphQuery.model_validate(arguments)
        scope = await graph_policy.scope_for(context, query)
        if scope is None:
            raise ToolAccessDenied()
        scope = GraphScope.model_validate(scope)
        if scope.allowed_query != query:
            raise ToolAccessDenied()
        raw = await sources.map_json(context, query.map_ref)
        if not isinstance(raw, bytes):
            raise TypeError("The registered map is unavailable.")
        return select_graph(
            load_dt_map_json(raw),
            query,
            scope_provider=_SelectedScope(scope),
        )

    return ToolRegistry(
        (
            ToolDefinition(
                ToolDeclaration(name="sop.read"),
                ToolContract(schema_id="sop_source_ref"),
                ToolContract(schema_id="sop_definition"),
                SopSourceRef,
                SopDefinition,
                read_sop,
            ),
            ToolDefinition(
                ToolDeclaration(name="dt.graph.read"),
                ToolContract(schema_id="dt_graph_query"),
                ToolContract(schema_id="dt_graph_selection"),
                GraphQuery,
                GraphSelection,
                read_graph,
            ),
        )
    )
