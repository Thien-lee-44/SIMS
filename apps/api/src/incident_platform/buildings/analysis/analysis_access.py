"""Limit Digital Twin reads to the installed building and selected report."""

from incident_platform.common.content_hash import hash_bytes
from incident_platform.common.json_bytes import write_model_json
from incident_platform.digital_twin.context import hash_access_scope
from incident_platform.digital_twin.context_model import (
    AccessScopeHashInput,
    ContextQuery,
    PermissionIdentity,
    StateMapQuery,
    TrustedAccessContext,
)
from incident_platform.digital_twin.map_model import DigitalTwinMap
from incident_platform.digital_twin.query_model import GraphQuery


class BuildingMapAccess:
    def __init__(self, queries: tuple[ContextQuery, ...], graph: DigitalTwinMap) -> None:
        if not queries or len({query.query_id for query in queries}) != len(queries):
            raise ValueError("Give each building query a distinct ID.")
        self._run_id = queries[0].state.run_id
        self._incident_id = queries[0].state.incident_id
        if any((query.state.run_id, query.state.incident_id) != (self._run_id, self._incident_id)
               for query in queries):
            raise ValueError("Building queries must belong to the same incident.")
        self._queries: dict[str, GraphQuery] = {query.query_id: query.to_graph_query() for query in queries}
        self._entities = tuple(entity.entity_id for entity in graph.entities)
        self._relations = tuple(relation.relation_id for relation in graph.relations)
        self._types = tuple(sorted({relation.kind for relation in graph.relations}))
        self._attributes = tuple(sorted({key for entity in graph.entities for key in entity.attributes}))

    def authorize(self, query: ContextQuery) -> TrustedAccessContext | None:
        if ((query.state.run_id, query.state.incident_id) != (self._run_id, self._incident_id)
                or query.to_graph_query() != self._queries.get(query.query_id)):
            return None
        scope = AccessScopeHashInput(
            allowed_query=StateMapQuery.model_validate(
                {key: getattr(query, key) for key in StateMapQuery.model_fields}
            ),
            permitted_entity_ids=self._entities, permitted_relation_ids=self._relations,
            permitted_relation_types=self._types, permitted_attribute_ids=self._attributes,
            scope_complete=True,
        )
        identity = PermissionIdentity(
            caller_id="building_analysis", decision_id="read_" + hash_bytes(write_model_json(query)),
            policy_id="installed_building_sources", scope_id="selected_report_building",
            scope_hash=hash_access_scope(scope),
        )
        return TrustedAccessContext(**scope.model_dump(), identity=identity)

    def resolve_recorded_permission(
        self, identity: PermissionIdentity, query: ContextQuery,
    ) -> TrustedAccessContext | None:
        expected = self.authorize(query)
        return expected if expected is not None and expected.identity == identity else None
