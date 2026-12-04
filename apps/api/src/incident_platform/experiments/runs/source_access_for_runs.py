"""Set up read permissions for the example building."""



from incident_platform.common.content_hash import hash_bytes
from incident_platform.common.json_bytes import write_stable_json
from incident_platform.contracts.artifact_references import (
    ArtifactHash,
    DtContextArtifactRef,
    MapReference,
    SopSourceRef,
)
from incident_platform.contracts.raw_evidence import raw_documents_equal
from incident_platform.digital_twin.context import hash_access_scope
from incident_platform.digital_twin.context_model import (
    AccessScopeHashInput,
    ContextQuery,
    DtContext,
    PermissionIdentity,
    StateMapQuery,
    TrustedAccessContext,
)
from incident_platform.digital_twin.map_io import load_dt_map_json
from incident_platform.digital_twin.query_model import GraphQuery, GraphScope, MapIdentity
from incident_platform.digital_twin.raw_context import (
    RawContextPermission,
    RawContextQuery,
    RawDtContextRef,
)
from incident_platform.experiments.inputs.model_tool_settings import PROFILE_ID, CaseSources
from incident_platform.sop.raw_evaluation import RawSopEvaluationRef
from incident_platform.state.binding import StateBinding


def map_reference(identity: MapIdentity) -> MapReference:
    return MapReference(
        schema_id="building_map",
        map_id=identity.map_id,
        map_revision=identity.map_revision,
        artifact_hash=ArtifactHash.model_validate(
            {
                k: v
                for k, v in identity.model_dump().items()
                if k not in ("map_id", "map_revision")
            }
        ),
    )


class SampleMapAccess:
    """Check read access to the sample map and selected queries.

    Static policy intentionally grants read access to this synthetic graph only.
    Reconstructed recorded permission is checked against the same installed policy,
    not accepted from a stored permission flag. Changing this policy changes its ID.
    """

    def __init__(self, cases: dict[str, CaseSources], map_bytes: bytes) -> None:
        self._cases = dict(cases)
        self._map_bytes = bytes(map_bytes)
        graph = load_dt_map_json(map_bytes)
        self._entities = tuple(e.entity_id for e in graph.entities)
        self._relations = tuple(
            r.relation_id for r in graph.relations if r.kind in ("contains", "located_in")
        )

    def graph_scope(self, incident_id: str, query: GraphQuery) -> GraphScope:
        case = self._cases.get(incident_id)
        if case is None or not raw_documents_equal(query, case.query):
            raise ValueError("query differs from installed incident topology selection")
        return GraphScope(
            allowed_query=query,
            permitted_entity_ids=self._entities,
            permitted_relation_ids=self._relations,
            permitted_relation_types=("contains", "located_in"),
            permitted_attribute_ids=(),
            scope_complete=True,
        )

    def authorize(self, query: ContextQuery) -> object | None:
        checked = ContextQuery.model_validate(query)
        try:
            scope = self.graph_scope(checked.state.incident_id, checked.to_graph_query())
        except ValueError:
            return None
        scope_fields = AccessScopeHashInput(
            allowed_query=StateMapQuery.model_validate(
                {k: getattr(checked, k) for k in StateMapQuery.model_fields}
            ),
            **scope.model_dump(exclude={"allowed_query"}),
        )
        identity = PermissionIdentity(
            caller_id=PROFILE_ID,
            decision_id="read-"
            + hash_bytes(write_stable_json(checked.model_dump(mode="json"))),
            policy_id="read_sample_campus_map",
            scope_id="listed_location_queries",
            scope_hash=hash_access_scope(scope_fields),
        )
        return TrustedAccessContext(**scope_fields.model_dump(), identity=identity)

    def resolve_recorded_permission(
        self, identity: PermissionIdentity, query: ContextQuery
    ) -> object | None:
        expected = self.authorize(query)
        return (
            expected
            if isinstance(expected, TrustedAccessContext)
            and raw_documents_equal(expected.identity, identity)
            else None
        )

    def raw_authorize(self, request: RawContextQuery) -> RawContextPermission | None:
        checked = RawContextQuery.model_validate(request)
        try:
            scope = self.graph_scope(checked.scope.selection.incident_id, checked.query)
        except ValueError:
            return None
        return RawContextPermission(
            decision_id="read-"
            + hash_bytes(write_stable_json(checked.model_dump(mode="json"))),
            policy_id="read_sample_campus_map",
            request=checked,
            access=scope,
        )


class RawReadPolicy:
    def __init__(self, map_access: SampleMapAccess) -> None:
        self._map_access = map_access

    def authorize(self, request: RawContextQuery) -> RawContextPermission | None:
        return self._map_access.raw_authorize(request)

    def resolve_recorded(self, permission: RawContextPermission) -> RawContextPermission | None:
        actual = self._map_access.raw_authorize(permission.request)
        return actual if actual is not None and raw_documents_equal(actual, permission) else None


class ModelSources:
    """Read source files through the original readers and keep the contexts they actually return."""

    def __init__(
        self, case: CaseSources, map_bytes: bytes, state: tuple[StateBinding, bytes] | None = None
    ) -> None:
        self._case, self._map_bytes, self._state = case, bytes(map_bytes), state
        self.contexts: dict[str, DtContext] = {}

    def sop_json(self, reference: SopSourceRef) -> bytes | None:
        return self._case.sop_bytes if raw_documents_equal(reference, self._case.sop_ref) else None

    def evaluation_json(self, reference: RawSopEvaluationRef) -> bytes | None:
        # RawToolApplication keeps candidate results apart from the source reader.
        return None

    def map_json(self, identity: MapIdentity) -> bytes | None:
        return self._map_bytes if raw_documents_equal(identity, self._case.query.map_ref) else None

    def context_json(self, reference: RawDtContextRef) -> bytes | None:
        # RawToolApplication keeps its actual contexts; original files contain none.
        return None

    def load_map(self, reference: MapReference) -> object | None:
        return (
            self._map_bytes
            if raw_documents_equal(reference, map_reference(self._case.query.map_ref))
            else None
        )

    def load_state(self, binding: StateBinding) -> object | None:
        return (
            self._state[1]
            if self._state is not None and raw_documents_equal(self._state[0], binding)
            else None
        )

    def load_context(self, reference: DtContextArtifactRef) -> object | None:
        return self.contexts.get(reference.context_id)

    def save_context(self, context: DtContext) -> None:
        checked = DtContext.model_validate(context)
        prior = self.contexts.get(checked.context_id)
        if prior is not None and not raw_documents_equal(prior, checked):
            raise ValueError("context identity cannot be overwritten")
        self.contexts[checked.context_id] = checked
