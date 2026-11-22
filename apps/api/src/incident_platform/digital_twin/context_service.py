"""Application-composed DT context retrieval and independent retained reverification."""

from collections.abc import Callable

from incident_platform.contracts.artifact_references import DtContextArtifactRef, DtSnapshotRef
from incident_platform.contracts.errors import ContractViolation
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.digital_twin.context import (
    DtContextValidationError,
    _inspection_document,
    _parse_model,
    hash_dt_context,
    parse_context_query,
    parse_dt_context,
    parse_trusted_access_context,
)
from incident_platform.digital_twin.context_model import (
    BoundQuery,
    ContextQuery,
    DtContext,
    PermissionIdentity,
    TrustedAccessContext,
)
from incident_platform.digital_twin.context_ports import (
    ContextAccessDenied,
    ContextDependencyUnavailable,
    ContextPolicyProvider,
    RetainedContextSources,
)
from incident_platform.digital_twin.context_scope import current_scope_covers
from incident_platform.digital_twin.loader import parse_dt_snapshot
from incident_platform.digital_twin.query import select_graph, snapshot_identity
from incident_platform.digital_twin.query_model import GraphQuery, GraphScope, GraphSelection
from incident_platform.state.binding import StateBinding, verify_state_binding


class ContextService:
    """Orchestrate installed application ports; parsed objects never grant access.

    retrieve returns an ordinary artifact for application retention. Trusted use
    calls verify_retained with a reference, which resolves the actual retained
    artifact and recorded permission independently. This provides no production
    grant, retention, authentication or physical-actuation adapter.
    """

    def __init__(
        self,
        *,
        sources: RetainedContextSources,
        policy: ContextPolicyProvider,
        clock: Callable[[], str],
        new_context_id: Callable[[], str],
        require_current_access: bool = False,
    ) -> None:
        if type(require_current_access) is not bool:
            raise TypeError("current-material verification mode must be explicit boolean")
        self._require_current_access = require_current_access
        self._sources = sources
        self._policy = policy
        self._clock = clock
        self._new_context_id = new_context_id

    def check_current_access(self, query: object) -> TrustedAccessContext:
        """Check current read access separately from a historical permission receipt."""
        request = parse_context_query(query)
        return self._authorize(request)

    def retrieve(self, query: object) -> DtContext:
        request = parse_context_query(query)
        access = self._authorize(request)
        selection = self._selection(request, access)
        return self._artifact(
            request,
            access,
            selection,
            context_id=self._new_context_id(),
            retrieved_at=self._clock(),
        )

    def verify_retained(self, reference: object) -> DtContext:
        # Capture the installed mode before any external callback can run.
        return self._verify_retained(reference, current=self._require_current_access)

    def verify_retained_current(self, reference: object) -> DtContext:
        """Verify original material and require current read coverage, without relabeling it."""
        return self._verify_retained(reference, current=True)

    def _verify_retained(self, reference: object, *, current: bool) -> DtContext:
        ref = _parse_model(reference, DtContextArtifactRef)
        original = _dependency(
            lambda: self._sources.load_context(_parse_model(ref, DtContextArtifactRef)),
            permission=False,
        )
        retained = parse_dt_context(_decoded(original))
        if retained.context_id != ref.context_id or hash_dt_context(retained) != ref.artifact_hash:
            _reject(
                "DT_IDENTITY_MISMATCH", "reference does not match the retained context artifact"
            )
        current_access = self._authorize(parse_context_query(retained.query)) if current else None
        access = self._permission(
            lambda: self._policy.resolve_recorded_permission(
                _parse_model(retained.permission, PermissionIdentity),
                parse_context_query(retained.query),
            ),
            retained.query,
        )
        if access.identity != retained.permission:
            _reject(
                "UNTRUSTED_DT_PERMISSION",
                "recorded permission identity does not match retained artifact",
            )
        selection = self._selection(retained.query, access)
        # ID/time are verified against the independently retained record, never
        # inferred from graph recomputation or replaced with a new service clock.
        expected = self._artifact(
            retained.query,
            access,
            selection,
            context_id=retained.context_id,
            retrieved_at=retained.retrieved_at,
        )
        if hash_dt_context(expected) != ref.artifact_hash:
            _reject("DT_RESULT_MISMATCH", "retained context differs from independent recomputation")
        if current_access is not None:
            self._check_proof_scope(current_access, expected)
            # Source/recorded-policy callbacks may change current permission.
            # Never publish the old proof under a newly narrowed grant.
            self._check_proof_scope(self._authorize(parse_context_query(expected.query)), expected)
        return expected

    @staticmethod
    def _check_proof_scope(access: TrustedAccessContext, proof: DtContext) -> None:
        if not current_scope_covers(access, proof):
            _reject("DT_PERMISSION_DENIED", "current read scope excludes retained proof")

    def _authorize(self, query: ContextQuery) -> TrustedAccessContext:
        # The callback never receives the query used for authorization comparisons
        # or subsequent retrieval. Frozen models alone do not isolate attributes.
        return self._permission(lambda: self._policy.authorize(parse_context_query(query)), query)

    def _permission(
        self,
        resolve: Callable[[], object | None],
        query: ContextQuery,
    ) -> TrustedAccessContext:
        query = parse_context_query(query)
        access = parse_trusted_access_context(_decoded(_dependency(resolve, permission=True)))
        expected = {name: getattr(query, name) for name in BoundQuery.model_fields}
        if access.bound_query.model_dump(mode="json") != _parse_model(
            expected, type(access.bound_query)
        ).model_dump(mode="json"):
            _reject(
                "UNTRUSTED_DT_PERMISSION",
                "permission decision is not bound to this State/source/query",
            )
        # This check precedes all target/source inspection and is independent of
        # whether a denied target actually exists in a retained graph.
        if (
            query.target_entity_id not in access.permitted_entity_ids
            or not set(query.relation_types).issubset(access.permitted_relation_types)
            or not set(query.selected_attribute_ids).issubset(access.permitted_attribute_ids)
        ):
            _reject("DT_PERMISSION_DENIED", "requested scope is not authorized")
        return access

    def _selection(self, query: ContextQuery, access: TrustedAccessContext) -> GraphSelection:
        state = _decoded(
            _dependency(
                lambda: self._sources.load_state(_parse_model(query.state, StateBinding)),
                permission=False,
            )
        )
        verify_state_binding(query.state, _inspection_document(state))
        raw_snapshot = _decoded(
            _dependency(
                lambda: self._sources.load_snapshot(_parse_model(query.snapshot, DtSnapshotRef)),
                permission=False,
            )
        )
        snapshot = parse_dt_snapshot(_inspection_document(raw_snapshot))
        identity = snapshot_identity(snapshot)
        source_hash = query.snapshot.artifact_hash
        if (
            identity.dt_snapshot_id != query.snapshot.dt_snapshot_id
            or identity.dt_snapshot_version != query.snapshot.dt_snapshot_version
            or identity.value != source_hash.value
            or identity.hash_algorithm != source_hash.hash_algorithm
            or identity.canonicalization_id != source_hash.canonicalization_id
            or identity.projection_id != source_hash.projection_id
        ):
            _reject("DT_IDENTITY_MISMATCH", "snapshot reference does not match retained source")
        graph = query.to_graph_query()
        scope = GraphScope(
            bound_query=graph,
            permitted_entity_ids=access.permitted_entity_ids,
            permitted_relation_ids=access.permitted_relation_ids,
            permitted_relation_types=access.permitted_relation_types,
            permitted_attribute_ids=access.permitted_attribute_ids,
            scope_complete=access.scope_complete,
        )
        return select_graph(snapshot, graph, scope_provider=_BoundApplicationScope(scope))

    @staticmethod
    def _artifact(
        query: ContextQuery,
        access: TrustedAccessContext,
        selection: GraphSelection,
        *,
        context_id: str,
        retrieved_at: str,
    ) -> DtContext:
        return parse_dt_context(
            {
                "schema_id": "dt_context",
                "schema_version": "1.0.0",
                "context_id": context_id,
                "query": query,
                "permission": access.identity,
                "scope_complete": access.scope_complete,
                "retrieved_at": retrieved_at,
                "snapshot_data_as_of": selection.snapshot_data_as_of,
                "entities": selection.entities,
                "relations": selection.relations,
                "location": selection.location,
                "diagnostics": selection.diagnostics,
                "freshness": selection.freshness,
                "resolution_status": selection.resolution_status,
            }
        )


class _BoundApplicationScope:
    """Adapt an independently resolved decision to the existing full-query core."""

    def __init__(self, scope: GraphScope) -> None:
        self._scope = scope

    def scope_for(self, query: GraphQuery) -> GraphScope | None:
        return self._scope if query == self._scope.bound_query else None


def _dependency(resolve: Callable[[], object | None], *, permission: bool) -> object:
    try:
        record = resolve()
    except ContextAccessDenied as exc:
        raise DtContextValidationError(
            (ContractViolation("DT_PERMISSION_DENIED", (), "application access was denied"),)
        ) from exc
    except ContextDependencyUnavailable as exc:
        code = "UNTRUSTED_DT_PERMISSION" if permission else "INVALID_DT_REFERENCE"
        raise DtContextValidationError(
            (ContractViolation(code, (), "required application dependency is unavailable"),)
        ) from exc
    if record is None:
        _reject(
            "UNTRUSTED_DT_PERMISSION" if permission else "INVALID_DT_REFERENCE",
            "required retained/verified record is unavailable",
        )
    return record


def _decoded(value: object) -> object:
    return strict_json_loads(value) if isinstance(value, (str, bytes)) else value


def _reject(code: str, message: str) -> None:
    raise DtContextValidationError((ContractViolation(code, (), message),))
