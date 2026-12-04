"""Read Digital Twin context and check saved results against their sources."""

from collections.abc import Callable

from incident_platform.contracts.artifact_references import DtContextArtifactRef, MapReference
from incident_platform.contracts.errors import ContractViolation
from incident_platform.contracts.map_check_codes import (
    DT_IDENTITY_MISMATCH,
    DT_PERMISSION_DENIED,
    DT_RESULT_MISMATCH,
    UNTRUSTED_DT_PERMISSION,
)
from incident_platform.contracts.reply_check_codes import INVALID_DT_REFERENCE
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
from incident_platform.digital_twin.context_interfaces import (
    ContextAccessDenied,
    ContextDependencyUnavailable,
    ContextPolicyProvider,
    SavedContextSources,
)
from incident_platform.digital_twin.context_model import (
    ContextQuery,
    DtContext,
    PermissionIdentity,
    StateMapQuery,
    TrustedAccessContext,
)
from incident_platform.digital_twin.context_scope import current_scope_covers
from incident_platform.digital_twin.map_io import parse_dt_map
from incident_platform.digital_twin.query import GraphQueryError, _select_checked_graph
from incident_platform.digital_twin.query_model import GraphQuery, GraphScope, GraphSelection
from incident_platform.state.binding import StateBinding, verify_state_binding


class ContextService:
    """Read Digital Twin context through the app's source and permission readers.

    A new query checks current access. Reading a saved context checks both the
    saved record and the permission recorded for it.
    """

    def __init__(
        self,
        *,
        sources: SavedContextSources,
        policy: ContextPolicyProvider,
        clock: Callable[[], str],
        new_context_id: Callable[[], str],
        require_current_access: bool = False,
    ) -> None:
        if type(require_current_access) is not bool:
            raise TypeError("require_current_access must be True or False")
        self._require_current_access = require_current_access
        self._sources = sources
        self._policy = policy
        self._clock = clock
        self._new_context_id = new_context_id

    def check_current_access(self, query: object) -> TrustedAccessContext:
        """Check whether the query is allowed now."""
        request = parse_context_query(query)
        return self._authorize(request)

    def retrieve(self, query: object) -> DtContext:
        request = parse_context_query(query)
        access = self._authorize(request)
        selection = self._selection(request, access)
        return self._build_context(
            request,
            access,
            selection,
            context_id=self._new_context_id(),
            retrieved_at=self._clock(),
        )

    def check_saved_context(self, reference: object) -> DtContext:
        # Read the installed mode before calling any dependency.
        return self._check_saved_context(reference, current=self._require_current_access)

    def check_current_context(self, reference: object) -> DtContext:
        """Check the saved context and confirm access to the same data now."""
        return self._check_saved_context(reference, current=True)

    def _check_saved_context(self, reference: object, *, current: bool) -> DtContext:
        ref = _parse_model(reference, DtContextArtifactRef)
        original = _dependency(
            lambda: self._sources.load_context(_parse_model(ref, DtContextArtifactRef)),
            permission=False,
        )
        saved_context = parse_dt_context(_decoded(original))
        if saved_context.context_id != ref.context_id or hash_dt_context(saved_context) != ref.artifact_hash:
            _reject(
                DT_IDENTITY_MISMATCH, "reference does not match the saved context artifact"
            )
        current_access = self._authorize(parse_context_query(saved_context.query)) if current else None
        access = self._permission(
            lambda: self._policy.resolve_recorded_permission(
                _parse_model(saved_context.permission, PermissionIdentity),
                parse_context_query(saved_context.query),
            ),
            saved_context.query,
        )
        if access.identity != saved_context.permission:
            _reject(
                UNTRUSTED_DT_PERMISSION,
                "recorded permission identity does not match saved artifact",
            )
        selection = self._selection(saved_context.query, access)
        # Use the ID and time from the saved record when checking its result.
        expected = self._build_context(
            saved_context.query,
            access,
            selection,
            context_id=saved_context.context_id,
            retrieved_at=saved_context.retrieved_at,
        )
        if hash_dt_context(expected) != ref.artifact_hash:
            _reject(DT_RESULT_MISMATCH, "saved context differs from independent recomputation")
        if current_access is not None:
            self._check_proof_scope(current_access, expected)
            # The source and policy readers can change access. Check again before return.
            self._check_proof_scope(self._authorize(parse_context_query(expected.query)), expected)
        return expected

    @staticmethod
    def _check_proof_scope(access: TrustedAccessContext, proof: DtContext) -> None:
        if not current_scope_covers(access, proof):
            _reject(DT_PERMISSION_DENIED, "Current permission does not cover the saved map result.")

    def _authorize(self, query: ContextQuery) -> TrustedAccessContext:
        # Pass a copy so the policy cannot change the query we check.
        return self._permission(lambda: self._policy.authorize(parse_context_query(query)), query)

    def _permission(
        self,
        resolve: Callable[[], object | None],
        query: ContextQuery,
    ) -> TrustedAccessContext:
        query = parse_context_query(query)
        access = parse_trusted_access_context(_decoded(_dependency(resolve, permission=True)))
        expected = {name: getattr(query, name) for name in StateMapQuery.model_fields}
        if access.allowed_query.model_dump(mode="json") != _parse_model(
            expected, type(access.allowed_query)
        ).model_dump(mode="json"):
            _reject(
                UNTRUSTED_DT_PERMISSION,
                "The permission decision does not match the incident state, source or query.",
            )
        # This check precedes all target/source inspection and is independent of
        # whether a denied target actually exists in a saved graph.
        if (
            query.target_entity_id not in access.permitted_entity_ids
            or not set(query.relation_types).issubset(access.permitted_relation_types)
            or not set(query.selected_attribute_ids).issubset(access.permitted_attribute_ids)
        ):
            _reject(DT_PERMISSION_DENIED, "requested scope is not authorized")
        return access

    def _selection(self, query: ContextQuery, access: TrustedAccessContext) -> GraphSelection:
        state = _decoded(
            _dependency(
                lambda: self._sources.load_state(_parse_model(query.state, StateBinding)),
                permission=False,
            )
        )
        verify_state_binding(query.state, _inspection_document(state))
        map_document = _decoded(
            _dependency(
                lambda: self._sources.load_map(_parse_model(query.map_ref, MapReference)),
                permission=False,
            )
        )
        source_map = parse_dt_map(_inspection_document(map_document))
        graph = query.to_graph_query()
        scope = GraphScope(
            allowed_query=graph,
            permitted_entity_ids=access.permitted_entity_ids,
            permitted_relation_ids=access.permitted_relation_ids,
            permitted_relation_types=access.permitted_relation_types,
            permitted_attribute_ids=access.permitted_attribute_ids,
            scope_complete=access.scope_complete,
        )
        try:
            return _select_checked_graph(
                source_map, graph, scope_provider=_ScopeForOneQuery(scope)
            )
        except GraphQueryError as exc:
            if tuple(violation.code for violation in exc.violations) != (DT_IDENTITY_MISMATCH,):
                raise
            # Keep the public context error while checking the full reference once.
            raise DtContextValidationError(
                (
                    ContractViolation(
                        DT_IDENTITY_MISMATCH, (), "The map reference does not match the saved map."
                    ),
                )
            ) from exc

    @staticmethod
    def _build_context(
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
                "context_id": context_id,
                "query": query,
                "permission": access.identity,
                "scope_complete": access.scope_complete,
                "retrieved_at": retrieved_at,
                "map_data_as_of": selection.map_data_as_of,
                "entities": selection.entities,
                "relations": selection.relations,
                "location": selection.location,
                "issues": selection.issues,
                "source_age": selection.source_age,
                "resolution_status": selection.resolution_status,
            }
        )


class _ScopeForOneQuery:
    """Give access only for the query that was approved."""

    def __init__(self, scope: GraphScope) -> None:
        self._scope = scope

    def scope_for(self, query: GraphQuery) -> GraphScope | None:
        return self._scope if query == self._scope.allowed_query else None


def _dependency(resolve: Callable[[], object | None], *, permission: bool) -> object:
    try:
        record = resolve()
    except ContextAccessDenied as exc:
        raise DtContextValidationError(
            (ContractViolation(DT_PERMISSION_DENIED, (), "application access was denied"),)
        ) from exc
    except ContextDependencyUnavailable as exc:
        code = UNTRUSTED_DT_PERMISSION if permission else INVALID_DT_REFERENCE
        raise DtContextValidationError(
            (ContractViolation(code, (), "required application dependency is unavailable"),)
        ) from exc
    if record is None:
        _reject(
            UNTRUSTED_DT_PERMISSION if permission else INVALID_DT_REFERENCE,
            "required saved/verified record is unavailable",
        )
    return record


def _decoded(value: object) -> object:
    return strict_json_loads(value) if isinstance(value, (str, bytes)) else value


def _reject(code: str, message: str) -> None:
    raise DtContextValidationError((ContractViolation(code, (), message),))
