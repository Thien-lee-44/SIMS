"""State-free scoped context with independent evidence, source and permission owners."""

from collections.abc import Callable
from typing import Literal, Protocol

from incident_platform.contracts.fields import StableId
from incident_platform.contracts.raw_evidence import (
    Digest,
    RawEvidenceOwner,
    RawEvidenceScope,
    RawRecord,
    RawSourceError,
    load_raw_record,
    raw_documents_equal,
    raw_record_digest,
    verify_raw_evidence,
)
from incident_platform.contracts.timestamps import UtcTimestamp
from incident_platform.digital_twin.context_scope import current_scope_covers
from incident_platform.digital_twin.loader import load_dt_snapshot_json
from incident_platform.digital_twin.query import select_graph
from incident_platform.digital_twin.query_model import (
    GraphQuery,
    GraphScope,
    GraphSelection,
    SnapshotIdentity,
)


class RawContextQuery(RawRecord):
    scope: RawEvidenceScope
    query: GraphQuery


class RawContextPermission(RawRecord):
    decision_id: StableId
    policy_id: StableId
    policy_version: StableId
    request: RawContextQuery
    access: GraphScope


class RawDtContext(RawRecord):
    schema_id: Literal["raw_dt_context"]
    schema_version: Literal["1.0.0"]
    context_id: StableId
    request: RawContextQuery
    permission: RawContextPermission
    retrieved_at: UtcTimestamp
    result: GraphSelection


class RawDtContextRef(RawRecord):
    schema_id: Literal["raw_dt_context"]
    schema_version: Literal["1.0.0"]
    context_id: StableId
    artifact_sha256: Digest
    hash_algorithm: Literal["sha-256"]
    canonicalization_id: Literal["plan04-jcs-rfc8785-v1"]
    projection_id: Literal["raw-dt-context-document-r1"]


def raw_context_reference(context: RawDtContext) -> RawDtContextRef:
    checked = RawDtContext.model_validate(context)
    return RawDtContextRef(
        schema_id="raw_dt_context",
        schema_version="1.0.0",
        context_id=checked.context_id,
        artifact_sha256=raw_record_digest(checked),
        hash_algorithm="sha-256",
        canonicalization_id="plan04-jcs-rfc8785-v1",
        projection_id="raw-dt-context-document-r1",
    )


class RawContextSources(Protocol):
    def snapshot_json(self, identity: SnapshotIdentity) -> bytes | None: ...
    def context_json(self, reference: RawDtContextRef) -> bytes | None: ...


class RawContextPolicy(Protocol):
    def authorize(self, request: RawContextQuery) -> RawContextPermission | None: ...
    def resolve_recorded(self, permission: RawContextPermission) -> RawContextPermission | None:
        """Independently resolve exact historical grant AND current source-read access.

        Serialized grant fields and a current replacement grant are not authority.
        The owner binds the full query, raw run/incident selection and graph scope.
        """
        ...


class _SelectedScope:
    def __init__(self, scope: GraphScope) -> None:
        self.scope = GraphScope.model_validate(scope)

    def scope_for(self, query: GraphQuery) -> GraphScope | None:
        return self.scope if raw_documents_equal(query, self.scope.bound_query) else None


class RawContextService:
    def __init__(
        self,
        *,
        evidence: RawEvidenceOwner,
        sources: RawContextSources,
        policy: RawContextPolicy,
        clock: Callable[[], str],
        new_context_id: Callable[[], str],
        require_current_access: bool = False,
    ) -> None:
        if type(require_current_access) is not bool:
            raise TypeError("current-material verification mode must be explicit boolean")
        self._require_current_access = require_current_access
        self.evidence, self.sources, self.policy = evidence, sources, policy
        self.clock, self.new_context_id = clock, new_context_id

    def _selection(
        self, request: RawContextQuery, permission: RawContextPermission
    ) -> GraphSelection:
        if not raw_documents_equal(permission.request, request) or not raw_documents_equal(
            permission.access.bound_query, request.query
        ):
            raise RawSourceError(
                "RAW_PERMISSION_MISMATCH", "permission binds another raw scope/query"
            )
        access, query = permission.access, request.query
        if (
            query.target_entity_id not in access.permitted_entity_ids
            or not set(query.relation_types).issubset(access.permitted_relation_types)
            or not set(query.selected_attribute_ids).issubset(access.permitted_attribute_ids)
        ):
            raise RawSourceError("RAW_PERMISSION_DENIED", "requested graph scope is not authorized")
        verify_raw_evidence(request.scope, self.evidence)
        raw = self.sources.snapshot_json(SnapshotIdentity.model_validate(query.snapshot))
        if type(raw) is not bytes:
            raise RawSourceError(
                "RAW_SNAPSHOT_UNAVAILABLE", "independent snapshot bytes unavailable"
            )
        return select_graph(
            load_dt_snapshot_json(raw), query, scope_provider=_SelectedScope(access)
        )

    def _authorize(self, request: RawContextQuery) -> RawContextPermission:
        """Check current application permission without creating a new observation."""
        expected = RawContextQuery.model_validate(request)
        grant = self.policy.authorize(RawContextQuery.model_validate(expected))
        if grant is None:
            raise RawSourceError("RAW_PERMISSION_DENIED", "independent policy denied request")
        permission = RawContextPermission.model_validate(grant)
        if not raw_documents_equal(permission.request, expected) or not raw_documents_equal(
            permission.access.bound_query, expected.query
        ):
            raise RawSourceError("RAW_PERMISSION_MISMATCH", "permission binds another raw scope/query")
        return permission

    def retrieve(self, request: RawContextQuery) -> RawDtContext:
        selected = RawContextQuery.model_validate(request)
        grant = self.policy.authorize(RawContextQuery.model_validate(selected))
        if grant is None:
            raise RawSourceError("RAW_PERMISSION_DENIED", "independent policy denied request")
        permission = RawContextPermission.model_validate(grant)
        result = self._selection(selected, permission)
        return RawDtContext(
            schema_id="raw_dt_context",
            schema_version="1.0.0",
            context_id=self.new_context_id(),
            request=selected,
            permission=permission,
            retrieved_at=self.clock(),
            result=result,
        )

    def verify_retained(self, reference: RawDtContextRef) -> RawDtContext:
        return self._verify_retained(reference, current=self._require_current_access)

    def verify_retained_current(self, reference: RawDtContextRef) -> RawDtContext:
        return self._verify_retained(reference, current=True)

    def _verify_retained(self, reference: RawDtContextRef, *, current: bool) -> RawDtContext:
        ref = RawDtContextRef.model_validate(reference)
        raw = self.sources.context_json(RawDtContextRef.model_validate(ref))
        if type(raw) is not bytes:
            raise RawSourceError("RAW_CONTEXT_UNAVAILABLE", "independent context bytes unavailable")
        retained = load_raw_record(raw, RawDtContext, "raw_dt_context")
        if not raw_documents_equal(raw_context_reference(retained), ref):
            raise RawSourceError(
                "RAW_CONTEXT_MISMATCH", "retained context differs from exact reference"
            )
        current_permission = self._authorize(retained.request) if current else None
        grant = self.policy.resolve_recorded(
            RawContextPermission.model_validate(retained.permission)
        )
        if grant is None:
            raise RawSourceError(
                "RAW_PERMISSION_DENIED", "historical permission unavailable or denied"
            )
        permission = RawContextPermission.model_validate(grant)
        if not raw_documents_equal(permission, retained.permission):
            raise RawSourceError("RAW_PERMISSION_MISMATCH", "historical permission differs")
        recomputed = RawDtContext(
            schema_id="raw_dt_context",
            schema_version="1.0.0",
            context_id=retained.context_id,
            request=retained.request,
            permission=permission,
            retrieved_at=retained.retrieved_at,
            result=self._selection(retained.request, permission),
        )
        if not raw_documents_equal(recomputed, retained):
            raise RawSourceError(
                "RAW_CONTEXT_MISMATCH", "context differs from independent recomputation"
            )
        if current_permission is not None:
            self._check_proof_scope(current_permission.access, retained.result)
            self._check_proof_scope(self._authorize(retained.request).access, retained.result)
        return retained

    @staticmethod
    def _check_proof_scope(access: GraphScope, proof: GraphSelection) -> None:
        if not current_scope_covers(access, proof):
            raise RawSourceError("RAW_PERMISSION_DENIED", "current read scope excludes retained proof")
