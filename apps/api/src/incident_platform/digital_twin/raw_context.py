"""Read Digital Twin context using separate evidence, source and permission readers."""

from collections.abc import Callable
from enum import StrEnum
from typing import Literal, Protocol

from incident_platform.contracts.artifact_references import (
    JSON_FORMAT_RFC8785,
    SHA256_ALGORITHM,
    JsonFormat,
    Sha256Algorithm,
)
from incident_platform.contracts.fields import StableId
from incident_platform.contracts.map_check_codes import (
    RAW_CONTEXT_MISMATCH,
    RAW_CONTEXT_UNAVAILABLE,
    RAW_PERMISSION_DENIED,
    RAW_PERMISSION_MISMATCH,
)
from incident_platform.contracts.raw_evidence import (
    Digest,
    RawEvidenceReader,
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
from incident_platform.digital_twin.map_io import load_dt_map_json
from incident_platform.digital_twin.query import _select_checked_graph
from incident_platform.digital_twin.query_model import (
    GraphQuery,
    GraphScope,
    GraphSelection,
    MapIdentity,
)


class RawContextHashFields(StrEnum):
    DOCUMENT = "evidence_context_record"


class RawContextQuery(RawRecord):
    scope: RawEvidenceScope
    query: GraphQuery


class RawContextPermission(RawRecord):
    decision_id: StableId
    policy_id: StableId
    request: RawContextQuery
    access: GraphScope


class RawDtContext(RawRecord):
    schema_id: Literal["raw_dt_context"]
    context_id: StableId
    request: RawContextQuery
    permission: RawContextPermission
    retrieved_at: UtcTimestamp
    result: GraphSelection


class RawDtContextRef(RawRecord):
    schema_id: Literal["raw_dt_context"]
    context_id: StableId
    artifact_sha256: Digest
    hash_algorithm: Sha256Algorithm
    json_format: JsonFormat
    hash_fields: Literal[RawContextHashFields.DOCUMENT]


def raw_context_reference(context: RawDtContext) -> RawDtContextRef:
    checked = RawDtContext.model_validate(context)
    return RawDtContextRef(
        schema_id="raw_dt_context",
        context_id=checked.context_id,
        artifact_sha256=raw_record_digest(checked),
        hash_algorithm=SHA256_ALGORITHM,
        json_format=JSON_FORMAT_RFC8785,
        hash_fields=RawContextHashFields.DOCUMENT,
    )


class RawContextSources(Protocol):
    def map_json(self, identity: MapIdentity) -> bytes | None: ...
    def context_json(self, reference: RawDtContextRef) -> bytes | None: ...


class RawContextPolicy(Protocol):
    def authorize(self, request: RawContextQuery) -> RawContextPermission | None: ...
    def resolve_recorded(self, permission: RawContextPermission) -> RawContextPermission | None:
        """Check the saved permission and whether the same sources can still be read.

        Check the full query, its run and incident, and the part of the graph it uses.
        """
        ...


class _SelectedScope:
    def __init__(self, scope: GraphScope) -> None:
        self.scope = GraphScope.model_validate(scope)

    def scope_for(self, query: GraphQuery) -> GraphScope | None:
        return self.scope if raw_documents_equal(query, self.scope.allowed_query) else None


class RawContextService:
    def __init__(
        self,
        *,
        evidence: RawEvidenceReader,
        sources: RawContextSources,
        policy: RawContextPolicy,
        clock: Callable[[], str],
        new_context_id: Callable[[], str],
        require_current_access: bool = False,
    ) -> None:
        if type(require_current_access) is not bool:
            raise TypeError("require_current_access must be True or False")
        self._require_current_access = require_current_access
        self.evidence, self.sources, self.policy = evidence, sources, policy
        self.clock, self.new_context_id = clock, new_context_id

    def _selection(
        self, request: RawContextQuery, permission: RawContextPermission
    ) -> GraphSelection:
        if not raw_documents_equal(permission.request, request) or not raw_documents_equal(
            permission.access.allowed_query, request.query
        ):
            raise RawSourceError(
                RAW_PERMISSION_MISMATCH, "permission binds another raw scope/query"
            )
        access, query = permission.access, request.query
        if (
            query.target_entity_id not in access.permitted_entity_ids
            or not set(query.relation_types).issubset(access.permitted_relation_types)
            or not set(query.selected_attribute_ids).issubset(access.permitted_attribute_ids)
        ):
            raise RawSourceError(RAW_PERMISSION_DENIED, "requested graph scope is not authorized")
        verify_raw_evidence(request.scope, self.evidence)
        raw = self.sources.map_json(MapIdentity.model_validate(query.map_ref))
        if type(raw) is not bytes:
            raise RawSourceError(
                "BUILDING_MAP_UNAVAILABLE", "The configured map source did not supply the file."
            )
        return _select_checked_graph(
            load_dt_map_json(raw), query, scope_provider=_SelectedScope(access)
        )

    def _authorize(self, request: RawContextQuery) -> RawContextPermission:
        """Check current application permission without creating a new observation."""
        expected = RawContextQuery.model_validate(request)
        grant = self.policy.authorize(RawContextQuery.model_validate(expected))
        if grant is None:
            raise RawSourceError(RAW_PERMISSION_DENIED, "independent policy denied request")
        permission = RawContextPermission.model_validate(grant)
        if not raw_documents_equal(permission.request, expected) or not raw_documents_equal(
            permission.access.allowed_query, expected.query
        ):
            raise RawSourceError(RAW_PERMISSION_MISMATCH, "permission binds another raw scope/query")
        return permission

    def retrieve(self, request: RawContextQuery) -> RawDtContext:
        selected = RawContextQuery.model_validate(request)
        grant = self.policy.authorize(RawContextQuery.model_validate(selected))
        if grant is None:
            raise RawSourceError(RAW_PERMISSION_DENIED, "independent policy denied request")
        permission = RawContextPermission.model_validate(grant)
        result = self._selection(selected, permission)
        return RawDtContext(
            schema_id="raw_dt_context",
            context_id=self.new_context_id(),
            request=selected,
            permission=permission,
            retrieved_at=self.clock(),
            result=result,
        )

    def check_saved_context(self, reference: RawDtContextRef) -> RawDtContext:
        return self._check_saved_context(reference, current=self._require_current_access)

    def check_current_context(self, reference: RawDtContextRef) -> RawDtContext:
        return self._check_saved_context(reference, current=True)

    def _check_saved_context(self, reference: RawDtContextRef, *, current: bool) -> RawDtContext:
        ref = RawDtContextRef.model_validate(reference)
        raw = self.sources.context_json(RawDtContextRef.model_validate(ref))
        if type(raw) is not bytes:
            raise RawSourceError(RAW_CONTEXT_UNAVAILABLE, "independent context bytes unavailable")
        saved_context = load_raw_record(raw, RawDtContext)
        if not raw_documents_equal(raw_context_reference(saved_context), ref):
            raise RawSourceError(
                RAW_CONTEXT_MISMATCH, "saved context differs from exact reference"
            )
        current_permission = self._authorize(saved_context.request) if current else None
        grant = self.policy.resolve_recorded(
            RawContextPermission.model_validate(saved_context.permission)
        )
        if grant is None:
            raise RawSourceError(
                RAW_PERMISSION_DENIED, "historical permission unavailable or denied"
            )
        permission = RawContextPermission.model_validate(grant)
        if not raw_documents_equal(permission, saved_context.permission):
            raise RawSourceError(RAW_PERMISSION_MISMATCH, "historical permission differs")
        recomputed = RawDtContext(
            schema_id="raw_dt_context",
            context_id=saved_context.context_id,
            request=saved_context.request,
            permission=permission,
            retrieved_at=saved_context.retrieved_at,
            result=self._selection(saved_context.request, permission),
        )
        if not raw_documents_equal(recomputed, saved_context):
            raise RawSourceError(
                RAW_CONTEXT_MISMATCH, "context differs from independent recomputation"
            )
        if current_permission is not None:
            self._check_proof_scope(current_permission.access, saved_context.result)
            self._check_proof_scope(self._authorize(saved_context.request).access, saved_context.result)
        return saved_context

    @staticmethod
    def _check_proof_scope(access: GraphScope, proof: GraphSelection) -> None:
        if not current_scope_covers(access, proof):
            raise RawSourceError(
                RAW_PERMISSION_DENIED, "Current permission does not cover the saved map result."
            )
