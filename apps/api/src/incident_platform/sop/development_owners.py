"""Application-owned read-only source/policy installation for DEV compatibility replay."""

from pathlib import Path

from incident_platform.contracts.artifact_references import DtContextArtifactRef, DtSnapshotRef
from incident_platform.contracts.raw_evidence import (
    OwnedEvidenceSelection,
    RawEvidenceScope,
    RawSelectionKey,
    RawSourceError,
    raw_documents_equal,
)
from incident_platform.digital_twin.context import hash_access_scope, hash_dt_context
from incident_platform.digital_twin.context_model import (
    AccessScopeProjection,
    BoundQuery,
    ContextQuery,
    DtContext,
    PermissionIdentity,
    TrustedAccessContext,
)
from incident_platform.digital_twin.query_model import GraphQuery, GraphScope, SnapshotIdentity
from incident_platform.digital_twin.raw_context import (
    RawContextPermission,
    RawContextQuery,
    RawDtContext,
    RawDtContextRef,
    raw_context_reference,
)
from incident_platform.sop.development_profile import (
    install_development_source_profile,
)
from incident_platform.sop.evaluation_sources import EvidenceSourceRef
from incident_platform.sop.location_definition import SopSourceRefV2
from incident_platform.state.binding import StateBinding


class ReplayEvidenceOwner:
    """Exact normalized bytes captured from the actual ingestion-owned records."""

    def __init__(self, key: RawSelectionKey, records: tuple[bytes, ...]) -> None:
        self._key, self._records = RawSelectionKey.model_validate(key), tuple(records)

    def resolve_selection(self, key: RawSelectionKey) -> OwnedEvidenceSelection | None:
        return (
            OwnedEvidenceSelection(self._key, self._records)
            if raw_documents_equal(key, self._key)
            else None
        )


class ReplaySources:
    def __init__(
        self,
        root: Path,
        case_index: int,
        expected_profile_sha256: str,
        state: tuple[StateBinding, bytes] | None,
        evidence: dict[tuple[str, str], bytes],
    ) -> None:
        installed = install_development_source_profile(root)
        if installed.original_profile_sha256 != expected_profile_sha256:
            raise RawSourceError(
                "PROFILE_SOURCE_MISMATCH", "owned profile changed after the replay plan was frozen"
            )
        self._installed = installed
        self._case = installed.document.cases[case_index]
        self._sop = installed.sop_bytes[case_index]
        self._state = (
            (StateBinding.model_validate(state[0]), state[1]) if state is not None else None
        )
        self._evidence = dict(evidence)
        self._raw_contexts: dict[str, bytes] = {}
        self._state_contexts: dict[str, bytes] = {}

    def sop_json(self, reference: SopSourceRefV2) -> bytes | None:
        return self._sop if raw_documents_equal(reference, self._case.sop) else None

    def state_json(self, binding: StateBinding) -> bytes | None:
        return (
            self._state[1]
            if self._state is not None and raw_documents_equal(binding, self._state[0])
            else None
        )

    def evidence_json(self, reference: EvidenceSourceRef) -> bytes | None:
        return self._evidence.get((reference.run_id, reference.evidence_id))

    def snapshot_json(self, identity: SnapshotIdentity) -> bytes | None:
        return (
            self._installed.snapshot_bytes
            if raw_documents_equal(identity, self._installed.document.snapshot)
            else None
        )

    def context_json(self, reference: RawDtContextRef) -> bytes | None:
        return self._raw_contexts.get(reference.context_id)

    def load_state(self, binding: StateBinding) -> object | None:
        return self.state_json(binding)

    def load_snapshot(self, reference: DtSnapshotRef) -> object | None:
        expected = snapshot_ref(self._installed.document.snapshot)
        return self._installed.snapshot_bytes if raw_documents_equal(reference, expected) else None

    def load_context(self, reference: DtContextArtifactRef) -> object | None:
        return self._state_contexts.get(reference.context_id)

    def retain_raw(self, context: RawDtContext) -> RawDtContextRef:
        self._raw_contexts[context.context_id] = context.model_dump_json().encode()
        return raw_context_reference(context)

    def retain_state(self, context: DtContext) -> DtContextArtifactRef:
        self._state_contexts[context.context_id] = context.model_dump_json().encode()
        return DtContextArtifactRef(
            schema_id="dt_context",
            schema_version="1.0.0",
            context_id=context.context_id,
            artifact_hash=hash_dt_context(context),
        )


def snapshot_ref(identity: SnapshotIdentity) -> DtSnapshotRef:
    return DtSnapshotRef.model_validate(
        {
            "schema_id": "dt_snapshot",
            "schema_version": "1.0.0",
            "dt_snapshot_id": identity.dt_snapshot_id,
            "dt_snapshot_version": identity.dt_snapshot_version,
            "artifact_hash": {
                k: getattr(identity, k)
                for k in ("value", "hash_algorithm", "canonicalization_id", "projection_id")
            },
        }
    )


class ReplayReadPolicy:
    """Installed manifest scopes only. No request-provided grant or physical action policy."""

    def __init__(
        self,
        root: Path,
        case_index: int,
        expected_profile_sha256: str,
        run_id: str,
        raw_scope: RawEvidenceScope | None,
        state: StateBinding | None,
    ) -> None:
        installed = install_development_source_profile(root)
        if installed.original_profile_sha256 != expected_profile_sha256:
            raise RawSourceError(
                "PROFILE_SOURCE_MISMATCH", "owned profile changed after the replay plan was frozen"
            )
        self._case = installed.document.cases[case_index]
        self._run_id = run_id
        self._raw_scope = (
            RawEvidenceScope.model_validate(raw_scope) if raw_scope is not None else None
        )
        self._state = StateBinding.model_validate(state) if state is not None else None
        self._raw_recorded: dict[str, RawContextPermission] = {}
        self._state_recorded: dict[str, TrustedAccessContext] = {}

    def _scope(self, query: GraphQuery) -> GraphScope | None:
        selected = next(
            (
                item
                for item in self._case.location_queries
                if raw_documents_equal(item.query, query)
            ),
            None,
        )
        if selected is None:
            return None
        return GraphScope(
            bound_query=query,
            permitted_entity_ids=selected.permitted_entity_ids,
            permitted_relation_ids=selected.permitted_relation_ids,
            permitted_relation_types=("contains", "located_in"),
            permitted_attribute_ids=(),
            scope_complete=True,
        )

    def raw_authorize(self, request: RawContextQuery) -> RawContextPermission | None:
        checked = RawContextQuery.model_validate(request)
        if self._raw_scope is None or not raw_documents_equal(checked.scope, self._raw_scope):
            return None
        scope = self._scope(checked.query)
        if scope is None:
            return None
        grant = RawContextPermission(
            decision_id=self._run_id + "-" + checked.query.query_id,
            policy_id="dev8-profile-read-only",
            policy_version="r1",
            request=checked,
            access=scope,
        )
        self._raw_recorded[grant.decision_id] = grant
        return RawContextPermission.model_validate(grant)

    def raw_recorded(self, permission: RawContextPermission) -> RawContextPermission | None:
        actual = self._raw_recorded.get(permission.decision_id)
        return (
            RawContextPermission.model_validate(actual)
            if actual is not None and raw_documents_equal(permission, actual)
            else None
        )

    def state_authorize(self, query: ContextQuery) -> object | None:
        checked = ContextQuery.model_validate(query)
        if self._state is None or not raw_documents_equal(checked.state, self._state):
            return None
        scope = self._scope(checked.to_graph_query())
        if scope is None:
            return None
        projection = AccessScopeProjection(
            bound_query=BoundQuery.model_validate(
                {name: getattr(checked, name) for name in BoundQuery.model_fields}
            ),
            permitted_entity_ids=scope.permitted_entity_ids,
            permitted_relation_ids=scope.permitted_relation_ids,
            permitted_relation_types=scope.permitted_relation_types,
            permitted_attribute_ids=(),
            scope_complete=True,
        )
        identity = PermissionIdentity(
            caller_id="dev8-source-compatibility",
            decision_id=self._run_id + "-" + checked.query_id,
            policy_id="dev8-profile-read-only",
            policy_version="r1",
            scope_id="manifest-topology",
            scope_version="r1",
            scope_hash=hash_access_scope(projection),
        )
        access = TrustedAccessContext.model_validate(
            {**projection.model_dump(), "identity": identity}
        )
        self._state_recorded[identity.decision_id] = access
        return TrustedAccessContext.model_validate(access)

    def state_recorded(self, identity: PermissionIdentity, query: ContextQuery) -> object | None:
        actual = self._state_recorded.get(identity.decision_id)
        if actual is None or not raw_documents_equal(actual.identity, identity):
            return None
        if (
            self._state is None
            or not raw_documents_equal(query.state, self._state)
            or self._scope(query.to_graph_query()) is None
        ):
            return None
        return TrustedAccessContext.model_validate(actual)


class RawReplayPolicy:
    def __init__(self, owner: ReplayReadPolicy) -> None:
        self._owner = owner

    def authorize(self, request: RawContextQuery) -> RawContextPermission | None:
        return self._owner.raw_authorize(request)

    def resolve_recorded(self, permission: RawContextPermission) -> RawContextPermission | None:
        return self._owner.raw_recorded(permission)


class StateReplayPolicy:
    def __init__(self, owner: ReplayReadPolicy) -> None:
        self._owner = owner

    def authorize(self, query: ContextQuery) -> object | None:
        return self._owner.state_authorize(query)

    def resolve_recorded_permission(
        self, identity: PermissionIdentity, query: ContextQuery
    ) -> object | None:
        return self._owner.state_recorded(identity, query)
