"""Set up the read-only sources and access rules for test case checks."""

from pathlib import Path

from incident_platform.contracts.artifact_references import DtContextArtifactRef, MapReference
from incident_platform.contracts.raw_evidence import (
    PROFILE_SOURCE_MISMATCH,
    RawEvidenceScope,
    RawSelectionKey,
    RawSourceError,
    SelectedEvidence,
    raw_documents_equal,
)
from incident_platform.digital_twin.context import hash_access_scope, hash_dt_context
from incident_platform.digital_twin.context_model import (
    AccessScopeHashInput,
    ContextQuery,
    DtContext,
    PermissionIdentity,
    StateMapQuery,
    TrustedAccessContext,
)
from incident_platform.digital_twin.query_model import GraphQuery, GraphScope, MapIdentity
from incident_platform.digital_twin.raw_context import (
    RawContextPermission,
    RawContextQuery,
    RawDtContext,
    RawDtContextRef,
    raw_context_reference,
)
from incident_platform.sop.evaluation_sources import EvidenceSourceRef
from incident_platform.sop.location_definition import CaseProcedureRef
from incident_platform.sop.source_profile import (
    install_case_sources,
)
from incident_platform.state.binding import StateBinding


class ScenarioEvidenceReader:
    """Keep the normalized bytes from the original ingestion records."""

    def __init__(self, key: RawSelectionKey, records: tuple[bytes, ...]) -> None:
        self._key, self._records = RawSelectionKey.model_validate(key), tuple(records)

    def resolve_selection(self, key: RawSelectionKey) -> SelectedEvidence | None:
        return (
            SelectedEvidence(self._key, self._records)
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
        installed = install_case_sources(root)
        if installed.original_profile_sha256 != expected_profile_sha256:
            raise RawSourceError(
                PROFILE_SOURCE_MISMATCH, "The source settings changed after case preparation."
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

    def sop_json(self, reference: CaseProcedureRef) -> bytes | None:
        return self._sop if raw_documents_equal(reference, self._case.sop) else None

    def state_json(self, binding: StateBinding) -> bytes | None:
        return (
            self._state[1]
            if self._state is not None and raw_documents_equal(binding, self._state[0])
            else None
        )

    def evidence_json(self, reference: EvidenceSourceRef) -> bytes | None:
        return self._evidence.get((reference.run_id, reference.evidence_id))

    def map_json(self, identity: MapIdentity) -> bytes | None:
        return (
            self._installed.map_bytes
            if raw_documents_equal(identity, self._installed.document.map_ref)
            else None
        )

    def context_json(self, reference: RawDtContextRef) -> bytes | None:
        return self._raw_contexts.get(reference.context_id)

    def load_state(self, binding: StateBinding) -> object | None:
        return self.state_json(binding)

    def load_map(self, reference: MapReference) -> object | None:
        expected = map_reference(self._installed.document.map_ref)
        return self._installed.map_bytes if raw_documents_equal(reference, expected) else None

    def load_context(self, reference: DtContextArtifactRef) -> object | None:
        return self._state_contexts.get(reference.context_id)

    def save_raw_context(self, context: RawDtContext) -> RawDtContextRef:
        self._raw_contexts[context.context_id] = context.model_dump_json().encode()
        return raw_context_reference(context)

    def save_state_context(self, context: DtContext) -> DtContextArtifactRef:
        self._state_contexts[context.context_id] = context.model_dump_json().encode()
        return DtContextArtifactRef(
            schema_id="dt_context",
            context_id=context.context_id,
            artifact_hash=hash_dt_context(context),
        )


def map_reference(identity: MapIdentity) -> MapReference:
    return MapReference.model_validate(
        {
            "schema_id": "building_map",
            "map_id": identity.map_id,
            "map_revision": identity.map_revision,
            "artifact_hash": {
                k: getattr(identity, k)
                for k in ("value", "hash_algorithm", "json_format", "hash_fields")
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
        installed = install_case_sources(root)
        if installed.original_profile_sha256 != expected_profile_sha256:
            raise RawSourceError(
                PROFILE_SOURCE_MISMATCH, "The source settings changed after case preparation."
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
            allowed_query=query,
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
            policy_id="read_case_sources",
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
        scope_fields = AccessScopeHashInput(
            allowed_query=StateMapQuery.model_validate(
                {name: getattr(checked, name) for name in StateMapQuery.model_fields}
            ),
            permitted_entity_ids=scope.permitted_entity_ids,
            permitted_relation_ids=scope.permitted_relation_ids,
            permitted_relation_types=scope.permitted_relation_types,
            permitted_attribute_ids=(),
            scope_complete=True,
        )
        identity = PermissionIdentity(
            caller_id="case-source-check",
            decision_id=self._run_id + "-" + checked.query_id,
            policy_id="read_case_sources",
            scope_id="case_map_scope",
            scope_hash=hash_access_scope(scope_fields),
        )
        access = TrustedAccessContext.model_validate(
            {**scope_fields.model_dump(), "identity": identity}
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
    def __init__(self, read_policy: ReplayReadPolicy) -> None:
        self._read_policy = read_policy

    def authorize(self, request: RawContextQuery) -> RawContextPermission | None:
        return self._read_policy.raw_authorize(request)

    def resolve_recorded(self, permission: RawContextPermission) -> RawContextPermission | None:
        return self._read_policy.raw_recorded(permission)


class StateReplayPolicy:
    def __init__(self, read_policy: ReplayReadPolicy) -> None:
        self._read_policy = read_policy

    def authorize(self, query: ContextQuery) -> object | None:
        return self._read_policy.state_authorize(query)

    def resolve_recorded_permission(
        self, identity: PermissionIdentity, query: ContextQuery
    ) -> object | None:
        return self._read_policy.state_recorded(identity, query)
