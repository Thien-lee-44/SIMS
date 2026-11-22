"""Installed read-only synthetic topology authorization; no operator/physical grant."""

from hashlib import sha256

import rfc8785

from incident_platform.contracts.artifact_references import (
    ArtifactHash,
    DtContextArtifactRef,
    DtSnapshotRef,
    SopSourceRef,
)
from incident_platform.contracts.raw_evidence import raw_documents_equal
from incident_platform.digital_twin.context import hash_access_scope
from incident_platform.digital_twin.context_model import (
    AccessScopeProjection,
    BoundQuery,
    ContextQuery,
    DtContext,
    PermissionIdentity,
    TrustedAccessContext,
)
from incident_platform.digital_twin.loader import load_dt_snapshot_json
from incident_platform.digital_twin.query_model import GraphQuery, GraphScope, SnapshotIdentity
from incident_platform.digital_twin.raw_context import (
    RawContextPermission,
    RawContextQuery,
    RawDtContextRef,
)
from incident_platform.experiments.local_common_profile import PROFILE_ID, CaseSources
from incident_platform.sop.raw_sources import RawSopEvaluationRef
from incident_platform.state.binding import StateBinding


def snapshot_reference(identity: SnapshotIdentity) -> DtSnapshotRef:
    return DtSnapshotRef(
        schema_id="dt_snapshot",
        schema_version="1.0.0",
        dt_snapshot_id=identity.dt_snapshot_id,
        dt_snapshot_version=identity.dt_snapshot_version,
        artifact_hash=ArtifactHash.model_validate(
            {
                k: v
                for k, v in identity.model_dump().items()
                if k not in ("dt_snapshot_id", "dt_snapshot_version")
            }
        ),
    )


class SyntheticReadOwner:
    """Exact manifest targets and original synthetic graph; independently installed.

    Static policy intentionally grants read access to this synthetic graph only.
    Reconstructed recorded permission is checked against the same installed policy,
    not accepted from a stored permission flag. Changing this policy changes its ID.
    """

    def __init__(self, cases: dict[str, CaseSources], snapshot: bytes) -> None:
        self._cases = dict(cases)
        self._snapshot = bytes(snapshot)
        graph = load_dt_snapshot_json(snapshot)
        self._entities = tuple(e.entity_id for e in graph.entities)
        self._relations = tuple(
            r.relation_id for r in graph.relations if r.kind in ("contains", "located_in")
        )

    def graph_scope(self, incident_id: str, query: GraphQuery) -> GraphScope:
        case = self._cases.get(incident_id)
        if case is None or not raw_documents_equal(query, case.query):
            raise ValueError("query differs from installed incident topology selection")
        return GraphScope(
            bound_query=query,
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
        projection = AccessScopeProjection(
            bound_query=BoundQuery.model_validate(
                {k: getattr(checked, k) for k in BoundQuery.model_fields}
            ),
            **scope.model_dump(exclude={"bound_query"}),
        )
        identity = PermissionIdentity(
            caller_id=PROFILE_ID,
            decision_id="read-"
            + sha256(rfc8785.dumps(checked.model_dump(mode="json"))).hexdigest(),
            policy_id="local-engineering-synthetic-topology-read",
            policy_version="r1",
            scope_id="manifest-location-queries",
            scope_version="r1",
            scope_hash=hash_access_scope(projection),
        )
        return TrustedAccessContext(**projection.model_dump(), identity=identity)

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
            + sha256(rfc8785.dumps(checked.model_dump(mode="json"))).hexdigest(),
            policy_id="local-engineering-synthetic-topology-read",
            policy_version="r1",
            request=checked,
            access=scope,
        )


class RawReadPolicy:
    def __init__(self, owner: SyntheticReadOwner) -> None:
        self._owner = owner

    def authorize(self, request: RawContextQuery) -> RawContextPermission | None:
        return self._owner.raw_authorize(request)

    def resolve_recorded(self, permission: RawContextPermission) -> RawContextPermission | None:
        actual = self._owner.raw_authorize(permission.request)
        return actual if actual is not None and raw_documents_equal(actual, permission) else None


class LocalSources:
    """Original file owners plus actual context retention, never an archive importer."""

    def __init__(
        self, case: CaseSources, snapshot: bytes, state: tuple[StateBinding, bytes] | None = None
    ) -> None:
        self._case, self._snapshot, self._state = case, bytes(snapshot), state
        self.contexts: dict[str, DtContext] = {}

    def sop_json(self, reference: SopSourceRef) -> bytes | None:
        return self._case.sop_bytes if raw_documents_equal(reference, self._case.sop_ref) else None

    def evaluation_json(self, reference: RawSopEvaluationRef) -> bytes | None:
        # RawToolApplication owns actual candidates separately, never this source owner.
        return None

    def snapshot_json(self, identity: SnapshotIdentity) -> bytes | None:
        return self._snapshot if raw_documents_equal(identity, self._case.query.snapshot) else None

    def context_json(self, reference: RawDtContextRef) -> bytes | None:
        # RawToolApplication retains its actual contexts; original files contain none.
        return None

    def load_snapshot(self, reference: DtSnapshotRef) -> object | None:
        return (
            self._snapshot
            if raw_documents_equal(reference, snapshot_reference(self._case.query.snapshot))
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

    def retain(self, context: DtContext) -> None:
        checked = DtContext.model_validate(context)
        prior = self.contexts.get(checked.context_id)
        if prior is not None and not raw_documents_equal(prior, checked):
            raise ValueError("context identity cannot be overwritten")
        self.contexts[checked.context_id] = checked
