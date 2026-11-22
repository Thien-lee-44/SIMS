"""Selector isolation; synthetic source ports do not claim PostgreSQL durability."""

import pytest
from test_digital_twin_context import _access, _environment

from incident_platform.contracts.artifact_references import DtContextArtifactRef, DtSnapshotRef
from incident_platform.digital_twin.canonical import canonical_dt_snapshot_bytes
from incident_platform.digital_twin.context import DtContextValidationError
from incident_platform.digital_twin.context_model import (
    AccessScopeProjection,
    BoundQuery,
    ContextQuery,
    PermissionIdentity,
    TrustedAccessContext,
)
from incident_platform.persistence.observation_records import SourceObservationReceipt
from incident_platform.persistence.observation_view import VerifiedObservationView
from incident_platform.state.binding import StateBinding
from incident_platform.state.canonical import canonical_incident_state_bytes
from incident_platform.state.loader import parse_incident_state


def room_grant(query: ContextQuery) -> TrustedAccessContext:
    return _access(
        AccessScopeProjection(
            bound_query=BoundQuery.model_validate(
                {name: getattr(query, name) for name in BoundQuery.model_fields}
            ),
            permitted_entity_ids=("room-1",),
            permitted_relation_ids=(),
            permitted_relation_types=query.relation_types,
            permitted_attribute_ids=query.selected_attribute_ids,
            scope_complete=False,
        )
    )


@pytest.mark.parametrize("entry", ["current", "retrieve", "owned_view"])
@pytest.mark.parametrize("substitute_grant", [False, True])
def test_current_permission_callback_cannot_rebind_original_target(
    entry: str,
    substitute_grant: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = _environment()
    original = env.service.retrieve(env.query)
    reference = env.sources.retain(original)
    original_grant = env.policy.access
    assert isinstance(original_grant, TrustedAccessContext)
    view = VerifiedObservationView(
        receipts=(
            SourceObservationReceipt("synthetic-owned", env.query.state, reference, original, b""),
        ),
        basis=env.query.state,
        state=canonical_incident_state_bytes(parse_incident_state(env.sources.state)),
        snapshots={
            (
                env.snapshot.dt_snapshot_id,
                env.snapshot.dt_snapshot_version,
            ): canonical_dt_snapshot_bytes(env.snapshot)
        },
        readers=(),
        position="current",
        policy=env.policy,
        clock=lambda: "2026-10-24T03:00:10Z",
        new_context_id=lambda: "synthetic-context",
    )

    def authorize(query: ContextQuery) -> object:
        assert query.target_entity_id == "asset-1"
        object.__setattr__(query, "target_entity_id", "room-1")
        return room_grant(query) if substitute_grant else original_grant

    monkeypatch.setattr(env.policy, "authorize", authorize)

    def consume() -> object:
        if entry == "current":
            return env.service.check_current_access(env.query)
        if entry == "retrieve":
            return env.service.retrieve(env.query)
        assert view.context_service is not None
        return view.context_service.verify_retained(reference)

    if substitute_grant:
        with pytest.raises(DtContextValidationError) as denied:
            consume()
        assert any(v.code == "UNTRUSTED_DT_PERMISSION" for v in denied.value.violations)
    else:
        result = consume()
        if isinstance(result, TrustedAccessContext):
            assert result.bound_query.target_entity_id == "asset-1"
        else:
            assert result == original
    assert env.query.target_entity_id == original.query.target_entity_id == "asset-1"


@pytest.mark.parametrize("substitute_grant", [False, True])
def test_recorded_permission_selector_does_not_alias_retained_original(
    substitute_grant: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = _environment()
    original = env.service.retrieve(env.query)
    reference = env.sources.retain(original)
    original_grant = env.policy.recorded

    def resolve(identity: PermissionIdentity, query: ContextQuery) -> object:
        object.__setattr__(query, "target_entity_id", "room-1")
        object.__setattr__(identity, "decision_id", "changed")
        return room_grant(query) if substitute_grant else original_grant

    monkeypatch.setattr(env.policy, "resolve_recorded_permission", resolve)
    if substitute_grant:
        with pytest.raises(DtContextValidationError):
            env.service.verify_retained(reference)
    else:
        assert env.service.verify_retained(reference) == original


def test_source_callbacks_receive_detached_context_state_and_snapshot_selectors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = _environment()
    original = env.service.retrieve(env.query)
    reference = env.sources.retain(original)
    load_context, load_state, load_snapshot = (
        env.sources.load_context,
        env.sources.load_state,
        env.sources.load_snapshot,
    )

    def context(selector: DtContextArtifactRef) -> object:
        result = load_context(selector)
        object.__setattr__(selector, "context_id", "changed-context")
        return result

    def state(selector: StateBinding) -> object:
        result = load_state(selector)
        object.__setattr__(selector, "state_version", 123)
        return result

    def snapshot(selector: DtSnapshotRef) -> object:
        result = load_snapshot(selector)
        object.__setattr__(selector.artifact_hash, "value", "0" * 64)
        return result

    monkeypatch.setattr(env.sources, "load_context", context)
    monkeypatch.setattr(env.sources, "load_state", state)
    monkeypatch.setattr(env.sources, "load_snapshot", snapshot)
    assert env.service.verify_retained(reference) == original
    assert env.service.retrieve(env.query) == original
    assert reference.context_id == original.context_id


def test_retained_source_callback_cannot_substitute_reference_and_matching_other_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = _environment()
    original = env.service.retrieve(env.query)
    reference = env.sources.retain(original)
    other = _environment(target_entity_id="room-1")
    monkeypatch.setattr(other.service, "_new_context_id", lambda: "other-context")
    replacement = other.service.retrieve(other.query)
    replacement_ref = other.sources.retain(replacement)

    def load(selector: DtContextArtifactRef) -> object:
        object.__setattr__(selector, "context_id", replacement_ref.context_id)
        object.__setattr__(selector, "artifact_hash", replacement_ref.artifact_hash)
        return replacement

    monkeypatch.setattr(env.sources, "load_context", load)
    env.policy.recorded = other.policy.recorded
    with pytest.raises(DtContextValidationError):
        env.service.verify_retained(reference)
    assert reference.context_id == original.context_id
