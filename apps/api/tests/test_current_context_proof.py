"""Current proof coverage is opt-in; historical hashes and grants stay original."""

from collections.abc import Callable

import pytest
from test_digital_twin_context import Environment, _access, _environment

from incident_platform.digital_twin.canonical import canonical_dt_snapshot_bytes
from incident_platform.digital_twin.context import DtContextValidationError
from incident_platform.digital_twin.context_model import (
    AccessScopeProjection,
    DtContext,
    TrustedAccessContext,
)
from incident_platform.digital_twin.context_service import ContextService
from incident_platform.persistence.observation_records import SourceObservationReceipt
from incident_platform.persistence.observation_view import VerifiedObservationView
from incident_platform.state.canonical import canonical_incident_state_bytes
from incident_platform.state.loader import parse_incident_state


def current_service(env: Environment) -> ContextService:
    return ContextService(sources=env.sources, policy=env.policy,
        clock=lambda: "2026-10-24T03:00:10Z", new_context_id=lambda: "unused",
        require_current_access=True)


def grant(env: Environment, **changes: object) -> TrustedAccessContext:
    assert isinstance(env.policy.recorded, TrustedAccessContext)
    value = env.policy.recorded.model_dump(mode="json")
    value.pop("identity")
    value.update(changes)
    return _access(AccessScopeProjection.model_validate(value), decision_id="renewed-current-decision")


def owned_view(env: Environment, context: DtContext) -> VerifiedObservationView:
    reference = env.sources.retain(context)
    return VerifiedObservationView(
        receipts=(SourceObservationReceipt("fixture-owned", env.query.state, reference, context, b"fixture"),),
        basis=env.query.state, state=canonical_incident_state_bytes(parse_incident_state(env.sources.state)),
        snapshots={(env.snapshot.dt_snapshot_id, env.snapshot.dt_snapshot_version):canonical_dt_snapshot_bytes(env.snapshot)},
        readers=(), position="current", policy=env.policy,
        clock=lambda: "2026-10-24T03:00:10Z", new_context_id=lambda: "unused")


@pytest.mark.parametrize("entry", ["explicit", "installed", "owned-view"])
@pytest.mark.parametrize("narrow", ["entities", "relations", "attributes", "relation-types", "complete"])
def test_current_material_rejects_narrowed_proof_not_just_query_target(entry: str, narrow: str) -> None:
    env = _environment(selected_attribute_ids=("sample",))
    retained = env.service.retrieve(env.query)
    reference = env.sources.retain(retained)
    view = owned_view(env, retained)
    restrictions: dict[str, dict[str, object]] = {
        "entities": {"permitted_entity_ids": ("asset-1",)},
        "relations": {"permitted_relation_ids": ()},
        "attributes": {"permitted_attribute_ids": ()},
        "relation-types": {"permitted_relation_types": ()},
        "complete": {"scope_complete": False},
    }
    env.policy.access = grant(env, **restrictions[narrow])
    # Default verification is historical, not a claim of current consumption rights.
    assert env.service.verify_retained(reference) == retained
    if entry == "explicit":
        consume: Callable[[object], DtContext] = env.service.verify_retained_current
    elif entry == "installed":
        consume = current_service(env).verify_retained
    else:
        assert view.context_service is not None
        consume = view.context_service.verify_retained
    with pytest.raises(DtContextValidationError) as failure:
        consume(reference)
    assert any(v.code == "DT_PERMISSION_DENIED" for v in failure.value.violations)
    assert env.service.verify_retained(reference) == retained


@pytest.mark.parametrize("broader", [False, True])
def test_renewed_or_broader_current_grant_preserves_original_artifact(broader: bool) -> None:
    env = _environment()
    retained = env.service.retrieve(env.query)
    reference = env.sources.retain(retained)
    changes: dict[str, object] = {}
    if broader:
        assert isinstance(env.policy.access, TrustedAccessContext)
        changes = {"permitted_entity_ids": (*env.policy.access.permitted_entity_ids, "additional-entity"),
                   "permitted_relation_ids": (*env.policy.access.permitted_relation_ids, "additional-relation"),
                   "permitted_attribute_ids": (*env.policy.access.permitted_attribute_ids, "additional-attribute")}
    env.policy.access = grant(env, **changes)
    assert env.policy.access.identity != retained.permission
    actual = current_service(env).verify_retained(reference)
    assert actual == retained and actual.permission == retained.permission
    assert env.sources.retain(actual) == reference


def test_current_denial_precedes_graph_source_reads() -> None:
    env = _environment()
    retained = env.service.retrieve(env.query)
    reference = env.sources.retain(retained)
    env.sources.calls.clear()
    env.policy.current_denied = True
    with pytest.raises(DtContextValidationError):
        current_service(env).verify_retained(reference)
    assert env.sources.calls == ["context"]
    assert env.service.verify_retained(reference) == retained


@pytest.mark.parametrize("callback", ["source", "recorded-policy"])
def test_callback_time_current_scope_drift_cannot_publish_old_material(
    callback: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = _environment()
    retained = env.service.retrieve(env.query)
    reference = env.sources.retain(retained)
    service = current_service(env)
    narrow = grant(env, permitted_entity_ids=("asset-1",), permitted_relation_ids=(), scope_complete=False)
    if callback == "source":
        original = env.sources.load_snapshot

        def source(selector: object) -> object:
            result = original(selector)
            env.policy.access = narrow
            return result

        monkeypatch.setattr(env.sources, "load_snapshot", source)
    else:
        original_policy = env.policy.resolve_recorded_permission

        def policy(identity: object, query: object) -> object:
            result = original_policy(identity, query)
            env.policy.access = narrow
            service._require_current_access = False  # mode was captured before callbacks
            return result

        monkeypatch.setattr(env.policy, "resolve_recorded_permission", policy)
    with pytest.raises(DtContextValidationError, match="inspection violation"):
        service.verify_retained(reference)


def test_owned_sop_reverification_checks_current_coverage_of_whole_context(monkeypatch: pytest.MonkeyPatch) -> None:
    from sop_engine_fixtures import setup
    from test_sop_dt_adapter import Environment as SopEnvironment
    from test_sop_dt_adapter import catalog, evaluate, sop

    from incident_platform.persistence.observations import _verify_sop

    sources, state, inp = setup([], sop=sop())
    env = SopEnvironment()
    reference = env.context(state)
    selection = catalog(inp, env, (reference,))
    evaluation = evaluate(sources, state, selection, env)
    retained = env.service.verify_retained(reference)
    original = env.policy.by_query[retained.query.query_id]
    assert isinstance(original, TrustedAccessContext)
    value = original.model_dump(mode="json")
    value.pop("identity")
    value["scope_complete"] = False
    env.policy.by_query[retained.query.query_id] = _access(AccessScopeProjection.model_validate(value),
                                                         decision_id="new-incomplete")
    service = ContextService(sources=env.sources, policy=env.policy, require_current_access=True,
                             clock=lambda: "2026-10-24T03:00:10Z", new_context_id=lambda: "unused")
    monkeypatch.setattr("incident_platform.persistence.observations._context_service", lambda *args: service)
    with pytest.raises(DtContextValidationError):
        _verify_sop(None, parse_incident_state(state), evaluation, sources, object())
    assert env.service.verify_retained(reference) == retained


def test_original_incomplete_proof_can_still_be_read_under_matching_current_scope() -> None:
    env = _environment(complete=False)
    retained = env.service.retrieve(env.query)
    assert not retained.scope_complete
    reference = env.sources.retain(retained)
    env.policy.access = grant(env)
    assert current_service(env).verify_retained(reference) == retained
