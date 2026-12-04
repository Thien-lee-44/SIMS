"""Current proof coverage is opt-in; historical hashes and grants stay original."""

from collections.abc import Callable

import pytest
from test_digital_twin_context import Environment, _access, _environment

from incident_platform.contracts.map_check_codes import DT_PERMISSION_DENIED
from incident_platform.digital_twin.context import DtContextValidationError
from incident_platform.digital_twin.context_model import (
    AccessScopeHashInput,
    DtContext,
    TrustedAccessContext,
)
from incident_platform.digital_twin.context_service import ContextService
from incident_platform.digital_twin.map_hash import dt_map_hash_bytes
from incident_platform.persistence.observation_records import SourceObservationReceipt
from incident_platform.persistence.observation_view import VerifiedObservationView
from incident_platform.state.json_bytes import incident_state_json_bytes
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
    return _access(AccessScopeHashInput.model_validate(value), decision_id="renewed-current-decision")


def build_observation_view(env: Environment, context: DtContext) -> VerifiedObservationView:
    reference = env.sources.save_context(context)
    return VerifiedObservationView(
        receipts=(SourceObservationReceipt("sample-read-permission", env.query.state, reference, context, b"fixture"),),
        basis=env.query.state, state=incident_state_json_bytes(parse_incident_state(env.sources.state)),
        map_bytes_by_revision={(env.building_map.map_id, env.building_map.map_revision):dt_map_hash_bytes(env.building_map)},
        readers=(), position="current", policy=env.policy,
        clock=lambda: "2026-10-24T03:00:10Z", new_context_id=lambda: "unused")


@pytest.mark.parametrize("entry", ["explicit", "installed", "saved-context-view"])
@pytest.mark.parametrize("narrow", ["entities", "relations", "attributes", "relation-types", "complete"])
def test_current_material_rejects_narrowed_proof_not_just_query_target(entry: str, narrow: str) -> None:
    env = _environment(selected_attribute_ids=("sample",))
    saved = env.service.retrieve(env.query)
    reference = env.sources.save_context(saved)
    view = build_observation_view(env, saved)
    restrictions: dict[str, dict[str, object]] = {
        "entities": {"permitted_entity_ids": ("asset-1",)},
        "relations": {"permitted_relation_ids": ()},
        "attributes": {"permitted_attribute_ids": ()},
        "relation-types": {"permitted_relation_types": ()},
        "complete": {"scope_complete": False},
    }
    env.policy.access = grant(env, **restrictions[narrow])
    # Default verification is historical, not a claim of current consumption rights.
    assert env.service.check_saved_context(reference) == saved
    if entry == "explicit":
        consume: Callable[[object], DtContext] = env.service.check_current_context
    elif entry == "installed":
        consume = current_service(env).check_saved_context
    else:
        assert view.context_service is not None
        consume = view.context_service.check_saved_context
    with pytest.raises(DtContextValidationError) as failure:
        consume(reference)
    assert any(v.code == DT_PERMISSION_DENIED for v in failure.value.violations)
    assert env.service.check_saved_context(reference) == saved


@pytest.mark.parametrize("broader", [False, True])
def test_renewed_or_broader_current_grant_keeps_original_artifact(broader: bool) -> None:
    env = _environment()
    saved = env.service.retrieve(env.query)
    reference = env.sources.save_context(saved)
    changes: dict[str, object] = {}
    if broader:
        assert isinstance(env.policy.access, TrustedAccessContext)
        changes = {"permitted_entity_ids": (*env.policy.access.permitted_entity_ids, "additional-entity"),
                   "permitted_relation_ids": (*env.policy.access.permitted_relation_ids, "additional-relation"),
                   "permitted_attribute_ids": (*env.policy.access.permitted_attribute_ids, "additional-attribute")}
    env.policy.access = grant(env, **changes)
    assert env.policy.access.identity != saved.permission
    actual = current_service(env).check_saved_context(reference)
    assert actual == saved and actual.permission == saved.permission
    assert env.sources.save_context(actual) == reference


def test_current_denial_precedes_graph_source_reads() -> None:
    env = _environment()
    saved = env.service.retrieve(env.query)
    reference = env.sources.save_context(saved)
    env.sources.calls.clear()
    env.policy.current_denied = True
    with pytest.raises(DtContextValidationError):
        current_service(env).check_saved_context(reference)
    assert env.sources.calls == ["context"]
    assert env.service.check_saved_context(reference) == saved


@pytest.mark.parametrize("callback", ["source", "recorded-policy"])
def test_callback_time_current_scope_drift_cannot_publish_old_material(
    callback: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = _environment()
    saved = env.service.retrieve(env.query)
    reference = env.sources.save_context(saved)
    service = current_service(env)
    narrow = grant(env, permitted_entity_ids=("asset-1",), permitted_relation_ids=(), scope_complete=False)
    if callback == "source":
        original = env.sources.load_map

        def source(selector: object) -> object:
            result = original(selector)
            env.policy.access = narrow
            return result

        monkeypatch.setattr(env.sources, "load_map", source)
    else:
        original_policy = env.policy.resolve_recorded_permission

        def policy(identity: object, query: object) -> object:
            result = original_policy(identity, query)
            env.policy.access = narrow
            service._require_current_access = False  # the check reads this setting before callbacks
            return result

        monkeypatch.setattr(env.policy, "resolve_recorded_permission", policy)
    with pytest.raises(DtContextValidationError) as denied:
        service.check_saved_context(reference)
    assert [issue.code for issue in denied.value.violations] == [DT_PERMISSION_DENIED]


def test_sop_recheck_requires_access_to_the_full_digital_twin_context(monkeypatch: pytest.MonkeyPatch) -> None:
    from sop_evaluation_test_setup import setup
    from test_sop_use_of_digital_twin import Environment as SopEnvironment
    from test_sop_use_of_digital_twin import catalog, evaluate, sop

    from incident_platform.persistence.observations import _verify_sop

    sources, state, inp = setup([], sop=sop())
    env = SopEnvironment()
    reference = env.context(state)
    selection = catalog(inp, env, (reference,))
    evaluation = evaluate(sources, state, selection, env)
    saved = env.service.check_saved_context(reference)
    original = env.policy.by_query[saved.query.query_id]
    assert isinstance(original, TrustedAccessContext)
    value = original.model_dump(mode="json")
    value.pop("identity")
    value["scope_complete"] = False
    env.policy.by_query[saved.query.query_id] = _access(AccessScopeHashInput.model_validate(value),
                                                         decision_id="new-incomplete")
    service = ContextService(sources=env.sources, policy=env.policy, require_current_access=True,
                             clock=lambda: "2026-10-24T03:00:10Z", new_context_id=lambda: "unused")
    monkeypatch.setattr("incident_platform.persistence.observations.observed_context_service", lambda *args: service)
    with pytest.raises(DtContextValidationError):
        _verify_sop(None, parse_incident_state(state), evaluation, sources, object())
    assert env.service.check_saved_context(reference) == saved


def test_original_incomplete_proof_can_still_be_read_under_matching_current_scope() -> None:
    env = _environment(complete=False)
    saved = env.service.retrieve(env.query)
    assert not saved.scope_complete
    reference = env.sources.save_context(saved)
    env.policy.access = grant(env)
    assert current_service(env).check_saved_context(reference) == saved
