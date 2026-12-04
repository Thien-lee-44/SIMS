"""Check permissions for new and saved location results separately."""

from collections.abc import Callable

import pytest
from location_sop_test_setup import Environment
from test_digital_twin_context import _access

from incident_platform.contracts.procedure_applicability import SOP_APPLIES
from incident_platform.contracts.raw_evidence import RawSourceError
from incident_platform.digital_twin.context import DtContextValidationError
from incident_platform.digital_twin.context_interfaces import ContextAccessDenied
from incident_platform.digital_twin.context_model import AccessScopeHashInput, ContextQuery
from incident_platform.digital_twin.raw_context import RawContextPermission, RawContextQuery
from incident_platform.sop.location_evaluation_io import case_evaluation_reference

DENIALS = (RawSourceError, DtContextValidationError, ContextAccessDenied)


def consumer(env: Environment, representation: str, saved: bool) -> Callable[[], object]:
    result = env.evaluate(representation)
    env.source_reader.evaluations[result.evaluation_id] = result.model_dump_json().encode()
    if saved:
        return lambda: getattr(env, representation).check_saved_context(
            case_evaluation_reference(result), env.source_reader
        )
    return lambda: env.evaluate(representation)


@pytest.mark.parametrize("representation", ["raw", "state"])
@pytest.mark.parametrize("saved", [False, True])
@pytest.mark.parametrize("which", ["current", "recorded"])
def test_revoked_permission_blocks_new_and_saved_assessments(
    representation: str, saved: bool, which: str
) -> None:
    env = Environment()
    invoke = consumer(env, representation, saved)
    if representation == "raw":
        policy = env.raw_env.policy
        if which == "current":
            historical = policy.historical
            policy.current = None
            assert policy.historical == historical
        else:
            policy.historical = None
    elif which == "current":
        historical = env.state_env.policy.recorded
        env.state_env.policy.current_denied = True
        assert env.state_env.policy.recorded == historical
    else:
        env.state_env.policy.recorded = None
    with pytest.raises(DENIALS):
        invoke()


@pytest.mark.parametrize("representation", ["raw", "state"])
@pytest.mark.parametrize(
    "field",
    [
        "permitted_entity_ids",
        "permitted_relation_ids",
        "permitted_relation_types",
        "scope_complete",
    ],
)
def test_current_grant_must_cover_saved_topology(representation: str, field: str) -> None:
    env = Environment()
    invoke = consumer(env, representation, True)
    if representation == "raw":
        grant = env.raw_env.policy.current
        assert grant is not None
        data = grant.model_dump()
        data["access"][field] = False if field == "scope_complete" else []
        env.raw_env.policy.current = RawContextPermission.model_validate(data)
    else:
        access = env.state_env.policy.access
        assert access is not None
        data = AccessScopeHashInput.model_validate(
            {name: getattr(access, name) for name in AccessScopeHashInput.model_fields}
        ).model_dump()
        data[field] = False if field == "scope_complete" else []
        env.state_env.policy.access = _access(AccessScopeHashInput.model_validate(data))
    with pytest.raises(DENIALS):
        invoke()


@pytest.mark.parametrize("representation", ["raw", "state"])
@pytest.mark.parametrize("malicious", [False, True])
def test_current_policy_callbacks_cannot_replace_expected_request(
    representation: str, malicious: bool
) -> None:
    env = Environment()
    invoke = consumer(env, representation, True)
    before = getattr(env, representation + "_selection").model_dump_json()
    if representation == "raw":
        original = env.raw_env.policy.current
        assert original is not None

        def raw_policy(request: RawContextQuery) -> RawContextPermission:
            object.__setattr__(request.query, "as_of", "2026-10-24T03:00:01.000000Z")
            if not malicious:
                return original
            data = original.model_dump()
            data["request"] = request.model_dump()
            data["access"]["allowed_query"] = request.query.model_dump()
            return RawContextPermission.model_validate(data)

        env.raw_env.policy.authorize = raw_policy
    else:
        original_access = env.state_env.policy.access
        assert original_access is not None

        def state_policy(query: ContextQuery) -> object:
            object.__setattr__(query, "target_entity_id", "room-1")
            if not malicious:
                return original_access
            data = AccessScopeHashInput.model_validate(
                {
                    name: getattr(original_access, name)
                    for name in AccessScopeHashInput.model_fields
                }
            ).model_dump()
            data["allowed_query"]["target_entity_id"] = "room-1"
            return _access(AccessScopeHashInput.model_validate(data))

        env.state_env.policy.authorize = state_policy
    if malicious:
        with pytest.raises(DENIALS):
            invoke()
    else:
        result = invoke()
        assert result.steps[0].applicability == SOP_APPLIES
    assert getattr(env, representation + "_selection").model_dump_json() == before


@pytest.mark.parametrize("representation", ["raw", "state"])
def test_new_current_decision_does_not_need_to_equal_historical_receipt(
    representation: str,
) -> None:
    env = Environment()
    invoke = consumer(env, representation, True)
    if representation == "raw":
        grant = env.raw_env.policy.current
        assert grant is not None
        data = grant.model_dump()
        data["decision_id"] = "current-new"
        env.raw_env.policy.current = RawContextPermission.model_validate(data)
    else:
        original = env.state_env.policy.access
        assert original is not None
        access_fields = AccessScopeHashInput.model_validate(
            {name: getattr(original, name) for name in AccessScopeHashInput.model_fields}
        )
        env.state_env.policy.access = _access(access_fields, decision_id="current-new")
    assert invoke().steps[0].applicability == SOP_APPLIES


@pytest.mark.parametrize("representation", ["raw", "state"])
def test_current_attribute_scope_is_not_inferred_from_historical_permission(
    representation: str,
) -> None:
    env = Environment(selected_attribute_ids=("sample",))
    invoke = consumer(env, representation, True)
    if representation == "raw":
        grant = env.raw_env.policy.current
        assert grant is not None
        data = grant.model_dump()
        data["access"]["permitted_attribute_ids"] = []
        env.raw_env.policy.current = RawContextPermission.model_validate(data)
    else:
        original = env.state_env.policy.access
        assert original is not None
        data = AccessScopeHashInput.model_validate(
            {name: getattr(original, name) for name in AccessScopeHashInput.model_fields}
        ).model_dump()
        data["permitted_attribute_ids"] = []
        env.state_env.policy.access = _access(AccessScopeHashInput.model_validate(data))
    with pytest.raises(DENIALS):
        invoke()


@pytest.mark.parametrize("part", ["scope", "allowed_query"])
def test_raw_current_permission_requires_exact_raw_scope_and_full_query(part: str) -> None:
    env = Environment()
    invoke = consumer(env, "raw", True)
    grant = env.raw_env.policy.current
    assert grant is not None
    data = grant.model_dump()
    if part == "scope":
        data["request"]["scope"]["selection"]["incident_id"] = "different"
    else:
        data["access"]["allowed_query"]["max_nodes"] += 1
    env.raw_env.policy.current = RawContextPermission.model_validate(data)
    with pytest.raises(RawSourceError, match="binds another request"):
        invoke()
