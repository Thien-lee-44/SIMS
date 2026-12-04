"""Check context results and access with test sources and permissions."""

import json
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
from typing import cast

import pytest
from pydantic import BaseModel, ValidationError
from sop_evaluation_test_data import sample_state_with_evidence
from test_saved_digital_twin_map import _document, _entities, _entity, _relation, _relations

from incident_platform.contracts import artifact_references as neutral
from incident_platform.contracts.errors import (
    INVALID_JSON_VALUE,
    INVALID_UNICODE,
    ArtifactRejectedError,
    violations_from_pydantic,
)
from incident_platform.contracts.map_check_codes import (
    AMBIGUOUS_LOCATION,
    DEPTH_INSUFFICIENT,
    DT_IDENTITY_MISMATCH,
    DT_PERMISSION_DENIED,
    DT_RESULT_MISMATCH,
    MISSING_ATTRIBUTE,
    MISSING_LOCATION,
    MISSING_TARGET,
    SCOPE_INCOMPLETE,
    UNKNOWN_ATTRIBUTE,
    UNTRUSTED_DT_PERMISSION,
)
from incident_platform.contracts.reply_check_codes import INVALID_DT_REFERENCE
from incident_platform.contracts.strict_json import (
    DUPLICATE_JSON_KEY,
    INVALID_JSON,
    JSON_TOO_DEEP,
    NON_FINITE_NUMBER,
    InvalidJsonError,
)
from incident_platform.digital_twin import query as graph_query
from incident_platform.digital_twin.context import (
    DtContextValidationError,
    access_scope_json_bytes,
    dt_context_json_bytes,
    dump_dt_context,
    hash_access_scope,
    hash_dt_context,
    load_dt_context_json,
    parse_access_scope_hash_input,
    parse_context_query,
    parse_dt_context,
    parse_trusted_access_context,
)
from incident_platform.digital_twin.context_interfaces import (
    ContextAccessDenied,
    ContextDependencyUnavailable,
)
from incident_platform.digital_twin.context_model import (
    AccessScopeHashInput,
    ContextQuery,
    DtContext,
    PermissionIdentity,
    StateMapQuery,
    TrustedAccessContext,
)
from incident_platform.digital_twin.context_service import ContextService
from incident_platform.digital_twin.map_hash import MapHash
from incident_platform.digital_twin.map_io import parse_dt_map
from incident_platform.digital_twin.map_model import DigitalTwinMap
from incident_platform.digital_twin.query import get_map_identity
from incident_platform.digital_twin.result_status import (
    LOCATION_AMBIGUOUS,
    LOCATION_NOT_REQUESTED,
    LOCATION_UNRESOLVED,
)
from incident_platform.sop import evaluation_sources as sop_sources
from incident_platform.state.binding import StateBinding, bind_incident_state


class SyntheticSources:
    """Read sample state and map records for context checks."""

    def __init__(self, building_map: object) -> None:
        self.state: object | None = sample_state_with_evidence()
        self.map_document: object | None = building_map
        self.contexts: dict[str, object] = {}
        self.calls: list[str] = []
        self.denied = False
        self.failure: Exception | None = None

    def _check(self, kind: str) -> None:
        self.calls.append(kind)
        if self.denied:
            raise ContextAccessDenied()
        if self.failure is not None:
            raise self.failure

    def load_state(self, binding: StateBinding) -> object | None:
        self._check("state")
        return self.state

    def load_map(self, reference: neutral.MapReference) -> object | None:
        self._check("map_ref")
        return self.map_document

    def load_context(self, reference: neutral.DtContextArtifactRef) -> object | None:
        self._check("context")
        return self.contexts.get(reference.context_id)

    def save_context(self, context: DtContext) -> neutral.DtContextArtifactRef:
        self.contexts[context.context_id] = json.dumps(dump_dt_context(context)).encode()
        return neutral.DtContextArtifactRef(
            schema_id="dt_context",
            context_id=context.context_id,
            artifact_hash=hash_dt_context(context),
        )


class SyntheticPolicy:
    """Independent application-selected test decisions, never request-supplied trust."""

    def __init__(self, access: TrustedAccessContext) -> None:
        self.access: object | None = access
        self.recorded: object | None = access
        self.calls: list[str] = []
        self.current_denied = False
        self.failure: Exception | None = None

    def authorize(self, query: ContextQuery) -> object | None:
        self.calls.append("authorize")
        if self.current_denied:
            raise ContextAccessDenied()
        if self.failure is not None:
            raise self.failure
        return self.access

    def resolve_recorded_permission(
        self, identity: PermissionIdentity, query: ContextQuery
    ) -> object | None:
        self.calls.append("historical")
        if self.failure is not None:
            raise self.failure
        return self.recorded


@dataclass
class Environment:
    service: ContextService
    sources: SyntheticSources
    policy: SyntheticPolicy
    query: ContextQuery
    building_map: DigitalTwinMap


def _environment(
    document: dict[str, object] | None = None, *, complete: bool = True, **overrides: object
) -> Environment:
    raw = _document() if document is None else document
    building_map = parse_dt_map(raw)
    identity = get_map_identity(building_map)
    values: dict[str, object] = {
        "query_id": "synthetic-query",
        "state": bind_incident_state(sample_state_with_evidence()),
        "map_ref": {
            "schema_id": "building_map",
            "map_id": identity.map_id,
            "map_revision": identity.map_revision,
            "artifact_hash": {
                name: getattr(identity, name)
                for name in ("value", "hash_algorithm", "json_format", "hash_fields")
            },
        },
        "kind": "location",
        "target_entity_id": "asset-1",
        "relation_types": ["located_in", "contains"],
        "selected_attribute_ids": [],
        "max_depth": 10,
        "max_nodes": 100,
        "as_of": "2026-10-24T03:00:00Z",
        "map_age_limit": {
            "policy_id": "test_map_age_limit",
            "max_age_ms": 1000,
        },
    }
    values.update(overrides)
    query = parse_context_query(values)
    access_fields = AccessScopeHashInput(
        allowed_query=StateMapQuery.model_validate(
            {name: getattr(query, name) for name in StateMapQuery.model_fields}
        ),
        permitted_entity_ids=tuple(e.entity_id for e in building_map.entities),
        permitted_relation_ids=tuple(r.relation_id for r in building_map.relations),
        permitted_relation_types=("contains", "located_in", "depends_on", "connected_to"),
        permitted_attribute_ids=("sample", "another"),
        scope_complete=complete,
    )
    access = _access(access_fields)
    sources, policy = SyntheticSources(raw), SyntheticPolicy(access)
    service = ContextService(
        sources=sources,
        policy=policy,
        clock=lambda: "2026-10-24T03:00:10Z",
        new_context_id=lambda: "synthetic-context-1",
    )
    return Environment(service, sources, policy, query, building_map)


def _access(
    access_fields: AccessScopeHashInput, **identity_overrides: object
) -> TrustedAccessContext:
    identity: dict[str, object] = {
        "caller_id": "test-caller",
        "decision_id": "test-decision",
        "policy_id": "test-policy",
        "scope_id": "test-scope",
        "scope_hash": hash_access_scope(access_fields),
    }
    identity.update(identity_overrides)
    return parse_trusted_access_context(
        {**access_fields.model_dump(mode="json"), "identity": identity}
    )


def _body(environment: Environment | None = None) -> dict[str, object]:
    env = environment or _environment()
    return cast(dict[str, object], dump_dt_context(env.service.retrieve(env.query)))


def _change(document: dict[str, object], path: tuple[str | int, ...], value: object) -> None:
    current: object = document
    for part in path[:-1]:
        current = (
            cast(dict[str, object], current)[part]
            if isinstance(part, str)
            else cast(list[object], current)[part]
        )
    last = path[-1]
    if isinstance(last, str):
        cast(dict[str, object], current)[last] = value
    else:
        cast(list[object], current)[last] = value


def _codes(error: DtContextValidationError) -> set[str]:
    return {v.code for v in error.violations}


def test_service_end_to_end_retrieves_keeps_and_independently_reverifies() -> None:
    env = _environment()
    context = env.service.retrieve(env.query)
    assert context.resolution_status == "resolved"
    assert context.source_age.age_ms == "0.000"
    assert context.retrieved_at == "2026-10-24T03:00:10.000000Z"
    reference = env.sources.save_context(context)
    assert env.service.check_saved_context(reference) == context
    assert env.policy.calls == ["authorize", "historical"]
    assert env.sources.calls == ["state", "map_ref", "context", "state", "map_ref"]
    assert env.sources.state == sample_state_with_evidence()
    assert not hasattr(context, "trusted")
    assert load_dt_context_json(json.dumps(dump_dt_context(context)).encode()) == context


def test_each_context_read_checks_and_hashes_the_map_once(monkeypatch: pytest.MonkeyPatch) -> None:
    env = _environment()
    original_check = DigitalTwinMap.model_validate
    original_hash = graph_query._hash_checked_map
    check_calls = 0
    hash_calls = 0

    def count_checks(source: object) -> DigitalTwinMap:
        nonlocal check_calls
        check_calls += 1
        return original_check(source)

    def count_hash(source: DigitalTwinMap) -> MapHash:
        nonlocal hash_calls
        hash_calls += 1
        return original_hash(source)

    monkeypatch.setattr(DigitalTwinMap, "model_validate", count_checks)
    monkeypatch.setattr(graph_query, "_hash_checked_map", count_hash)
    context = env.service.retrieve(env.query)
    assert (check_calls, hash_calls) == (1, 1)

    reference = env.sources.save_context(context)
    assert env.service.check_current_context(reference) == context
    assert (check_calls, hash_calls) == (2, 2)


@pytest.mark.parametrize("changed_field", ["content", "version", "ID"])
def test_saved_context_rejects_changed_source(changed_field: str) -> None:
    env = _environment()
    context = env.service.retrieve(env.query)
    reference = env.sources.save_context(context)
    changed = deepcopy(cast(dict[str, object], env.sources.map_document))
    if changed_field == "version":
        changed["map_revision"] = "different_locations"
    elif changed_field == "ID":
        changed["map_id"] = "different-source"
    else:
        _entities(changed)[0]["label"] = "changed label"
    env.sources.map_document = json.dumps(changed).encode()

    with pytest.raises(DtContextValidationError) as rejected:
        env.service.check_current_context(reference)
    assert rejected.value.to_dict() == {
        "schema_id": "dt_context",
        "violations": [
            {
                "code": DT_IDENTITY_MISMATCH,
                "loc": [],
                "message": "The map reference does not match the saved map.",
            }
        ],
    }


def test_historical_verification_uses_recorded_decision_and_saved_clock_identity() -> None:
    env = _environment()
    context = env.service.retrieve(env.query)
    reference = env.sources.save_context(context)
    env.policy.current_denied = True

    def forbidden_clock() -> str:
        raise AssertionError("historical verification must not use a new clock or ID")

    historical = ContextService(
        sources=env.sources,
        policy=env.policy,
        clock=forbidden_clock,
        new_context_id=forbidden_clock,
    )
    assert historical.check_saved_context(reference) == context
    with pytest.raises(DtContextValidationError) as rejected:
        historical.retrieve(env.query)
    assert _codes(rejected.value) == {DT_PERMISSION_DENIED}
    env.sources.denied = True
    with pytest.raises(DtContextValidationError) as rejected:
        historical.check_saved_context(reference)
    assert _codes(rejected.value) == {DT_PERMISSION_DENIED}


def test_current_access_cannot_reuse_a_saved_result_from_old_sources() -> None:
    env = _environment(as_of="2026-10-24T03:00:02Z")
    context = env.service.retrieve(env.query)
    assert context.resolution_status == "stale" and context.scope_complete
    reference = env.sources.save_context(context)
    access = cast(TrustedAccessContext, env.policy.access)
    access_fields = AccessScopeHashInput.model_validate(
        {name: getattr(access, name) for name in AccessScopeHashInput.model_fields}
    )
    env.policy.access = _access(access_fields.model_copy(update={"scope_complete": False}))

    assert env.service.check_saved_context(reference) == context
    with pytest.raises(DtContextValidationError) as denied:
        env.service.check_current_context(reference)
    assert _codes(denied.value) == {DT_PERMISSION_DENIED}


@pytest.mark.parametrize("target", ["room-1", "absent-secret-target"])
def test_denied_target_is_checked_before_any_source_lookup(target: str) -> None:
    env = _environment(target_entity_id=target)
    access = cast(TrustedAccessContext, env.policy.access)
    access_fields = parse_access_scope_hash_input(
        {name: getattr(access, name) for name in AccessScopeHashInput.model_fields}
    )
    env.policy.access = _access(
        access_fields.model_copy(update={"permitted_entity_ids": ("asset-1",)})
    )
    with pytest.raises(DtContextValidationError) as rejected:
        env.service.retrieve(env.query)
    assert rejected.value.to_dict() == {
        "schema_id": "dt_context",
        "violations": [
            {
                "code": DT_PERMISSION_DENIED,
                "loc": [],
                "message": "requested scope is not authorized",
            }
        ],
    }
    assert env.sources.calls == []


@pytest.mark.parametrize(
    "failure,code",
    [
        (ContextDependencyUnavailable(), UNTRUSTED_DT_PERMISSION),
        (ContextAccessDenied(), DT_PERMISSION_DENIED),
    ],
)
def test_expected_policy_failures_are_structured_without_fallback(
    failure: Exception, code: str
) -> None:
    env = _environment()
    env.policy.failure = failure
    with pytest.raises(DtContextValidationError) as rejected:
        env.service.retrieve(env.query)
    assert _codes(rejected.value) == {code}
    assert env.sources.calls == []


@pytest.mark.parametrize("part", ["permission", "state", "map_ref", "context"])
def test_unavailable_records_never_generate_resolved_context(part: str) -> None:
    env = _environment()
    if part == "permission":
        env.policy.access = None
    elif part == "state":
        env.sources.state = None
    elif part == "map_ref":
        env.sources.map_document = None
    if part == "context":
        context = env.service.retrieve(env.query)
        reference = env.sources.save_context(context)
        env.sources.contexts.clear()
        operation = lambda: env.service.check_saved_context(reference)
    else:
        operation = lambda: env.service.retrieve(env.query)
    with pytest.raises(DtContextValidationError) as rejected:
        operation()
    assert _codes(rejected.value) == (
        {UNTRUSTED_DT_PERMISSION} if part == "permission" else {INVALID_DT_REFERENCE}
    )


def test_unexpected_provider_bug_propagates_without_a_result() -> None:
    env = _environment()
    env.policy.failure = RuntimeError("test failure")
    with pytest.raises(RuntimeError, match="test failure"):
        env.service.retrieve(env.query)
    assert env.sources.calls == []
    env.policy.failure = None
    env.sources.failure = ContextDependencyUnavailable()
    with pytest.raises(DtContextValidationError) as rejected:
        env.service.retrieve(env.query)
    assert _codes(rejected.value) == {INVALID_DT_REFERENCE}


@pytest.mark.parametrize(
    "part", ["query-state", "wrong_map_in_query", "decision", "historical-decision"]
)
def test_independent_state_source_and_permission_binding_must_match(part: str) -> None:
    env = _environment()
    if part == "query-state":
        changed = deepcopy(cast(dict[str, object], env.sources.state))
        changed["run_id"] = "another-run"
        env.sources.state = changed
    elif part == "wrong_map_in_query":
        changed = deepcopy(cast(dict[str, object], env.sources.map_document))
        changed["map_revision"] = "different_locations"
        env.sources.map_document = changed
    elif part == "decision":
        access = cast(TrustedAccessContext, env.policy.access)
        access_fields = AccessScopeHashInput.model_validate(
            {name: getattr(access, name) for name in AccessScopeHashInput.model_fields}
        )
        different_query = access_fields.allowed_query.model_copy(update={"query_id": "another-query"})
        env.policy.access = _access(access_fields.model_copy(update={"allowed_query": different_query}))
    else:
        context = env.service.retrieve(env.query)
        reference = env.sources.save_context(context)
        access = cast(TrustedAccessContext, env.policy.access)
        access_fields = AccessScopeHashInput.model_validate(
            {name: getattr(access, name) for name in AccessScopeHashInput.model_fields}
        )
        env.policy.recorded = _access(access_fields, decision_id="forged-decision")
        with pytest.raises(DtContextValidationError) as rejected:
            env.service.check_saved_context(reference)
        assert _codes(rejected.value) == {UNTRUSTED_DT_PERMISSION}
        return
    with pytest.raises(ArtifactRejectedError):
        env.service.retrieve(env.query)


@pytest.mark.parametrize(
    "field,value", [("context_id", "forged-id"), ("retrieved_at", "2026-10-24T03:00:11Z")]
)
def test_saved_artifact_binds_id_and_timestamp(field: str, value: str) -> None:
    env = _environment()
    context = env.service.retrieve(env.query)
    reference = env.sources.save_context(context)
    changed = _body()
    changed[field] = value
    env.sources.contexts[context.context_id] = changed
    with pytest.raises(DtContextValidationError) as rejected:
        env.service.check_saved_context(reference)
    assert _codes(rejected.value) == {DT_IDENTITY_MISMATCH}


def test_self_consistent_forged_context_hash_is_not_source_support() -> None:
    env = _environment()
    body = _body(env)
    _change(body, ("entities", 0, "label"), "forged label")
    forged = parse_dt_context(body)
    reference = env.sources.save_context(forged)
    with pytest.raises(DtContextValidationError) as rejected:
        env.service.check_saved_context(reference)
    assert _codes(rejected.value) == {DT_RESULT_MISMATCH}


@pytest.mark.parametrize(
    "as_of,status,age",
    [
        ("2026-10-24T03:00:01Z", "resolved", "1000.000"),
        ("2026-10-24T03:00:01.000001Z", "stale", "1000.001"),
        ("2026-10-24T02:59:59.999999Z", "unresolved", "-0.001"),
    ],
)
def test_source_age_uses_data_time_instead_of_retrieval_time(
    as_of: str, status: str, age: str
) -> None:
    env = _environment(as_of=as_of)
    context = env.service.retrieve(env.query)
    assert context.resolution_status == status
    assert context.source_age.age_ms == age
    assert env.service.check_saved_context(env.sources.save_context(context)) == context


@pytest.mark.parametrize(
    "overrides,complete,expected",
    [
        ({"max_nodes": 2}, True, "PARTIAL_RESULT"),
        ({"max_depth": 1}, True, DEPTH_INSUFFICIENT),
        ({}, False, SCOPE_INCOMPLETE),
    ],
)
def test_service_keeps_incomplete_proof_instead_of_a_known_location(
    overrides: dict[str, object], complete: bool, expected: str
) -> None:
    env = _environment(complete=complete, **overrides)
    context = env.service.retrieve(env.query)
    assert context.resolution_status == "unresolved"
    assert context.location.status == LOCATION_UNRESOLVED
    assert {d.code for d in context.issues} == {expected}
    assert env.service.check_saved_context(env.sources.save_context(context)) == context


@pytest.mark.parametrize(
    "kind,target,types,depth",
    [
        ("parents", "room-1", ["contains"], 1),
        ("dependencies", "asset-1", ["depends_on"], 1),
        ("relations", "sensor-1", ["connected_to"], 1),
    ],
)
def test_service_supports_all_nonlocation_modes(
    kind: str, target: str, types: list[str], depth: int
) -> None:
    env = _environment(kind=kind, target_entity_id=target, relation_types=types, max_depth=depth)
    context = env.service.retrieve(env.query)
    assert context.location.status == LOCATION_NOT_REQUESTED
    assert context.resolution_status == "resolved"
    assert env.service.check_saved_context(env.sources.save_context(context)) == context


def test_map_search_reports_source_age_location_and_attribute_issues_separately() -> None:
    document = _document()
    _entities(document).append(_entity("room-2", "room"))
    _relations(document).append(_relation("other-location", "located_in", "asset-1", "room-2"))
    env = _environment(document, as_of="2026-10-24T03:00:02Z", selected_attribute_ids=["sample"])
    context = env.service.retrieve(env.query)
    assert {d.code for d in context.issues} == {
        "STALE_SOURCE",
        AMBIGUOUS_LOCATION,
        MISSING_ATTRIBUTE,
    }
    assert context.resolution_status == "stale"
    assert context.location.status == LOCATION_AMBIGUOUS
    assert env.service.check_saved_context(env.sources.save_context(context)) == context


def test_missing_permitted_target_and_explicit_unknown_are_not_known_false() -> None:
    env = _environment(target_entity_id="absent")
    access = cast(TrustedAccessContext, env.policy.access)
    access_fields = AccessScopeHashInput.model_validate(
        {name: getattr(access, name) for name in AccessScopeHashInput.model_fields}
    )
    env.policy.access = _access(
        access_fields.model_copy(
            update={"permitted_entity_ids": (*access_fields.permitted_entity_ids, "absent")}
        )
    )
    assert {d.code for d in env.service.retrieve(env.query).issues} == {MISSING_TARGET}
    document = _document()
    _entities(document)[3]["attributes"] = {
        "sample": {"status": "unknown", "reason": "not supplied"}
    }
    env = _environment(document, selected_attribute_ids=["sample"])
    assert UNKNOWN_ATTRIBUTE in {d.code for d in env.service.retrieve(env.query).issues}
    env = _environment(target_entity_id="sensor-1")
    assert {d.code for d in env.service.retrieve(env.query).issues} == {MISSING_LOCATION}


def test_context_reader_rejects_the_old_format_field() -> None:
    body = _body()
    body["schema_version"] = "unexpected_format"
    with pytest.raises(DtContextValidationError) as rejected:
        parse_dt_context(body)
    assert [(v.code, v.loc) for v in rejected.value.violations] == [
        ("extra_forbidden", ("schema_version",))
    ]


@pytest.mark.parametrize(
    "raw,code",
    [
        ('{"schema_id":"dt_context","schema_id":"dt_context"}', DUPLICATE_JSON_KEY),
        ('{"x":NaN}', NON_FINITE_NUMBER),
        (b"\xff", INVALID_JSON),
        ('{"x":"\\ud800"}', INVALID_UNICODE),
        ("[" * 65 + "0" + "]" * 65, JSON_TOO_DEEP),
    ],
)
def test_context_reader_rejects_invalid_json(raw: str | bytes, code: str) -> None:
    with pytest.raises(InvalidJsonError) as rejected:
        load_dt_context_json(raw)
    assert rejected.value.code == code


@pytest.mark.parametrize(
    "path,value",
    [
        (("trusted",), True),
        (("query", "state"), None),
        (("query", "state", "schema_version"), "unexpected_format"),
        (("query", "state", "state_hash", "hash_fields"), "forbidden-state-field"),
        (("query", "map_ref", "schema_version"), "unexpected_format"),
        (("query", "map_ref", "artifact_hash", "hash_fields"), "context_record"),
        (("query", "max_nodes"), 0),
        (("query", "max_nodes"), True),
        (("query", "relation_types"), ["depends_on"]),
        (("query", "selected_attribute_ids"), ["sample", "sample"]),
        (("permission", "scope_hash", "hash_fields"), "wrong_fields_for_hash"),
        (("scope_complete",), "true"),
        (("retrieved_at",), "2026-10-24T03:00:00"),
        (("source_age", "age_ms"), "-0.000"),
        (("source_age", "age_ms"), "0.001"),
        (("source_age", "status"), "stale"),
        (("resolution_status",), "unresolved"),
        (("location", "entity_id"), "asset-1"),
        (("location", "status"), "not_requested"),
        (("entities", 0, "attributes"), {"not-requested": {"status": "known", "value": True}}),
        (("relations", 0, "to_entity_id"), "missing"),
    ],
)
def test_context_rejects_closed_shape_version_status_and_reference_mismatches(
    path: tuple[str | int, ...], value: object
) -> None:
    body = _body()
    _change(body, path, value)
    with pytest.raises(DtContextValidationError):
        parse_dt_context(body)


@pytest.mark.parametrize(
    "kind",
    [
        "duplicate-entity",
        "duplicate-relation",
        "duplicate-issue-subject",
        "wrong-target",
        "missing-target",
        "scope",
        "partial",
        "query_kind_mismatch",
        "not-connected",
        "out-of-depth",
        "missing-location-diag",
        "nonlocation-result",
    ],
)
def test_context_rejects_internal_graph_issue_and_scope_contradictions(kind: str) -> None:
    body = _body()
    if kind == "duplicate-entity":
        cast(list[object], body["entities"]).append(
            deepcopy(cast(list[object], body["entities"])[0])
        )
    elif kind == "duplicate-relation":
        cast(list[object], body["relations"]).append(
            deepcopy(cast(list[object], body["relations"])[0])
        )
    elif kind == "duplicate-issue-subject":
        body = _body(_environment(selected_attribute_ids=["sample"]))
        issue = deepcopy(cast(list[dict[str, object]], body["issues"])[0])
        issue["message"] = "different message, same subject"
        cast(list[object], body["issues"]).append(issue)
    elif kind == "wrong-target":
        body["issues"] = [
            {"code": MISSING_LOCATION, "message": "wrong", "entity_id": "another"}
        ]
    elif kind == "missing-target":
        _change(body, ("query", "target_entity_id"), "absent")
    elif kind == "scope":
        body["scope_complete"] = False
    elif kind in {"partial", "query_kind_mismatch"}:
        body["issues"] = [
            {
                "code": "PARTIAL_RESULT",
                "message": "test",
                "limit": "max_nodes" if kind == "partial" else "max_depth",
            }
        ]
    elif kind == "not-connected":
        cast(list[object], body["entities"]).append(_entity("other-room", "room"))
    elif kind == "out-of-depth":
        _change(body, ("query", "max_depth"), 1)
    elif kind == "missing-location-diag":
        body["location"] = {"status": "unresolved"}
    else:
        body = _body(
            _environment(
                kind="parents", target_entity_id="room-1", relation_types=["contains"], max_depth=1
            )
        )
        body["location"] = {"status": "unresolved"}
    with pytest.raises(DtContextValidationError):
        parse_dt_context(body)


@pytest.mark.parametrize(
    "position",
    [
        "context",
        "state",
        "state-hash",
        "map_hash",
        "permission-hash",
        "entity",
        "sources",
        "source_age",
    ],
)
@pytest.mark.parametrize(
    "metadata,payload",
    [
        ("__pydantic_extra__", {"scope_complete": True}),
        ("__pydantic_private__", {"_grant": True}),
        ("__pydantic_extra__", []),
        ("__pydantic_fields_set__", None),
    ],
)
def test_original_nested_models_cannot_hide_metadata_before_context_export(
    position: str, metadata: str, payload: object
) -> None:
    context = parse_dt_context(_body())
    models: dict[str, BaseModel] = {
        "context": context,
        "state": context.query.state,
        "state-hash": context.query.state.state_hash,
        "map_hash": context.query.map_ref.artifact_hash,
        "permission-hash": context.permission.scope_hash,
        "entity": context.entities[0],
        "sources": context.entities[0].sources[0],
        "source_age": context.source_age,
    }
    object.__setattr__(models[position], metadata, payload)
    for operation in (dump_dt_context, hash_dt_context):
        with pytest.raises(DtContextValidationError) as rejected:
            operation(context)
        assert "extra_forbidden" in _codes(rejected.value)


def test_context_data_rejects_invalid_shapes_and_accepts_shared_values() -> (
    None
):
    env = _environment()
    body = _body(env)
    body["cycle"] = body
    with pytest.raises(DtContextValidationError) as rejected:
        parse_dt_context(body)
    assert [(issue.code, issue.loc) for issue in rejected.value.violations] == [
        (INVALID_JSON_VALUE, ("cycle",)),
    ]
    body = _body()
    nested: object = 0
    for _ in range(65):
        nested = [nested]
    body["deep"] = nested
    with pytest.raises(DtContextValidationError) as rejected:
        parse_dt_context(body)
    assert JSON_TOO_DEEP in _codes(rejected.value)
    body = _body()
    body["bad"] = {1: "not a string"}
    with pytest.raises(DtContextValidationError):
        parse_dt_context(body)
    for value in (None, [], "not an object"):
        with pytest.raises(DtContextValidationError):
            parse_context_query(value)
    body = _body()
    body["bad"] = object()
    with pytest.raises(DtContextValidationError):
        parse_dt_context(body)


def test_scope_hash_covers_all_scope_fields_but_does_not_grant_access() -> None:
    env = _environment()
    access = cast(TrustedAccessContext, env.policy.access)
    access_fields = parse_access_scope_hash_input(
        {name: getattr(access, name) for name in AccessScopeHashInput.model_fields}
    )
    assert hash_access_scope(access_fields) == access.identity.scope_hash
    assert access_scope_json_bytes(access) == access_scope_json_bytes(access_fields)
    assert set(json.loads(access_scope_json_bytes(access_fields))) == set(
        AccessScopeHashInput.model_fields
    )
    forged = _access(access_fields, caller_id="forged-caller", decision_id="forged-decision")
    assert parse_trusted_access_context(forged) == forged
    assert not hasattr(forged, "verified")
    wrong = forged.model_copy(
        update={
            "identity": forged.identity.model_copy(
                update={
                    "scope_hash": forged.identity.scope_hash.model_copy(update={"value": "0" * 64})
                }
            )
        }
    )
    with pytest.raises(DtContextValidationError) as rejected:
        parse_trusted_access_context(wrong)
    assert _codes(rejected.value) == {DT_IDENTITY_MISMATCH}


def test_context_and_scope_hashes_only_sort_fields_declared_as_sets() -> None:
    context = parse_dt_context(_body())
    body = dump_dt_context(context)
    cast(list[object], body["entities"]).reverse()
    cast(list[object], body["relations"]).reverse()
    cast(dict[str, object], body["query"])["relation_types"] = ["located_in", "contains"]
    assert hash_dt_context(parse_dt_context(body)) == hash_dt_context(context)
    digest = hash_dt_context(context)
    expected_bytes = dt_context_json_bytes(context)
    assert digest.value == sha256(expected_bytes).hexdigest()
    assert digest.hash_fields == "context_record"
    assert not expected_bytes.endswith(b"\n")
    entity = cast(list[dict[str, object]], body["entities"])[0]
    sources = cast(list[dict[str, object]], entity["sources"])
    sources.append({"source_id": "second", "source_revision": "sample_source_notes", "record_ref": "test-only"})
    before = hash_dt_context(parse_dt_context(body))
    sources.reverse()
    assert hash_dt_context(parse_dt_context(body)) != before
    env = _environment()
    access = cast(TrustedAccessContext, env.policy.access)
    values = {name: getattr(access, name) for name in AccessScopeHashInput.model_fields}
    original = hash_access_scope(parse_access_scope_hash_input(values))
    values["permitted_entity_ids"] = tuple(reversed(access.permitted_entity_ids))
    assert hash_access_scope(parse_access_scope_hash_input(values)) == original
    values["scope_complete"] = False
    assert hash_access_scope(parse_access_scope_hash_input(values)) != original


@pytest.mark.parametrize(
    'name,schema,identity,access_fields',
    [
        (
            "SopSourceRef",
            "sop_definition",
            {"sop_id": "sop", "step_set": "basic_steps"},
            "procedure_definition",
        ),
        (
            "MapReference",
            "building_map",
            {"map_id": "dt", "map_revision": "sample_locations"},
            "building_map",
        ),
        ("DtContextArtifactRef", "dt_context", {"context_id": "context"}, "context_record"),
        (
            "EvaluationRef",
            "sop_evaluation",
            {"evaluation_id": "evaluation"},
            "procedure_check",
        ),
    ],
)
def test_source_references_check_exact_fields_and_hash_rules(
    name: str, schema: str, identity: dict[str, str], access_fields: str
) -> None:
    model = getattr(neutral, name)
    assert getattr(sop_sources, name) is model
    assert sop_sources.ArtifactHash is neutral.ArtifactHash
    data = {
        "schema_id": schema,
        **identity,
        "artifact_hash": {
            "value": "a" * 64,
            "hash_algorithm": "sha-256",
            "json_format": "rfc8785",
            "hash_fields": access_fields,
        },
    }
    assert model.model_validate(data).model_dump(mode="json") == data
    assert model.model_config["frozen"] is True
    assert model.model_config["extra"] == "forbid"
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        model.model_validate({**data, "schema_version": "unexpected_format"})
    data["artifact_hash"]["hash_fields"] = "wrong"
    with pytest.raises(ValidationError) as rejected:
        model.model_validate(data)
    assert "INPUT_IDENTITY_MISMATCH" in {v.code for v in violations_from_pydantic(rejected.value)}


@pytest.mark.parametrize(
    "case",
    [
        "node-budget",
        "present-target-missing",
        "operational-zero-depth",
        "duplicate-assertion",
        "reverse-connection",
        "unrequested-type",
        "multiple-parents",
        "containment-cycle",
        "allowed_query_mode_mismatch",
        "missing-attribute-issue",
        "contradictory-location",
        "bad-ambiguity-candidate",
    ],
)
def test_context_rejects_adversarial_selected_graph_and_issue_claims(case: str) -> None:
    body = _body()
    if case == "node-budget":
        _change(body, ("query", "max_nodes"), 1)
    elif case == "present-target-missing":
        body["issues"] = [
            {"code": MISSING_TARGET, "message": "test", "entity_id": "asset-1"}
        ]
    elif case == "operational-zero-depth":
        _change(body, ("query", "max_depth"), 0)
    elif case == "duplicate-assertion":
        relation = deepcopy(cast(list[dict[str, object]], body["relations"])[0])
        relation["relation_id"] = "duplicate-assertion"
        cast(list[object], body["relations"]).append(relation)
    elif case == "reverse-connection":
        body = _body(
            _environment(
                kind="relations",
                target_entity_id="sensor-1",
                relation_types=["connected_to"],
                max_depth=1,
            )
        )
        relation = cast(list[dict[str, object]], body["relations"])[0]
        relation["from_entity_id"], relation["to_entity_id"] = (
            relation["to_entity_id"],
            relation["from_entity_id"],
        )
    elif case == "unrequested-type":
        _change(body, ("relations", 0, "kind"), "depends_on")
    elif case in {"multiple-parents", "containment-cycle"}:
        if case == "multiple-parents":
            cast(list[object], body["relations"]).append(
                _relation("second-parent", "contains", "building-1", "room-1")
            )
        else:
            for entity in cast(list[dict[str, object]], body["entities"]):
                if entity["entity_id"] == "room-1":
                    entity["kind"] = "area"
            cast(list[object], body["relations"]).append(
                _relation("cycle", "contains", "room-1", "area-1")
            )
    elif case == "allowed_query_mode_mismatch":
        body = _body(_environment(kind="dependencies", relation_types=["depends_on"], max_depth=1))
        body["issues"] = [
            {"code": DEPTH_INSUFFICIENT, "message": "test", "limit": "max_depth"}
        ]
    elif case == "missing-attribute-issue":
        body = _body(_environment(selected_attribute_ids=["sample"]))
        cast(list[object], body["issues"]).pop()
    else:
        raw = _document()
        _entities(raw).append(_entity("room-2", "room"))
        _relations(raw).append(_relation("other-location", "located_in", "asset-1", "room-2"))
        body = _body(_environment(raw))
        if case == "contradictory-location":
            cast(list[object], body["issues"]).append(
                {"code": MISSING_LOCATION, "message": "test", "entity_id": "asset-1"}
            )
        else:
            _change(body, ("issues", 0, "candidate_entity_ids"), ["asset-1", "room-2"])
    with pytest.raises(DtContextValidationError):
        parse_dt_context(body)
