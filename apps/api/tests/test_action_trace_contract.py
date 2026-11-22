"""Pure trace inspection; every fixture is synthetic and grants no authority."""

import copy
import inspect
import json
import traceback
from typing import Any  # Malformed heterogeneous wire fixtures exercise strict boundaries.

import pytest
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_serializer
from trace_fixtures import (
    Doc,
    available,
    events,
    input_ref,
    model_identity,
    trace_doc,
    unavailable,
)

from incident_platform.contracts.strict_json import MAX_SAFE_INTEGER
from incident_platform.experiments.records import load_trace_record_json
from incident_platform.state.binding import StateBinding
from incident_platform.tracing import (
    TraceValidationError,
    dump_trace_record_v2,
    load_trace_record_v2_json,
    normalize_location,
    parse_trace_record_v2,
    trace_record_v2_json_bytes,
)
from incident_platform.tracing import model as schema
from incident_platform.tracing.errors import REGISTERED_FIELD_TOKENS

KINDS = (
    "role_action",
    "llm_call",
    "tool_call",
    "state_transition",
    "validation",
    "verification",
    "routing",
    "terminal_decision",
)
SECRET = "secret-never-copy-into-a-trace"


def rejects(document: object, code: str | None = None) -> TraceValidationError:
    with pytest.raises(TraceValidationError) as caught:
        parse_trace_record_v2(document)
    if code is not None:
        assert caught.value.code == code
    assert set(caught.value.to_dict()) == {"code", "location"}
    return caught.value


def set_path(document: Doc, path: tuple[str | int, ...], value: object) -> None:
    parent: Any = document
    for key in path[:-1]:
        parent = parent[key]
    parent[path[-1]] = value


@pytest.mark.parametrize("kind", KINDS)
def test_each_closed_operation_round_trips_as_immutable_inspection(kind: str) -> None:
    document = trace_doc(events(kind))
    parsed = load_trace_record_v2_json(json.dumps(document).encode())
    assert dump_trace_record_v2(parsed) == document
    assert load_trace_record_v2_json(trace_record_v2_json_bytes(parsed)) == parsed
    with pytest.raises(ValidationError):
        parsed.run_id = "changed"
    exported = dump_trace_record_v2(parsed)
    exported["events"][0]["actor"]["kind"] = "changed"
    assert dump_trace_record_v2(parsed) == document
    if kind == "state_transition":
        assert type(parsed.events[0].basis.state) is StateBinding
    assert not hasattr(parsed, "trusted")


@pytest.mark.parametrize("field", list(trace_doc()))
def test_every_record_field_is_required(field: str) -> None:
    document = trace_doc()
    del document[field]
    rejects(document)


@pytest.mark.parametrize("kind", KINDS)
def test_operation_specific_fields_are_required(kind: str) -> None:
    document = trace_doc(events(kind))
    operation = document["events"][0]["details"]["operation"]
    del operation[next(key for key in operation if key != "kind")]
    rejects(document)


@pytest.mark.parametrize(
    "version,code",
    [
        ("1.0.0", "UNSUPPORTED_SCHEMA_VERSION"),
        ("2.1.0", "UNSUPPORTED_SCHEMA_VERSION"),
        (2, "INVALID_SCHEMA_VERSION"),
        (None, "INVALID_SCHEMA_VERSION"),
        ("secret-malformed", "INVALID_SCHEMA_VERSION"),
    ],
)
def test_envelope_is_exact_and_safe(version: object, code: str) -> None:
    document = trace_doc()
    document["schema_version"] = version
    rejects(document, code)
    document = trace_doc()
    document["config"]["schema_version"] = version
    if version == "1.0.0":
        parse_trace_record_v2(document)
    else:
        rejects(document, code)


@pytest.mark.parametrize("value", [None, [], False, "secret", 12])
def test_non_objects_are_safe_structured_rejections(value: object) -> None:
    rejects(value, "INVALID_JSON")


@pytest.mark.parametrize(
    "raw,code",
    [
        ('{"' + SECRET + '":1,"' + SECRET + '":2}', "DUPLICATE_JSON_KEY"),
        ('{"events":NaN}', "NON_FINITE_NUMBER"),
        ('{"events":Infinity}', "NON_FINITE_NUMBER"),
        ('{"events":9007199254740992}', "UNSAFE_INTEGER"),
        ('{"events":1e40}', "UNSAFE_INTEGER"),
        ('{"events":"\\ud800"}', "INVALID_UNICODE"),
        ("\ufeff{}", "INVALID_JSON"),
        (b"\xff", "INVALID_JSON"),
        ("[" * 65 + "0" + "]" * 65, "JSON_TOO_DEEP"),
        ("{", "INVALID_JSON"),
    ],
)
def test_strict_json_errors_never_echo_content(raw: str | bytes, code: str) -> None:
    with pytest.raises(TraceValidationError) as caught:
        load_trace_record_v2_json(raw)
    assert caught.value.code == code
    assert SECRET not in str(caught.value.to_dict())
    assert SECRET not in "".join(traceback.format_exception(caught.value))


@pytest.mark.parametrize(
    "path,value",
    [
        (("events", 0, "sequence"), True),
        (("events", 0, "sequence"), 0.0),
        (("events", 0, "sequence"), MAX_SAFE_INTEGER + 1),
        (("events", 1, "details", "duration_ms"), -1),
        (("events", 1, "details", "duration_ms"), float("nan")),
        (("events", 0, "recorded_at"), "2026-10-24T00:00:00"),
        (("events", 0, "recorded_at"), "2026-10-24T00:00:00.0000001Z"),
        (
            ("events", 1, "details", "diagnostics"),
            [{"code": SECRET, "location": [], "exception_kind": None}],
        ),
        (
            ("events", 1, "details", "diagnostics"),
            [
                {
                    "code": "TIMEOUT",
                    "location": [{"kind": "field", "name": SECRET}],
                    "exception_kind": None,
                }
            ],
        ),
        (
            ("events", 1, "details", "diagnostics"),
            [{"code": "TIMEOUT", "location": [], "exception_kind": SECRET}],
        ),
    ],
)
def test_types_numbers_timing_and_closed_diagnostics_reject(
    path: tuple[str | int, ...], value: object
) -> None:
    document = trace_doc(events())
    set_path(document, path, value)
    error = rejects(document)
    assert SECRET not in str(error.to_dict())
    assert SECRET not in "".join(traceback.format_exception(error))


def test_all_registered_schema_fields_have_fixed_safe_location_tokens() -> None:
    for _, cls in inspect.getmembers(schema, inspect.isclass):
        if issubclass(cls, BaseModel):
            assert set(cls.model_fields).issubset(REGISTERED_FIELD_TOKENS), cls
    assert normalize_location(["events", 2, SECRET, True, -1, 1.2, MAX_SAFE_INTEGER + 1]) == (
        ("field", "events"),
        ("index", 2),
        ("unrecognized",),
        ("unrecognized",),
        ("unrecognized",),
        ("unrecognized",),
        ("unrecognized",),
    )
    error = TraceValidationError(SECRET, ["events", 2, SECRET])
    assert error.to_dict() == {
        "code": "TRACE_RESULT_MISMATCH",
        "location": [
            {"kind": "field", "name": "events"},
            {"kind": "index", "value": 2},
            {"kind": "unrecognized"},
        ],
    }


@pytest.mark.parametrize("depth", ["root", "event", "usage"])
def test_unknown_keys_never_enter_error_locations(depth: str) -> None:
    document = trace_doc(events())
    target = {
        "root": document,
        "event": document["events"][0],
        "usage": document["events"][1]["details"]["result"]["inference"]["usage"],
    }[depth]
    target[SECRET] = SECRET
    error = rejects(document)
    assert {"kind": "unrecognized"} in error.to_dict()["location"]
    assert SECRET not in str(error.to_dict())


@pytest.mark.parametrize("storage", ["__pydantic_extra__", "__pydantic_private__"])
@pytest.mark.parametrize("value", [False, [], {SECRET: SECRET}, {"input_tokens": {"value": 900}}])
def test_nested_model_metadata_cannot_override_or_disappear(storage: str, value: object) -> None:
    parsed = parse_trace_record_v2(trace_doc(events()))
    usage = parsed.events[1].details.result.inference.usage
    object.__setattr__(usage, storage, value)
    with pytest.raises(TraceValidationError) as caught:
        dump_trace_record_v2(parsed)
    assert SECRET not in str(caught.value.to_dict())


@pytest.mark.parametrize(
    "storage", ["__pydantic_extra__", "__pydantic_private__", "__pydantic_fields_set__"]
)
def test_missing_metadata_is_structured(storage: str) -> None:
    parsed = parse_trace_record_v2(trace_doc(events()))
    object.__delattr__(parsed.events[0].actor, storage)
    rejects(parsed, "TRACE_RESULT_MISMATCH")


@pytest.mark.parametrize("value", [None, False, [], {"missing"}, {3}])
def test_malformed_fields_set_is_rejected(value: object) -> None:
    parsed = parse_trace_record_v2(trace_doc(events()))
    object.__setattr__(parsed.events[0].actor, "__pydantic_fields_set__", value)
    rejects(parsed, "TRACE_RESULT_MISMATCH")


@pytest.mark.parametrize("storage", ["__dict__", "__pydantic_extra__", "__pydantic_private__"])
def test_custom_metadata_dictionary_methods_are_never_executed(storage: str) -> None:
    class ExplodingDict(dict[str, object]):
        def items(self) -> object:
            raise AssertionError("untrusted metadata methods must not execute")

        def __bool__(self) -> bool:
            raise AssertionError("untrusted metadata methods must not execute")

    parsed = parse_trace_record_v2(trace_doc(events()))
    object.__setattr__(parsed.events[0].actor, storage, ExplodingDict())
    rejects(parsed, "TRACE_RESULT_MISMATCH")


def test_subclass_aliases_serializers_and_unsafe_copies_preserve_actual_source_fields() -> None:
    class ExtraModel(schema.ComponentActor):
        hidden: str = Field(alias="component_id")

    class PermissiveModel(BaseModel):
        model_config = ConfigDict(extra="allow")
        component_id: str
        kind: str

    parsed = parse_trace_record_v2(trace_doc(events()))
    for actor in (
        ExtraModel.model_construct(kind="component", component_id="actual", hidden=SECRET),
        PermissiveModel(kind="component", component_id="actual", **{SECRET: SECRET}),
    ):
        bad_event = parsed.events[0].model_copy(update={"actor": actor})
        rejects(parsed.model_copy(update={"events": (bad_event, parsed.events[1])}))
    bad = parsed.model_copy(update={SECRET: SECRET})
    with pytest.raises(TraceValidationError):
        dump_trace_record_v2(bad)
    assert (
        dump_trace_record_v2(parsed)["events"][0]["actor"]["component_id"]
        == "synthetic-orchestrator"
    )


def test_cycles_depth_nonstring_keys_and_invalid_unicode_are_safe() -> None:
    document = trace_doc()
    document[SECRET] = document
    rejects(document, "INVALID_JSON")
    document = trace_doc()
    document[3] = SECRET
    rejects(document)
    document = trace_doc()
    document["run_id"] = "\ud800"
    rejects(document, "INVALID_JSON")
    nested: Doc = trace_doc()
    for _ in range(65):
        nested = {"events": [nested]}
    rejects(nested, "INVALID_JSON")


@pytest.mark.parametrize("storage", ["__pydantic_extra__", "__pydantic_private__"])
def test_empty_metadata_and_reordered_objects_preserve_values(storage: str) -> None:
    document = trace_doc(events())
    parsed = parse_trace_record_v2(document)
    object.__setattr__(parsed.events[0].actor, storage, {})
    object.__setattr__(parsed.events[0].actor, "__pydantic_fields_set__", set())
    assert dump_trace_record_v2(parsed) == document
    assert (
        dump_trace_record_v2(parse_trace_record_v2(dict(reversed(list(document.items())))))
        == document
    )


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("status", ["rejected", "error", "timeout", "cancelled"])
def test_every_action_retains_explicit_failed_outcome(kind: str, status: str) -> None:
    parsed = parse_trace_record_v2(trace_doc(events(kind, status=status)))
    assert parsed.events[1].details.result.observation == "unavailable"
    assert parsed.events[1].details.status == status


def test_legacy_v1_reader_does_not_silently_accept_v2() -> None:
    from incident_platform.contracts.envelope import EnvelopeError

    with pytest.raises(EnvelopeError):
        load_trace_record_json(json.dumps(trace_doc(events())))


def test_open_capture_retains_unknown_invocation_and_accepts_no_actions() -> None:
    assert parse_trace_record_v2(trace_doc(sealed=False)).events == ()
    start = events()[0]
    parsed = parse_trace_record_v2(trace_doc([start], sealed=False))
    assert not hasattr(parsed.events[0].details, "result")
    assert not hasattr(parsed.events[0].details, "adapter_invoked")
    rejects(trace_doc([start]), "TRACE_UNFINISHED_ACTION")


@pytest.mark.parametrize(
    "mutation,code",
    [
        ("sequence", "TRACE_SEQUENCE_INVALID"),
        ("event_id", "TRACE_DUPLICATE_EVENT"),
        ("scope", "TRACE_SCOPE_MISMATCH"),
        ("unknown_finish", "TRACE_ACTION_LIFECYCLE_INVALID"),
        ("duplicate_start", "TRACE_ACTION_LIFECYCLE_INVALID"),
        ("duplicate_finish", "TRACE_ACTION_LIFECYCLE_INVALID"),
        ("context", "TRACE_CONTEXT_CHANGED"),
        ("operation", "TRACE_CONTEXT_CHANGED"),
        ("self_run_retry", "TRACE_RETRY_INVALID"),
    ],
)
def test_lifecycle_tampering_cannot_be_sealed(mutation: str, code: str) -> None:
    document = trace_doc(events())
    start, finish = document["events"]
    if mutation == "sequence":
        finish["sequence"] = 9
    elif mutation == "event_id":
        finish["event_id"] = start["event_id"]
    elif mutation == "scope":
        finish["incident_id"] = "different"
    elif mutation == "unknown_finish":
        finish["action_id"] = "missing"
    elif mutation == "duplicate_start":
        duplicate = copy.deepcopy(start)
        duplicate.update(event_id="duplicate", sequence=1)
        document["events"] = [start, duplicate]
    elif mutation == "duplicate_finish":
        duplicate = copy.deepcopy(finish)
        duplicate.update(event_id="duplicate", sequence=2)
        document["events"].append(duplicate)
    elif mutation == "context":
        finish["basis"]["input"] = unavailable("not-retained")
    elif mutation == "operation":
        finish["details"]["operation"]["request"]["settings_version"] = "changed"
    else:
        document["retry_of_run_id"] = document["run_id"]
    rejects(document, code)


def test_nested_siblings_overlap_and_utc_clock_correction_does_not_reorder() -> None:
    parent = events("role_action", "parent")
    left = events("llm_call", "left", parent="parent")
    right = events("llm_call", "right", parent="parent")
    ordered = [parent[0], left[0], right[0], right[1], left[1], parent[1]]
    ordered[-1]["recorded_at"] = "2026-10-23T23:00:00+00:00"
    parsed = parse_trace_record_v2(trace_doc(ordered))
    assert parsed.events[-1].recorded_at == "2026-10-23T23:00:00.000000Z"
    assert parsed.events[-1].details.duration_ms == 1000


@pytest.mark.parametrize(
    "mutation", ["missing_parent", "closed_parent", "finish_before_child", "deep"]
)
def test_invalid_parent_lifetimes_and_depth_reject(mutation: str) -> None:
    parent = events("role_action", "parent")
    child = events("llm_call", "child", parent="parent")
    if mutation == "missing_parent":
        document = trace_doc(child)
    elif mutation == "closed_parent":
        document = trace_doc(parent, child)
    elif mutation == "finish_before_child":
        document = trace_doc([parent[0], child[0], parent[1], child[1]])
    else:
        grandchild = events("llm_call", "grandchild", parent="child")
        document = trace_doc([parent[0], child[0], *grandchild, child[1], parent[1]])
        document["limits"]["max_parent_depth"] = 1
    rejects(document, "TRACE_LIMIT_EXCEEDED" if mutation == "deep" else "TRACE_PARENT_INVALID")


def test_failed_action_retry_keeps_distinct_call_identity_and_structural_lineage() -> None:
    document = trace_doc(events(status="error"), events(action_id="retry-1", retry="action-1"))
    assert parse_trace_record_v2(document).events[2].retry_of_action_id == "action-1"


@pytest.mark.parametrize("mutation", ["missing", "running", "successful", "actor", "kind"])
def test_retry_cannot_claim_an_invalid_predecessor(mutation: str) -> None:
    first = events(status="error")
    retry = events(action_id="retry-1", retry="action-1")
    if mutation == "missing":
        retry[0]["retry_of_action_id"] = "missing"
    elif mutation == "successful":
        first = events()
    elif mutation == "actor":
        retry[0]["actor"]["component_id"] = "different"
    elif mutation == "kind":
        retry = events("tool_call", action_id="retry-1", retry="action-1")
    document = (
        trace_doc([first[0], *retry, first[1]])
        if mutation == "running"
        else trace_doc(first, retry)
    )
    rejects(document, "TRACE_RETRY_INVALID")


@pytest.mark.parametrize(
    "path,value",
    [
        (("events", 0, "basis", "input"), available("tool_arguments")),
        (("events", 0, "details", "operation", "request", "input"), input_ref("tool_result")),
        (
            ("events", 0, "details", "operation", "request", "allowed_tools"),
            [{"name": "synthetic", "version": "1"}, {"name": "synthetic", "version": "2"}],
        ),
    ],
)
def test_request_and_raw_evidence_basis_cannot_mislabel_other_inputs(
    path: tuple[str | int, ...], value: object
) -> None:
    document = trace_doc(events())
    set_path(document, path, value)
    rejects(document)


def test_config_identity_claims_are_exact_and_never_upgraded() -> None:
    document = trace_doc()
    document["config"]["schema_version"] = "2.0.0"
    computed = {
        "status": "computed",
        "value": "a" * 64,
        "hash_algorithm": "sha-256",
        "canonicalization_id": "plan04-jcs-rfc8785-v1",
        "projection_id": "experiment-config-r2",
    }
    document["config"]["config_hash"] = computed
    assert parse_trace_record_v2(document).config.config_hash.value == "a" * 64
    document["config"]["schema_version"] = "1.0.0"
    rejects(document)
    document["config"]["schema_version"] = "2.0.0"
    computed["projection_id"] = "shared-factors-r2"
    rejects(document)
    document["config"]["config_hash"] = {
        "status": "unavailable",
        "value": None,
        "reason": "not-computed",
    }
    parse_trace_record_v2(document)
    document["config"]["schema_version"] = "1.0.0"
    rejects(document)
    document["config"]["config_hash"]["reason"] = SECRET
    assert SECRET not in str(rejects(document).to_dict())


@pytest.mark.parametrize(
    "status,code,invoked",
    [
        ("completed", None, True),
        ("timeout", "TIMEOUT", True),
        ("cancelled", "CANCELLED", True),
        ("provider_error", "PROVIDER_ERROR", True),
        ("provider_error", "ADAPTER_FAILURE", True),
        ("rejected", "INPUT_TOO_LARGE", False),
        ("rejected", "TOO_MANY_TOOLS", False),
        ("rejected", "TIMEOUT_TOO_LONG", False),
        ("rejected", "OUTPUT_TOO_LARGE", True),
        ("rejected", "UNREGISTERED_TOOL_REQUEST", True),
        ("rejected", "INVALID_ADAPTER_RESPONSE", True),
        ("rejected", "PROVIDER_MISMATCH", False),
        ("rejected", "PROVIDER_MISMATCH", True),
    ],
)
def test_llm_observations_preserve_pre_post_dispatch_and_unknown_usage(
    status: str, code: str | None, invoked: bool
) -> None:
    document = trace_doc(events())
    details = document["events"][1]["details"]
    details["status"] = {"completed": "succeeded", "provider_error": "error"}.get(status, status)
    observation = details["result"]["inference"]
    observation.update(status=status, error_code=code, adapter_invoked=invoked)
    if status != "completed":
        observation["resolved_model"] = None
    parsed = parse_trace_record_v2(document)
    actual = parsed.events[1].details.result.inference
    assert actual.adapter_invoked is invoked
    assert actual.usage.input_tokens.value == 0
    assert actual.usage.output_tokens.value is None
    assert actual.usage.output_tokens.availability == "unavailable"


@pytest.mark.parametrize(
    "changes",
    [
        {"error_code": "TIMEOUT"},
        {"resolved_model": None},
        {"adapter_invoked": False},
        {"status": "timeout", "error_code": "ADAPTER_FAILURE"},
        {"status": "rejected", "error_code": "INPUT_TOO_LARGE", "adapter_invoked": True},
        {"status": "rejected", "error_code": "OUTPUT_TOO_LARGE", "adapter_invoked": False},
        {
            "effective_settings": [
                {
                    "name": "seed",
                    "requested": None,
                    "effective": None,
                    "status": "not_requested",
                    "reason": None,
                }
            ]
            * 2
        },
    ],
)
def test_inconsistent_inference_claims_are_rejected(changes: Doc) -> None:
    document = trace_doc(events())
    document["events"][1]["details"]["result"]["inference"].update(changes)
    rejects(document)


@pytest.mark.parametrize(
    "mutation", ["trace_status", "request_observation", "call_id", "requested_model"]
)
def test_trace_and_observed_request_result_must_reconcile(mutation: str) -> None:
    document = trace_doc(events())
    details = document["events"][1]["details"]
    if mutation == "trace_status":
        details["status"] = "timeout"
    elif mutation == "request_observation":
        details["result"]["request_observation"] = {
            "status": "unavailable",
            "reason": "not-retained",
        }
    else:
        details["result"]["inference"][mutation] = (
            "different"
            if mutation == "call_id"
            else {**model_identity(), "model_id": "different-model"}
        )
    rejects(document)


def test_later_request_observation_does_not_rewrite_unavailable_start_basis() -> None:
    document = trace_doc(events())
    for event in document["events"]:
        event["basis"]["input"] = unavailable("not-assembled")
        event["details"]["operation"]["request"] = {
            "status": "unavailable",
            "reason": "not-assembled",
        }
    parsed = parse_trace_record_v2(document)
    assert parsed.events[0].basis.input.status == "unavailable"
    assert parsed.events[1].details.result.request_observation.status == "available"
    assert parsed.events[1].details.result.inference.adapter_invoked is True


@pytest.mark.parametrize(
    "mutation",
    [
        "succeeded_unavailable",
        "wrong_reason",
        "missing_diagnostic",
        "wrong_diagnostic",
        "kind_mismatch",
        "available_error",
    ],
)
def test_generic_failure_status_result_and_diagnostic_consistency(mutation: str) -> None:
    document = trace_doc(events("role_action", status="timeout"))
    details = document["events"][1]["details"]
    if mutation == "succeeded_unavailable":
        details["status"] = "succeeded"
    elif mutation == "wrong_reason":
        details["result"]["reason"] = "operation-error"
    elif mutation == "missing_diagnostic":
        details["diagnostics"] = []
    elif mutation == "wrong_diagnostic":
        details["diagnostics"][0]["code"] = "CANCELLED"
    elif mutation == "kind_mismatch":
        details["result"]["kind"] = "verification"
    else:
        document = trace_doc(events("role_action"))
        document["events"][1]["details"]["status"] = "error"
    rejects(document)


@pytest.mark.parametrize("mutation", ["actor_kind", "agent_id", "role"])
def test_actual_role_invocation_metadata_matches_actor(mutation: str) -> None:
    document = trace_doc(events("role_action"))
    actor = document["events"][0]["actor"]
    if mutation == "actor_kind":
        document["events"][0]["actor"] = {"kind": "component", "component_id": "wrong"}
    elif mutation == "agent_id":
        actor["agent_id"] = "different"
    else:
        actor["role"] = None
    rejects(document, "TRACE_CONTEXT_CHANGED")


def source_links() -> list[Doc]:
    def artifact(projection: str) -> Doc:
        return {
            "value": "a" * 64,
            "hash_algorithm": "sha-256",
            "canonicalization_id": "plan04-jcs-rfc8785-v1",
            "projection_id": projection,
        }

    return [
        {"kind": "input", "reference": input_ref("raw_evidence_sequence")},
        {
            "kind": "evidence",
            "reference": {
                "schema_id": "evidence_record",
                "schema_version": "2.0.0",
                "run_id": "run-1",
                "evidence_id": "synthetic-evidence",
            },
        },
        {
            "kind": "sop",
            "reference": {
                "schema_id": "sop_definition",
                "schema_version": "1.0.0",
                "sop_id": "synthetic-sop",
                "sop_data_version": "r1",
                "artifact_hash": artifact("sop-definition-document-r1"),
            },
        },
        {
            "kind": "dt_snapshot",
            "reference": {
                "schema_id": "dt_snapshot",
                "schema_version": "1.0.0",
                "dt_snapshot_id": "synthetic-dt",
                "dt_snapshot_version": "r1",
                "artifact_hash": artifact("dt-snapshot-document-r1"),
            },
        },
        {
            "kind": "dt_context",
            "reference": {
                "schema_id": "dt_context",
                "schema_version": "1.0.0",
                "context_id": "synthetic-context",
                "artifact_hash": artifact("dt-context-document-r1"),
            },
        },
    ]


def test_source_claims_reuse_exact_sop_dt_evidence_shapes_without_authenticating() -> None:
    current = events()
    current[0]["details"]["source_links"] = source_links()
    parsed = parse_trace_record_v2(trace_doc(current))
    assert len(parsed.events[0].details.source_links) == 5
    assert dump_trace_record_v2(parsed)["events"][0]["details"]["source_links"] == source_links()


@pytest.mark.parametrize(
    "mutation,code",
    [
        ("duplicate", "TRACE_SOURCE_LINK_INVALID"),
        ("evidence_scope", "TRACE_SCOPE_MISMATCH"),
        ("future_action", "TRACE_SOURCE_LINK_INVALID"),
        ("input_representation", "TRACE_SOURCE_LINK_INVALID"),
        ("projection", "TRACE_RESULT_MISMATCH"),
        ("schema", "UNKNOWN_SCHEMA_ID"),
        ("version", "UNSUPPORTED_SCHEMA_VERSION"),
    ],
)
def test_source_links_cannot_cross_scope_or_change_meaning(mutation: str, code: str) -> None:
    document = trace_doc(events())
    links = source_links()
    document["events"][0]["details"]["source_links"] = links
    if mutation == "duplicate":
        links.append(copy.deepcopy(links[0]))
    elif mutation == "evidence_scope":
        links[1]["reference"]["run_id"] = "different"
    elif mutation == "future_action":
        links.append({"kind": "action", "action_id": "future"})
    elif mutation == "input_representation":
        links[0]["reference"]["representation"] = "tool_arguments"
    elif mutation == "projection":
        links[2]["reference"]["artifact_hash"]["projection_id"] = "dt-context-document-r1"
    elif mutation == "schema":
        links[3]["reference"]["schema_id"] = "unknown"
    else:
        links[4]["reference"]["schema_version"] = "9.0.0"
    rejects(document, code)


@pytest.mark.parametrize(
    "mutation", ["ordinal_pair", "arguments", "contract_id", "contract_version", "missing_call"]
)
def test_tool_contract_and_request_links_are_checked(mutation: str) -> None:
    document = trace_doc(events("tool_call"))
    operation = document["events"][0]["details"]["operation"]
    if mutation == "ordinal_pair":
        operation["request_ordinal"] = 0
    elif mutation == "arguments":
        operation["arguments"] = available("structured_output")
    elif mutation == "contract_id":
        operation["input_contract"]["schema_id"] = "Not a family"
    elif mutation == "contract_version":
        operation["output_contract"]["schema_version"] = "v1"
    else:
        operation.update(requesting_call_id="missing", request_ordinal=0)
    rejects(document)


def test_tool_request_resolves_one_prior_successful_call_and_keeps_unavailable_arguments() -> None:
    llm = events()
    declaration = {"name": "synthetic-read", "version": "1.0.0"}
    for event in llm:
        event["details"]["operation"]["request"]["allowed_tools"] = [declaration]
    llm[1]["details"]["result"]["request_observation"]["allowed_tools"] = [declaration]
    tool = events("tool_call", "tool-1")
    for event in tool:
        event["details"]["operation"].update(
            requesting_call_id="action-1-call",
            request_ordinal=0,
            arguments=unavailable("not-retained"),
        )
    parse_trace_record_v2(trace_doc(llm, tool))
    duplicate = events(action_id="duplicate")
    for event in duplicate:
        event["details"]["operation"]["request"]["call_id"] = "action-1-call"
        event["details"]["operation"]["request"]["input"] = input_ref(
            "inference_request", "action-1-call"
        )
    duplicate[1]["details"]["result"]["inference"]["call_id"] = "action-1-call"
    duplicate[1]["details"]["result"]["request_observation"] = copy.deepcopy(
        duplicate[0]["details"]["operation"]["request"]
    )
    rejects(trace_doc(llm, duplicate, tool), "TRACE_SOURCE_LINK_INVALID")


@pytest.mark.parametrize("status", ["rejected", "error", "timeout", "cancelled"])
def test_tool_dispatch_observation_is_distinct_from_output(status: str) -> None:
    document = trace_doc(events("tool_call"))
    details = document["events"][1]["details"]
    details["status"] = status
    details["result"].update(
        handler_invoked=status != "rejected",
        output=unavailable("not-applicable" if status == "rejected" else "not-retained"),
    )
    parse_trace_record_v2(document)


@pytest.mark.parametrize(
    "mutation",
    [
        "representation",
        "success_not_invoked",
        "success_no_output",
        "rejected_invoked",
        "rejected_output",
        "error_not_invoked",
    ],
)
def test_tool_result_cannot_fabricate_dispatch_or_success(mutation: str) -> None:
    document = trace_doc(events("tool_call"))
    details = document["events"][1]["details"]
    result = details["result"]
    if mutation == "representation":
        result["output"] = available("tool_arguments")
    elif mutation == "success_not_invoked":
        result["handler_invoked"] = False
    elif mutation == "success_no_output":
        result["output"] = unavailable()
    elif mutation == "rejected_invoked":
        details["status"] = "rejected"
    elif mutation == "rejected_output":
        details["status"] = "rejected"
        result["handler_invoked"] = False
    else:
        details["status"] = "error"
        result["handler_invoked"] = False
    rejects(document, "TRACE_RESULT_MISMATCH")


@pytest.mark.parametrize(
    "mutation",
    [
        "raw_basis",
        "wrong_scope",
        "nonadjacent",
        "evaluation_receipt",
        "commit_without_receipt",
        "rules",
    ],
)
def test_state_evaluation_and_commit_claims_are_structurally_distinct(mutation: str) -> None:
    document = trace_doc(events("state_transition"))
    start, finish = document["events"]
    if mutation == "raw_basis":
        start["basis"] = {"kind": "raw_evidence", "state_version": None, "input": unavailable()}
    elif mutation == "wrong_scope":
        finish["details"]["result"]["after"]["run_id"] = "different"
    elif mutation == "nonadjacent":
        finish["details"]["result"]["after"]["state_version"] = 2
    elif mutation == "evaluation_receipt":
        finish["details"]["result"]["commitment"] = {
            "status": "receipt",
            "receipt_id": "not-trusted",
        }
    elif mutation == "commit_without_receipt":
        for event in (start, finish):
            event["details"]["operation"]["operation"] = "commit_delta"
    else:
        start["details"]["operation"]["delta"]["transition_rules_version"] = "routing-rules-r1"
    rejects(document)


def test_receipt_reference_is_inspection_only_and_does_not_verify_committed_state() -> None:
    document = trace_doc(events("state_transition"))
    for event in document["events"]:
        event["details"]["operation"]["operation"] = "commit_delta"
    document["events"][1]["details"]["result"]["commitment"] = {
        "status": "receipt",
        "receipt_id": "unverified-receipt",
    }
    parsed = parse_trace_record_v2(document)
    assert parsed.events[1].details.result.commitment.receipt_id == "unverified-receipt"
    assert not hasattr(parsed, "verified_commit")


def accepted_terminal_claim() -> Doc:
    validation = events("validation", "validation-1")
    verification = events("verification", "verification-1")
    acceptance = events("role_action", "acceptance-1")
    acceptance[0]["details"]["source_links"] = [
        {"kind": "input", "reference": input_ref("structured_output")}
    ]
    terminal = events("terminal_decision", "terminal-1")
    terminal[1]["details"]["result"].update(
        disposition="accepted", acceptance_action_id="acceptance-1"
    )
    return trace_doc(validation, verification, acceptance, terminal)


def test_terminal_claims_resolve_gates_but_do_not_authorize_acceptance() -> None:
    parsed = parse_trace_record_v2(accepted_terminal_claim())
    assert parsed.events[-1].details.result.disposition == "accepted"
    assert not hasattr(parsed, "accepted_output")
    # Invalid/uncertain service verdicts are valid observations, not valid acceptance.
    document = trace_doc(events("validation"), events("verification", "verification-other"))
    document["events"][1]["details"]["result"]["verdict"] = "invalid"
    document["events"][3]["details"]["result"]["verdict"] = "uncertain"
    parse_trace_record_v2(document)


@pytest.mark.parametrize(
    "mutation",
    [
        "proposal_with_acceptance",
        "accepted_without_acceptance",
        "missing_gate",
        "same_gate",
        "invalid_validation",
        "uncertain_verification",
        "wrong_candidate",
        "wrong_gate_basis",
        "acceptance_failed",
        "acceptance_basis",
        "unlinked_candidate",
    ],
)
def test_terminal_events_cannot_satisfy_their_own_gates(mutation: str) -> None:
    document = accepted_terminal_claim()
    last = document["events"][-1]["details"]
    if mutation == "proposal_with_acceptance":
        last["result"]["disposition"] = "proposal"
    elif mutation == "accepted_without_acceptance":
        last["result"]["acceptance_action_id"] = None
    elif mutation == "missing_gate":
        last["result"]["acceptance_action_id"] = "terminal-1"
    elif mutation == "same_gate":
        last["result"]["acceptance_action_id"] = "validation-1"
    elif mutation == "invalid_validation":
        document["events"][1]["details"]["result"]["verdict"] = "invalid"
    elif mutation == "uncertain_verification":
        document["events"][3]["details"]["result"]["verdict"] = "uncertain"
    elif mutation == "wrong_candidate":
        for event in document["events"][:2]:
            event["details"]["operation"]["candidate"]["input_id"] = "different-output"
    elif mutation == "wrong_gate_basis":
        for event in document["events"][:2]:
            event["basis"]["input"] = unavailable("not-retained")
    elif mutation == "acceptance_failed":
        failed = events("role_action", "acceptance-1", status="error")
        document["events"][4:6] = failed
        for index, event in enumerate(document["events"]):
            event["sequence"] = index
    elif mutation == "acceptance_basis":
        for event in document["events"][4:6]:
            event["basis"]["input"] = unavailable("not-retained")
    else:
        document["events"][4]["details"]["source_links"] = []
    rejects(document)


@pytest.mark.parametrize(
    "kind,field",
    [
        ("validation", "finding_action_ids"),
        ("verification", "finding_action_ids"),
        ("routing", "related_action_ids"),
    ],
)
def test_finding_and_routing_links_must_resolve_prior_local_actions(kind: str, field: str) -> None:
    prefix = events("role_action", "prefix")
    current = events(kind, "current")
    current[1]["details"]["result"][field] = ["prefix"]
    current[0]["details"]["source_links"] = [{"kind": "action", "action_id": "prefix"}]
    parse_trace_record_v2(trace_doc(prefix, current))
    current[1]["details"]["result"][field] = ["missing"]
    rejects(trace_doc(prefix, current), "TRACE_SOURCE_LINK_INVALID")


@pytest.mark.parametrize("kind", ["validation", "verification", "terminal_decision"])
def test_validation_verification_terminal_candidates_must_be_structured_outputs(kind: str) -> None:
    document = trace_doc(events(kind))
    document["events"][0]["details"]["operation"]["candidate"] = input_ref("tool_arguments")
    rejects(document, "TRACE_RESULT_MISMATCH")


@pytest.mark.parametrize(
    "limit,value",
    [
        ("max_actions", 0),
        ("max_events", 1),
        ("max_total_bytes", 1),
        ("max_event_bytes", 1),
        ("max_diagnostics_per_action", 0),
        ("max_parent_depth", -1),
        ("max_source_links_per_action", -1),
        ("max_event_bytes", 1.0),
    ],
)
def test_explicit_finite_resource_limits_are_required(limit: str, value: object) -> None:
    document = trace_doc(events())
    document["limits"][limit] = value
    rejects(document)


def test_byte_reservations_prevent_an_unfinishable_accepted_start() -> None:
    document = trace_doc(events()[:1], sealed=False)
    document["limits"]["max_total_bytes"] = 999999
    # Compute the exact wire bytes and separately account for the reserved finish.
    for _ in range(4):
        actual = len(json.dumps(document, ensure_ascii=False, separators=(",", ":")).encode())
        document["limits"]["max_total_bytes"] = (
            actual + document["limits"]["max_event_bytes"] + 1 + 2
        )
    parsed = parse_trace_record_v2(document)
    assert len(trace_record_v2_json_bytes(parsed)) < document["limits"]["max_total_bytes"]
    document["limits"]["max_total_bytes"] -= 1
    rejects(document, "TRACE_LIMIT_EXCEEDED")


def test_action_source_diagnostic_and_event_byte_bounds_are_enforced() -> None:
    document = trace_doc(events(), events(action_id="second"))
    document["limits"].update(max_actions=1, max_events=2)
    rejects(document, "TRACE_LIMIT_EXCEEDED")
    document = trace_doc(events())
    document["events"][0]["details"]["source_links"] = source_links()
    document["limits"]["max_source_links_per_action"] = 1
    rejects(document, "TRACE_LIMIT_EXCEEDED")
    document = trace_doc(events(status="error"))
    document["events"][1]["details"]["diagnostics"] *= 2
    document["limits"]["max_diagnostics_per_action"] = 1
    rejects(document, "TRACE_LIMIT_EXCEEDED")
    document = trace_doc(events())
    document["limits"]["max_event_bytes"] = 100
    rejects(document, "TRACE_LIMIT_EXCEEDED")


def test_pure_inspection_has_no_input_carryover_or_runtime_side_effect() -> None:
    document = trace_doc(events())
    parsed = parse_trace_record_v2(document)
    document["events"][0]["actor"]["component_id"] = "changed-after-parse"
    assert (
        dump_trace_record_v2(parsed)["events"][0]["actor"]["component_id"]
        == "synthetic-orchestrator"
    )
    other = trace_doc(events())
    other["run_id"] = "run-2"
    for event in other["events"]:
        event["run_id"] = "run-2"
    assert parse_trace_record_v2(other).run_id == "run-2"
    assert dump_trace_record_v2(parsed)["run_id"] == "run-1"


def test_source_serializers_cannot_replace_the_original_declared_values() -> None:
    class DifferentSerialization(schema.ComponentActor):
        @model_serializer
        def replacement(self) -> Doc:
            return {"kind": "component", "component_id": "forged-by-serializer"}

    parsed = parse_trace_record_v2(trace_doc(events()))
    altered = []
    for event in parsed.events:
        actor = DifferentSerialization(kind="component", component_id="original-actual-value")
        altered.append(event.model_copy(update={"actor": actor}))
    checked = parse_trace_record_v2(parsed.model_copy(update={"events": tuple(altered)}))
    assert (
        dump_trace_record_v2(checked)["events"][0]["actor"]["component_id"]
        == "original-actual-value"
    )


def test_missing_required_model_attributes_and_private_actual_attributes_do_not_get_filled() -> (
    None
):
    parsed = parse_trace_record_v2(trace_doc(events()))
    del parsed.events[0].actor.__dict__["component_id"]
    rejects(parsed, "TRACE_RESULT_MISMATCH")
    parsed = parse_trace_record_v2(trace_doc(events()))
    parsed.events[0].actor.__dict__["_private_actual_attribute"] = SECRET
    rejects(parsed, "TRACE_RESULT_MISMATCH")


def test_normalized_location_tokens_round_trip_without_arbitrary_keys() -> None:
    document = trace_doc(events(status="timeout"))
    document["events"][1]["details"]["diagnostics"][0]["location"] = [
        {"kind": "field", "name": "events"},
        {"kind": "index", "value": 0},
        {"kind": "unrecognized"},
    ]
    assert dump_trace_record_v2(parse_trace_record_v2(document)) == document


def test_open_admission_reserves_seal_bytes_at_the_exact_boundary() -> None:
    pair = events()
    document = trace_doc(pair)

    def encode(value: object) -> bytes:
        return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()

    document["limits"]["max_event_bytes"] = len(encode(pair[1]))
    assert len(encode(pair[1])) >= len(encode(pair[0]))
    for _ in range(4):
        document["limits"]["max_total_bytes"] = len(encode(document))
    sealed_size = len(encode(document))
    assert sealed_size == document["limits"]["max_total_bytes"]
    parse_trace_record_v2(document)
    document["capture_status"] = "open"
    assert len(encode(document)) == sealed_size - 2
    parse_trace_record_v2(document)
    start_only = copy.deepcopy(document)
    start_only["events"] = start_only["events"][:1]
    parse_trace_record_v2(start_only)
    for candidate in (document, start_only):
        candidate["limits"]["max_total_bytes"] -= 1
        rejects(candidate, "TRACE_LIMIT_EXCEEDED")


def test_empty_open_capture_remains_readable_without_an_admitted_action() -> None:
    document = trace_doc(sealed=False)
    for _ in range(4):
        document["limits"]["max_total_bytes"] = len(
            json.dumps(document, separators=(",", ":")).encode()
        )
    assert parse_trace_record_v2(document).events == ()
    document["capture_status"] = "sealed"
    rejects(document, "TRACE_LIMIT_EXCEEDED")


@pytest.mark.parametrize(
    "declaration",
    [
        [],
        [{"name": "another-tool", "version": "1.0.0"}],
        [{"name": "synthetic-read", "version": "2.0.0"}],
        [{"name": "synthetic-read", "version": "1.0.0"}],
        pytest.param(None, id="unavailable-request-remains-unknown"),
    ],
)
@pytest.mark.parametrize("status", ["succeeded", "rejected", "error", "timeout", "cancelled"])
def test_model_linked_tool_dispatch_checks_known_declarations_and_preserves_unknowns(
    declaration: list[Doc] | None,
    status: str,
) -> None:
    llm = events()
    if declaration is None:
        observation = {"status": "unavailable", "reason": "not-retained"}
        for event in llm:
            event["details"]["operation"]["request"] = observation
        llm[1]["details"]["result"]["request_observation"] = observation
    else:
        for event in llm:
            event["details"]["operation"]["request"]["allowed_tools"] = declaration
        llm[1]["details"]["result"]["request_observation"]["allowed_tools"] = declaration
    tool = events("tool_call", "tool-1")
    for event in tool:
        event["details"]["operation"].update(requesting_call_id="action-1-call", request_ordinal=0)
    dispatched = status != "rejected"
    if not dispatched:
        tool[1]["details"].update(
            status="rejected",
            result={
                "kind": "tool_call",
                "observation": "available",
                "handler_invoked": False,
                "output": unavailable("not-applicable"),
            },
        )
    elif status != "succeeded":
        tool[1]["details"]["status"] = status
        tool[1]["details"]["result"]["output"] = unavailable("not-retained")
    document = trace_doc(llm, tool)
    exact = declaration == [{"name": "synthetic-read", "version": "1.0.0"}]
    if dispatched and declaration is not None and not exact:
        rejects(document, "TRACE_SOURCE_LINK_INVALID")
    else:
        parsed = parse_trace_record_v2(document)
        if declaration is None and status == "succeeded":
            assert parsed.events[1].details.result.request_observation.status == "unavailable"
            assert parsed.events[3].details.result.handler_invoked is True
    # A pending attempt has no observed dispatch and remains a legitimate open capture.
    parse_trace_record_v2(trace_doc(llm, tool[:1], sealed=False))
