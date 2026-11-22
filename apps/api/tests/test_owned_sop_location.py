"""Owned-location contract parity and adversarial recomputation, no inference."""

import json
from collections.abc import Callable

import pytest
from location_fixtures import Environment, location_definition
from pydantic import ValidationError
from sop_fixtures import Doc
from test_digital_twin_snapshot import _document, _entities, _entity, _relation, _relations

from incident_platform.contracts.envelope import EnvelopeError
from incident_platform.contracts.raw_evidence import RawSourceError
from incident_platform.digital_twin.context import DtContextValidationError
from incident_platform.digital_twin.context_ports import ContextAccessDenied
from incident_platform.sop.loader import load_sop_definition_json
from incident_platform.sop.location_definition import (
    SopSourceRefV2,
    load_sop_definition_v2,
    sop_reference_v2,
)
from incident_platform.sop.location_io import (
    evaluation_reference_v2,
    load_raw_evaluation_v2,
    load_state_evaluation_v2,
)
from incident_platform.sop.location_models import RawSopEvaluationV2, SopEvaluationV2


@pytest.mark.parametrize("representation", ["raw", "state"])
def test_owned_location_and_exact_round_trip(representation: str) -> None:
    env = Environment()
    result = env.evaluate(representation)
    step = result.steps[0]
    assert step.applicability == "applicable"
    fact = step.requirements[0]
    assert (fact.status, fact.value, fact.reason_code) == ("known", "room-1", "KNOWN_VALUE")
    assert set(fact.source_refs[0].proof_relation_ids) == {
        "asset-location",
        "contains-room",
        "contains-area",
    }
    assert fact.source_refs[0].candidate_entity_ids == ()
    reader = load_raw_evaluation_v2 if representation == "raw" else load_state_evaluation_v2
    assert reader(result.model_dump_json()) == result
    env.owner.evaluations[result.evaluation_id] = result.model_dump_json().encode()
    assert (
        getattr(env, representation).verify_retained(evaluation_reference_v2(result), env.owner)
        == result
    )
    if representation == "raw":
        assert "state" not in result.model_dump_json()


@pytest.mark.parametrize("representation", ["raw", "state"])
@pytest.mark.parametrize(
    "case,expected",
    [
        ("ambiguous", "unknown"),
        ("unlocated", "missing"),
        ("incomplete", "unknown"),
        ("stale", "unknown"),
        ("future", "unknown"),
        ("nodes", "unknown"),
        ("depth", "unknown"),
    ],
)
def test_unresolved_graph_is_never_false(representation: str, case: str, expected: str) -> None:
    doc = _document()
    args = {}
    if case == "ambiguous":
        _entities(doc).append(_entity("room-2", "room"))
        _relations(doc).append(_relation("other-location", "located_in", "asset-1", "room-2"))
    elif case == "unlocated":
        doc["relations"] = [r for r in _relations(doc) if r["relation_id"] != "asset-location"]
    elif case == "incomplete":
        args["complete"] = False
    elif case == "stale":
        args["as_of"] = "2026-10-24T03:00:02Z"
    elif case == "future":
        args["as_of"] = "2026-10-24T02:59:59Z"
    elif case == "nodes":
        args["max_nodes"] = 1
    elif case == "depth":
        args["max_depth"] = 1
    env = Environment(document=doc, **args)
    step = env.evaluate(representation).steps[0]
    assert step.applicability == "unknown"
    fact = step.requirements[0]
    assert fact.status == expected and fact.value is None
    assert step.mandatory_unknown == ("location",)
    if case == "ambiguous":
        assert fact.source_refs[0].candidate_entity_ids == ("room-1", "room-2")
        assert {"asset-location", "other-location"} <= set(fact.source_refs[0].proof_relation_ids)


@pytest.mark.parametrize("representation", ["raw", "state"])
def test_missing_owner_and_revoked_permission_fail_closed(representation: str) -> None:
    env = Environment()
    if representation == "raw":
        env.raw_env.policy.historical = None
    else:
        env.state_env.policy.recorded = None
    with pytest.raises((RawSourceError, ContextAccessDenied, DtContextValidationError)):
        env.evaluate(representation)


@pytest.mark.parametrize("representation", ["raw", "state"])
@pytest.mark.parametrize("tamper", ["value", "proof", "applicability"])
def test_rehashed_candidate_does_not_authorize_its_findings(
    representation: str, tamper: str
) -> None:
    env = Environment()
    original = env.evaluate(representation)
    data = original.model_dump(mode="json")
    if tamper == "value":
        data["steps"][0]["requirements"][0]["value"] = "room-2"
    elif tamper == "proof":
        data["steps"][0]["requirements"][0]["source_refs"][0]["proof_relation_ids"] = []
    else:
        data["steps"][0]["applicability"] = "not_applicable"
    forged = type(original).model_validate(data)
    env.owner.evaluations[forged.evaluation_id] = forged.model_dump_json().encode()
    with pytest.raises(RawSourceError, match="recomputation"):
        getattr(env, representation).verify_retained(evaluation_reference_v2(forged), env.owner)


@pytest.mark.parametrize("representation", ["raw", "state"])
def test_complete_query_binding_and_detached_selector(representation: str) -> None:
    env = Environment()
    selection = getattr(env, representation + "_selection")
    data = selection.model_dump()
    data["contexts"][0]["query"]["as_of"] = "2026-10-24T03:00:00.000001Z"
    changed = type(selection).model_validate(data)
    with pytest.raises(RawSourceError, match="scope/query|State/query"):
        getattr(env, representation).evaluate("changed", changed)
    original_sop = env.owner.sop_json

    def mutate(ref: SopSourceRefV2) -> bytes | None:
        object.__setattr__(ref, "sop_data_version", "forged")
        return original_sop(ref)

    env.owner.sop_json = mutate
    assert env.evaluate(representation).selection.sop == selection.sop


@pytest.mark.parametrize("representation", ["raw", "state"])
def test_other_target_cannot_satisfy_location(representation: str) -> None:
    env = Environment(target_entity_id="room-1")
    fact = env.evaluate(representation).steps[0].requirements[0]
    assert fact.status == "missing"
    assert fact.source_refs == ()


def test_exact_new_reader_and_v1_rejection() -> None:
    source = location_definition()
    parsed = load_sop_definition_v2(json.dumps(source))
    assert sop_reference_v2(parsed).schema_version == "2.0.0"
    with pytest.raises(EnvelopeError):
        load_sop_definition_json(json.dumps(source))
    source["schema_version"] = "1.0.0"
    with pytest.raises(EnvelopeError):
        load_sop_definition_v2(json.dumps(source))
    with pytest.raises(RawSourceError):
        load_sop_definition_v2("[]")


@pytest.mark.parametrize("change", ["duplicate", "predicate", "target", "source", "extra"])
def test_source_validation(change: str) -> None:
    doc = location_definition()
    step = doc["steps"][0]
    if change == "duplicate":
        step["requirements"] *= 2
    elif change == "predicate":
        step["applicability"] = {"op": "equals", "requirement_id": "absent", "expected": "room-1"}
    elif change == "target":
        step["transitions"] = [
            {
                "transition_id": "t",
                "target_step_id": "absent",
                "condition": {"op": "literal", "value": True},
            }
        ]
    elif change == "source":
        step["requirements"][0]["source_specs"][0]["kind"] = "invented"
    else:
        doc["authority_granted"] = True
    with pytest.raises(ValidationError):
        load_sop_definition_v2(json.dumps(doc))


def test_raw_selection_rejects_state_before_any_owner() -> None:
    env = Environment()
    data = env.raw_selection.model_dump()
    data["state"] = env.state_selection.state.model_dump()
    with pytest.raises(ValidationError):
        env.raw.evaluate("invalid", data)


@pytest.mark.parametrize("representation", ["raw", "state"])
@pytest.mark.parametrize(
    "values,status",
    [([True], "known"), ([False], "known"), ([True, False], "conflicted"), ([], "missing")],
)
def test_native_evidence_semantics_and_complete_owned_catalogue(
    representation: str, values: list[bool], status: str
) -> None:
    from sop_engine_fixtures import definition, evidence

    doc = definition()
    doc["schema_version"] = "2.0.0"
    records = [
        evidence({"samples": [{"flag": value}]}, suffix=str(i)) for i, value in enumerate(values)
    ]
    env = Environment(sop=doc, records=records)
    result = env.evaluate(representation)
    fact = result.steps[0].requirements[0]
    assert fact.status == status
    assert result.steps[0].applicability == (
        "applicable" if values == [True] else "not_applicable" if values == [False] else "unknown"
    )
    if values:
        assert fact.source_refs[0].evidence_id == "synthetic-0"
    if representation == "state" and values:
        selected = env.state_selection.model_dump()
        selected["evidence_sources"] = []
        with pytest.raises(RawSourceError, match="complete State evidence"):
            env.state.evaluate("invalid", selected)


@pytest.mark.parametrize("representation", ["raw", "state"])
@pytest.mark.parametrize(
    "attribute,status",
    [
        (None, "missing"),
        ({"status": "known", "value": "room-1"}, "known"),
        ({"status": "unknown", "reason": "Not observed"}, "unknown"),
    ],
)
def test_existing_typed_attributes_remain_distinct_from_topology(
    representation: str, attribute: Doc | None, status: str
) -> None:
    doc = _document()
    if attribute is not None:
        for entity in _entities(doc):
            entity["attributes"] = {"sample": attribute}
    sop = location_definition()
    sop["steps"][0]["requirements"][0]["source_specs"] = [
        {"kind": "dt_attribute", "entity_id": "asset-1", "attribute_id": "sample"}
    ]
    env = Environment(document=doc, sop=sop, selected_attribute_ids=("sample",))
    fact = env.evaluate(representation).steps[0].requirements[0]
    assert fact.status == status
    assert fact.source_refs[0].kind == "dt_attribute"


@pytest.mark.parametrize("representation", ["raw", "state"])
def test_read_permission_never_satisfies_operator_authority(representation: str) -> None:
    sop = location_definition()
    requirement = sop["steps"][0]["requirements"][0]
    requirement.update(
        kind="authority",
        value_type={"kind": "boolean"},
        source_specs=[{"kind": "operator_grant", "authority_id": "physical-action"}],
    )
    env = Environment(sop=sop)
    fact = env.evaluate(representation).steps[0].requirements[0]
    assert (fact.status, fact.reason_code, fact.source_refs) == (
        "unknown",
        "SOURCE_POLICY_UNAVAILABLE",
        (),
    )


@pytest.mark.parametrize("representation", ["raw", "state"])
def test_missing_context_owner_and_no_context_are_distinct(representation: str) -> None:
    env = Environment()
    service = getattr(env, representation)
    service.contexts = None
    with pytest.raises(RawSourceError, match="owner is required"):
        env.evaluate(representation)
    selected = getattr(env, representation + "_selection").model_dump()
    selected["contexts"] = []
    result = service.evaluate("none", selected)
    assert result.steps[0].requirements[0].reason_code == "SOURCE_POLICY_UNAVAILABLE"


@pytest.mark.parametrize("representation", ["raw", "state"])
@pytest.mark.parametrize(
    "failure", [RuntimeError("owner failure"), __import__("asyncio").CancelledError()]
)
def test_dependency_failure_and_cancellation_propagate_unchanged(
    representation: str, failure: BaseException
) -> None:
    env = Environment()

    def fail(reference: SopSourceRefV2) -> bytes | None:
        raise failure

    env.owner.sop_json = fail
    with pytest.raises(type(failure)) as error:
        env.evaluate(representation)
    assert error.value is failure


@pytest.mark.parametrize("representation", ["raw", "state"])
def test_missing_sop_wrong_source_and_duplicate_context_rejected(representation: str) -> None:
    env = Environment()
    original = env.owner.sop
    env.owner.sop = None
    with pytest.raises(RawSourceError, match="unavailable"):
        env.evaluate(representation)
    altered = json.loads(original)
    altered["sop_data_version"] = "another"
    env.owner.sop = json.dumps(altered).encode()
    with pytest.raises(RawSourceError, match="differs from selected"):
        env.evaluate(representation)
    env.owner.sop = original
    selected = getattr(env, representation + "_selection").model_dump()
    selected["contexts"] *= 2
    with pytest.raises(RawSourceError, match="duplicate retained context"):
        getattr(env, representation).evaluate("duplicate", selected)


@pytest.mark.parametrize("representation", ["raw", "state"])
def test_candidate_missing_or_reference_mismatch_rejected(representation: str) -> None:
    env = Environment()
    result = env.evaluate(representation)
    ref = evaluation_reference_v2(result)
    service = getattr(env, representation)
    with pytest.raises(RawSourceError, match="unavailable"):
        service.verify_retained(ref, env.owner)
    forged = result.model_copy(update={"evaluation_id": "other"})
    env.owner.evaluations[result.evaluation_id] = forged.model_dump_json().encode()
    with pytest.raises(RawSourceError, match="differs from exact"):
        service.verify_retained(ref, env.owner)


@pytest.mark.parametrize("reader", [load_raw_evaluation_v2, load_state_evaluation_v2])
def test_evaluation_readers_reject_wrong_envelope_and_nonobject(
    reader: Callable[[str | bytes], RawSopEvaluationV2 | SopEvaluationV2],
) -> None:
    with pytest.raises(RawSourceError):
        reader("null")
    with pytest.raises(EnvelopeError):
        reader('{"schema_id":"sop_evaluation","schema_version":"1.0.0"}')


def test_legacy_readers_refuse_new_evaluation_without_implicit_adaptation() -> None:
    from incident_platform.sop.evaluation import parse_sop_evaluation
    from incident_platform.sop.raw_sources import RawSopEvaluation

    env = Environment()
    with pytest.raises(EnvelopeError):
        parse_sop_evaluation(env.evaluate("state").model_dump())
    with pytest.raises(ValidationError):
        RawSopEvaluation.model_validate(env.evaluate("raw").model_dump())


@pytest.mark.parametrize("representation", ["raw", "state"])
def test_cross_representation_sources_are_rejected_by_exact_reader(representation: str) -> None:
    env = Environment()
    raw, state = (env.evaluate("raw"), env.evaluate("state"))
    result, other = (raw, state) if representation == "raw" else (state, raw)
    data = result.model_dump(mode="json")
    data["steps"][0]["requirements"][0]["source_refs"] = other.model_dump(mode="json")["steps"][0][
        "requirements"
    ][0]["source_refs"]
    with pytest.raises(ValidationError):
        type(result).model_validate(data)


def test_raw_finding_cannot_smuggle_state_conflict_id() -> None:
    env = Environment()
    result = env.evaluate("raw")
    data = result.model_dump(mode="json")
    data["steps"][0]["requirements"][0].update(
        status="conflicted",
        value=None,
        reason_code="SOURCE_CONFLICT",
        conflict_refs=["state-conflict"],
    )
    with pytest.raises(ValidationError):
        type(result).model_validate(data)


@pytest.mark.parametrize("representation", ["raw", "state"])
@pytest.mark.parametrize(
    "operator,expected", [("not", "not_applicable"), ("all", "applicable"), ("any", "applicable")]
)
def test_v2_predicates_and_transitions_reuse_strict_kleene_logic(
    representation: str, operator: str, expected: str
) -> None:
    doc = location_definition()
    equality = {"op": "equals", "requirement_id": "location", "expected": "room-1"}
    predicate = (
        {"op": operator, "operand": equality}
        if operator == "not"
        else {"op": operator, "operands": [equality, {"op": "literal", "value": True}]}
    )
    doc["steps"][0]["applicability"] = predicate
    doc["steps"][0]["transitions"] = [
        {
            "transition_id": "repeat",
            "target_step_id": "step-a",
            "condition": {"op": "literal", "value": True},
        }
    ]
    result = Environment(sop=doc).evaluate(representation).steps[0]
    assert result.applicability == expected
    assert result.transition_results == (
        ("repeat", "true" if expected == "applicable" else "false"),
    )


@pytest.mark.parametrize("representation", ["raw", "state"])
def test_out_of_vocabulary_location_rejects_instead_of_coercion(representation: str) -> None:
    doc = location_definition()
    doc["steps"][0]["requirements"][0]["value_type"]["allowed_values"] = ["different-room"]
    with pytest.raises(RawSourceError, match="outside declared enum"):
        Environment(sop=doc).evaluate(representation)


@pytest.mark.parametrize(
    "case",
    ["duplicate_step", "duplicate_action", "enum_expected", "boolean_expected", "projection"],
)
def test_additional_v2_shape_failures(case: str) -> None:
    from sop_engine_fixtures import definition

    doc = location_definition()
    if case == "duplicate_step":
        doc["steps"] *= 2
    elif case == "duplicate_action":
        doc["steps"][0]["action_templates"] *= 2
    elif case == "enum_expected":
        doc["steps"][0]["applicability"] = {
            "op": "equals",
            "requirement_id": "location",
            "expected": True,
        }
    elif case == "boolean_expected":
        doc = definition()
        doc["schema_version"] = "2.0.0"
        doc["steps"][0]["applicability"]["expected"] = "true"
    else:
        reference = sop_reference_v2(load_sop_definition_v2(json.dumps(doc))).model_dump()
        reference["artifact_hash"]["projection_id"] = "sop-definition-document-r1"
        from incident_platform.sop.location_definition import SopSourceRefV2

        with pytest.raises(ValidationError):
            SopSourceRefV2.model_validate(reference)
        return
    with pytest.raises(ValidationError):
        load_sop_definition_v2(json.dumps(doc))


@pytest.mark.parametrize("representation", ["raw", "state"])
def test_unknown_step_cannot_be_selected(representation: str) -> None:
    env = Environment()
    selection = getattr(env, representation + "_selection").model_dump()
    selection["step_ids"] = ["absent"]
    with pytest.raises(RawSourceError, match="step does not exist"):
        getattr(env, representation).evaluate("wrong", selection)


def test_stale_state_and_wrong_owned_evidence_identity_rejected() -> None:
    from sop_engine_fixtures import definition, evidence

    doc = definition()
    doc["schema_version"] = "2.0.0"
    env = Environment(sop=doc, records=[evidence({"samples": [{"flag": True}]})])
    owned = env.owner.state
    state = json.loads(owned)
    state["run_id"] = "another"
    for reference in state["evidence_refs"]:
        reference["run_id"] = "another"
    env.owner.state = json.dumps(state).encode()
    from incident_platform.state.binding import StateBindingValidationError

    with pytest.raises(StateBindingValidationError):
        env.evaluate("state")
    env.owner.state = owned
    record = json.loads(env.owner.evidence["synthetic-a"])
    record["evidence_id"] = "wrong"
    env.owner.evidence["synthetic-a"] = json.dumps(record).encode()
    with pytest.raises(RawSourceError, match="owned evidence differs"):
        env.evaluate("state")
