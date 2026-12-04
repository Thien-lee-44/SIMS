"""Procedure checks use matching locations and reject changed source data."""

import json
from collections.abc import Callable

import pytest
from location_sop_test_setup import Environment, case_procedure, location_definition
from pydantic import ValidationError
from sop_definition_test_data import Doc
from test_saved_digital_twin_map import _document, _entities, _entity, _relation, _relations

from incident_platform.contracts.procedure_applicability import (
    SOP_APPLICABILITY_UNKNOWN,
    SOP_APPLIES,
    SOP_DOES_NOT_APPLY,
)
from incident_platform.contracts.procedure_check_codes import (
    KNOWN_VALUE,
    SOURCE_CONFLICT,
    SOURCE_POLICY_UNAVAILABLE,
)
from incident_platform.contracts.raw_evidence import RawSourceError
from incident_platform.digital_twin.context import DtContextValidationError
from incident_platform.digital_twin.context_interfaces import ContextAccessDenied
from incident_platform.sop.definition_io import SopValidationError, load_sop_definition_json
from incident_platform.sop.evaluation_sources import SOP_TRUTH_FALSE, SOP_TRUTH_TRUE
from incident_platform.sop.location_definition import (
    CaseProcedureRef,
    case_procedure_reference,
    load_case_source_procedure,
)
from incident_platform.sop.location_evaluation import SOP_LOCATION_CONTEXT_MISMATCH
from incident_platform.sop.location_evaluation_io import (
    case_evaluation_reference,
    load_raw_case_evaluation,
    load_state_case_evaluation,
)
from incident_platform.sop.location_models import RawCaseSopEvaluation, StateCaseSopEvaluation
from incident_platform.sop.raw_evaluation import SopCheckKind


@pytest.mark.parametrize("representation", ["raw", "state"])
def test_sop_location_result_keeps_source_details_after_save_and_read(representation: str) -> None:
    env = Environment()
    result = env.evaluate(representation)
    step = result.steps[0]
    assert step.applicability == SOP_APPLIES
    fact = step.requirements[0]
    assert (fact.status, fact.value, fact.reason_code) == ("known", "room-1", KNOWN_VALUE)
    assert set(fact.source_refs[0].proof_relation_ids) == {
        "asset-location",
        "contains-room",
        "contains-area",
    }
    assert fact.source_refs[0].candidate_entity_ids == ()
    reader = load_raw_case_evaluation if representation == "raw" else load_state_case_evaluation
    assert reader(result.model_dump_json()) == result
    assert result.schema_id == (SopCheckKind.EVIDENCE_LOCATION if representation == "raw"
                                else SopCheckKind.STATE_LOCATION)
    assert "schema_version" not in result.model_dump()
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        reader(json.dumps({**result.model_dump(mode="json"), "schema_version": "unexpected_format"}))
    env.source_reader.evaluations[result.evaluation_id] = result.model_dump_json().encode()
    assert (
        getattr(env, representation).check_saved_context(case_evaluation_reference(result), env.source_reader)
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
    assert step.applicability == SOP_APPLICABILITY_UNKNOWN
    fact = step.requirements[0]
    assert fact.status == expected and fact.value is None
    assert step.mandatory_unknown == ("location",)
    if case == "ambiguous":
        assert fact.source_refs[0].candidate_entity_ids == ("room-1", "room-2")
        assert {"asset-location", "other-location"} <= set(fact.source_refs[0].proof_relation_ids)


@pytest.mark.parametrize("representation", ["raw", "state"])
def test_procedure_check_stops_on_missing_reader_or_revoked_permission(representation: str) -> None:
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
    env.source_reader.evaluations[forged.evaluation_id] = forged.model_dump_json().encode()
    with pytest.raises(RawSourceError) as rejected:
        getattr(env, representation).check_saved_context(case_evaluation_reference(forged), env.source_reader)
    assert rejected.value.code == "EVALUATION_MISMATCH"


@pytest.mark.parametrize("representation", ["raw", "state"])
def test_complete_query_binding_and_detached_selector(representation: str) -> None:
    env = Environment()
    selection = getattr(env, representation + "_selection")
    data = selection.model_dump()
    data["contexts"][0]["query"]["as_of"] = "2026-10-24T03:00:00.000001Z"
    changed = type(selection).model_validate(data)
    with pytest.raises(RawSourceError) as rejected:
        getattr(env, representation).evaluate("changed", changed)
    assert rejected.value.code == SOP_LOCATION_CONTEXT_MISMATCH
    original_sop = env.source_reader.sop_json

    def mutate(ref: CaseProcedureRef) -> bytes | None:
        object.__setattr__(ref, "step_set", "forged")
        return original_sop(ref)

    env.source_reader.sop_json = mutate
    assert env.evaluate(representation).selection.sop == selection.sop


@pytest.mark.parametrize("representation", ["raw", "state"])
def test_other_target_cannot_satisfy_location(representation: str) -> None:
    env = Environment(target_entity_id="room-1")
    fact = env.evaluate(representation).steps[0].requirements[0]
    assert fact.status == "missing"
    assert fact.source_refs == ()


def test_location_evaluation_reader_rejects_the_earlier_format() -> None:
    source = location_definition()
    parsed = load_case_source_procedure(json.dumps(source))
    assert case_procedure_reference(parsed).step_set == "location_questions"
    with pytest.raises(SopValidationError):
        load_sop_definition_json(json.dumps(source))
    source["schema_version"] = "unexpected_format"
    with pytest.raises(ValidationError):
        load_case_source_procedure(json.dumps(source))
    with pytest.raises(RawSourceError):
        load_case_source_procedure("[]")


@pytest.mark.parametrize("change", ["duplicate", "predicate", "target", "source", "extra"])
def test_location_sop_rejects_invalid_source_details(change: str) -> None:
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
        load_case_source_procedure(json.dumps(doc))


def test_raw_procedure_selection_rejects_state_before_reading_sources() -> None:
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
def test_sop_uses_complete_evidence_for_the_current_state(
    representation: str, values: list[bool], status: str
) -> None:
    from sop_evaluation_test_setup import evidence

    doc = case_procedure()
    records = [
        evidence({"samples": [{"flag": value}]}, suffix=str(i)) for i, value in enumerate(values)
    ]
    env = Environment(sop=doc, records=records)
    result = env.evaluate(representation)
    fact = result.steps[0].requirements[0]
    assert fact.status == status
    assert result.steps[0].applicability == (
        SOP_APPLIES if values == [True] else SOP_DOES_NOT_APPLY if values == [False] else SOP_APPLICABILITY_UNKNOWN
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
        SOURCE_POLICY_UNAVAILABLE,
        (),
    )


@pytest.mark.parametrize("representation", ["raw", "state"])
def test_procedure_check_distinguishes_missing_map_reader_from_no_map_context(representation: str) -> None:
    env = Environment()
    service = getattr(env, representation)
    service.contexts = None
    with pytest.raises(RawSourceError, match="context reader"):
        env.evaluate(representation)
    selected = getattr(env, representation + "_selection").model_dump()
    selected["contexts"] = []
    result = service.evaluate("none", selected)
    assert result.steps[0].requirements[0].reason_code == SOURCE_POLICY_UNAVAILABLE


@pytest.mark.parametrize("representation", ["raw", "state"])
@pytest.mark.parametrize(
    "failure", [RuntimeError("reader failed"), __import__("asyncio").CancelledError()]
)
def test_dependency_failure_and_cancellation_propagate_unchanged(
    representation: str, failure: BaseException
) -> None:
    env = Environment()

    def fail(reference: CaseProcedureRef) -> bytes | None:
        raise failure

    env.source_reader.sop_json = fail
    with pytest.raises(type(failure)) as error:
        env.evaluate(representation)
    assert error.value is failure


@pytest.mark.parametrize("representation", ["raw", "state"])
def test_missing_sop_wrong_source_and_duplicate_context_rejected(representation: str) -> None:
    env = Environment()
    original = env.source_reader.sop
    env.source_reader.sop = None
    with pytest.raises(RawSourceError, match="unavailable"):
        env.evaluate(representation)
    altered = json.loads(original)
    altered["step_set"] = "another"
    env.source_reader.sop = json.dumps(altered).encode()
    with pytest.raises(RawSourceError, match="does not match the selected source"):
        env.evaluate(representation)
    env.source_reader.sop = original
    selected = getattr(env, representation + "_selection").model_dump()
    selected["contexts"] *= 2
    with pytest.raises(RawSourceError, match="context IDs must be unique"):
        getattr(env, representation).evaluate("duplicate", selected)


@pytest.mark.parametrize("representation", ["raw", "state"])
def test_candidate_missing_or_reference_mismatch_rejected(representation: str) -> None:
    env = Environment()
    result = env.evaluate(representation)
    ref = case_evaluation_reference(result)
    service = getattr(env, representation)
    with pytest.raises(RawSourceError, match="unavailable"):
        service.check_saved_context(ref, env.source_reader)
    forged = result.model_copy(update={"evaluation_id": "other"})
    env.source_reader.evaluations[result.evaluation_id] = forged.model_dump_json().encode()
    with pytest.raises(RawSourceError, match="does not match the reference"):
        service.check_saved_context(ref, env.source_reader)


@pytest.mark.parametrize("reader", [load_raw_case_evaluation, load_state_case_evaluation])
def test_location_check_readers_reject_other_shapes(
    reader: Callable[[str | bytes], RawCaseSopEvaluation | StateCaseSopEvaluation],
) -> None:
    with pytest.raises(RawSourceError):
        reader("null")
    with pytest.raises(ValidationError):
        reader('{"schema_id":"sop_evaluation","schema_version":"unexpected_format"}')


def test_procedure_readers_refuse_location_checks() -> None:
    from incident_platform.sop.evaluation import (
        SopEvaluationValidationError,
        parse_sop_evaluation,
    )
    from incident_platform.sop.raw_evaluation import RawSopEvaluation

    env = Environment()
    with pytest.raises(SopEvaluationValidationError) as rejected:
        parse_sop_evaluation(env.evaluate("state").model_dump())
    assert ("literal_error", ("schema_id",)) in {
        (item.code, item.loc) for item in rejected.value.violations
    }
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
        reason_code=SOURCE_CONFLICT,
        conflict_refs=["state-conflict"],
    )
    with pytest.raises(ValidationError):
        type(result).model_validate(data)


@pytest.mark.parametrize("representation", ["raw", "state"])
@pytest.mark.parametrize(
    "operator,expected", [("not", "not_applicable"), ("all", "applicable"), ("any", "applicable")]
)
def test_location_rules_keep_unknown_values_in_conditions(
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
        ("repeat", SOP_TRUTH_TRUE if expected == "applicable" else SOP_TRUTH_FALSE),
    )


@pytest.mark.parametrize("representation", ["raw", "state"])
def test_out_of_vocabulary_location_rejects_instead_of_coercion(representation: str) -> None:
    doc = location_definition()
    doc["steps"][0]["requirements"][0]["value_type"]["allowed_values"] = ["different-room"]
    with pytest.raises(RawSourceError, match="outside declared enum"):
        Environment(sop=doc).evaluate(representation)


@pytest.mark.parametrize(
    "case",
    ["duplicate_step", "duplicate_action", "enum_expected", "boolean_expected", "wrong_fields_for_hash"],
)
def test_location_evaluation_rejects_invalid_fields(case: str) -> None:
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
        doc = case_procedure()
        doc["steps"][0]["applicability"]["expected"] = SOP_TRUTH_TRUE
    else:
        reference = case_procedure_reference(load_case_source_procedure(json.dumps(doc))).model_dump()
        reference["artifact_hash"]["hash_fields"] = "procedure_definition"
        from incident_platform.sop.location_definition import CaseProcedureRef

        with pytest.raises(ValidationError):
            CaseProcedureRef.model_validate(reference)
        return
    with pytest.raises(ValidationError):
        load_case_source_procedure(json.dumps(doc))


@pytest.mark.parametrize("representation", ["raw", "state"])
def test_unknown_step_cannot_be_selected(representation: str) -> None:
    env = Environment()
    selection = getattr(env, representation + "_selection").model_dump()
    selection["step_ids"] = ["absent"]
    with pytest.raises(RawSourceError, match="step does not exist"):
        getattr(env, representation).evaluate("wrong", selection)


def test_sop_rejects_an_old_state_or_mismatched_evidence() -> None:
    from sop_evaluation_test_setup import evidence

    doc = case_procedure()
    env = Environment(sop=doc, records=[evidence({"samples": [{"flag": True}]})])
    current_state = env.source_reader.state
    state = json.loads(current_state)
    state["run_id"] = "another"
    for reference in state["evidence_refs"]:
        reference["run_id"] = "another"
    env.source_reader.state = json.dumps(state).encode()
    from incident_platform.state.binding import StateBindingValidationError

    with pytest.raises(StateBindingValidationError):
        env.evaluate("state")
    env.source_reader.state = current_state
    record = json.loads(env.source_reader.evidence["synthetic-a"])
    record["evidence_id"] = "wrong"
    env.source_reader.evidence["synthetic-a"] = json.dumps(record).encode()
    with pytest.raises(RawSourceError, match="saved evidence does not match"):
        env.evaluate("state")
