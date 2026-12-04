"""Real saved-source evaluation, distinct from inspection and final acceptance."""

import copy
import json

import pytest
from sop_definition_test_data import synthetic_requirement_ref
from sop_evaluation_test_setup import Sources, definition, evidence, json_bytes, setup

from incident_platform.contracts.errors import INVALID_JSON_VALUE
from incident_platform.contracts.procedure_applicability import (
    SOP_APPLICABILITY_UNKNOWN,
    SOP_DOES_NOT_APPLY,
)
from incident_platform.contracts.procedure_check_codes import (
    EVALUATION_RESULT_MISMATCH,
    MANDATORY_UNKNOWN,
    SOURCE_POLICY_UNAVAILABLE,
    UNTRUSTED_SOURCE_CONTEXT,
)
from incident_platform.evidence.model import EvidenceKind
from incident_platform.sop import dump_sop_evaluation
from incident_platform.sop.evaluation import (
    SopEvaluationValidationError,
    hash_sop_evaluation,
    parse_sop_evaluation,
)
from incident_platform.sop.evaluation_model import SopEvaluation
from incident_platform.sop.evaluation_sources import (
    SOP_TRUTH_FALSE,
    EvaluationInput,
    EvidenceSourceRef,
)
from incident_platform.sop.evaluator import evaluate_sop, recompute_sop_evaluation
from incident_platform.state import incident_state_json_bytes, parse_incident_state


def run(source: Sources, state: object, inp: EvaluationInput) -> SopEvaluation:
    return evaluate_sop("synthetic-current", inp, saved_state=state, source_reader=source)


@pytest.mark.parametrize(
    ("value", "status"),
    [
        (True, "applicable"),
        (False, SOP_DOES_NOT_APPLY),
        ("missing", "unknown"),
        ("unknown", "unknown"),
    ],
)
def test_real_evidence_produces_all_three_applicability_results(value: object, status: str) -> None:
    record = evidence({"samples": [{"flag": value}]})
    if value == "missing":
        record["payload"] = {}
    elif value == "unknown":
        record = evidence(
            {"flag": {"status": "unknown", "reason": "Synthetic uncertainty."}},
            source="synthetic-b",
        )
    source, state, inp = setup([record])
    before = incident_state_json_bytes(parse_incident_state(state))
    result = run(source, state, inp)
    assert result.step_results[0].applicability == status
    assert len(result.step_results[0].transition_results) == 2
    assert incident_state_json_bytes(parse_incident_state(state)) == before
    assert source.history_calls == 1
    assert recompute_sop_evaluation(result, saved_state=state, source_reader=source) == result
    assert len(result.missing_item_proposals) == (1 if status == "unknown" else 0)


def test_sop_rejects_different_rules_from_the_configured_reader() -> None:
    source, state, inp = setup()
    other = inp.model_copy(update={"source_rules": "different_source_rules"})

    with pytest.raises(SopEvaluationValidationError) as error:
        run(source, state, other)

    assert error.value.violations[0].code == UNTRUSTED_SOURCE_CONTEXT
    assert source.history_calls == 0


def test_complete_full_ast_and_unavailable_context_authority_are_real_unknowns() -> None:
    source, state, inp = setup(sop=definition(full=True))
    result = run(source, state, inp)
    step = result.step_results[0]
    assert step.applicability == SOP_APPLICABILITY_UNKNOWN and step.reason_code == MANDATORY_UNKNOWN
    assert [n.node_path for n in step.predicate_results] == [
        (),
        (0,),
        (1,),
        (1, 0),
        (1, 1),
        (1, 1, 0),
        (2,),
    ]
    assert [r.binding.reason_code for r in result.requirement_results][1:] == [
        SOURCE_POLICY_UNAVAILABLE
    ] * 2
    assert all(not r.binding.source_refs for r in result.requirement_results[1:])
    assert step.authority_results[0].result == "unknown"
    assert len(result.missing_item_proposals) == 2


def test_literal_transition_cycles_do_not_execute_and_only_explicit_targets_activate() -> None:
    source, state, inp = setup(sop=definition(full=True))
    raw = inp.model_dump(mode="json")
    raw["targets"][0]["step_ref"]["step_id"] = "step-b"
    raw["item_bindings"] = []
    result = run(source, state, EvaluationInput.model_validate(raw))
    assert result.requirement_results == () and result.missing_item_proposals == ()
    assert result.step_results[0].applicability == SOP_DOES_NOT_APPLY
    assert result.step_results[0].transition_results[0].result == SOP_TRUTH_FALSE
    raw["targets"] = [{"kind": "requirement", "requirement_ref": synthetic_requirement_ref()}]
    result = run(source, state, EvaluationInput.model_validate(raw))
    assert len(result.requirement_results) == 1 and result.step_results == ()


@pytest.mark.parametrize("catalogue", ["map_refs", "dt_contexts", "operator_sources"])
def test_unverified_catalogues_cannot_be_used_to_invent_facts_or_grants(catalogue: str) -> None:
    from sop_evaluation_test_data import step_evaluation_document

    source, state, inp = setup()
    raw = inp.model_dump(mode="json")
    raw[catalogue] = step_evaluation_document()["input"][catalogue]
    with pytest.raises(SopEvaluationValidationError, match="violation") as error:
        run(source, state, EvaluationInput.model_validate(raw))
    assert error.value.violations[0].code == UNTRUSTED_SOURCE_CONTEXT


@pytest.mark.parametrize(
    "mutation",
    [
        "missing-body",
        "bad-json",
        "wrong-id",
        "wrong-kind",
        "extra",
        "missing-catalogue",
        "extra-catalogue",
        "duplicate-id",
    ],
)
def test_incomplete_or_changed_state_evidence_cannot_be_hidden_by_another_known_witness(
    mutation: str,
) -> None:
    records = [
        evidence({"samples": [{"flag": True}]}),
        evidence({"samples": [{"flag": False}]}, suffix="b"),
    ]
    source, state, inp = setup(records)
    raw = inp.model_dump(mode="json")
    key = (state["run_id"], "synthetic-b")
    if mutation == "missing-body":
        del source.records[key]
    elif mutation == "bad-json":
        source.records[key] = b'{"schema_id":'
    elif mutation in ("wrong-id", "wrong-kind", "extra"):
        changed = copy.deepcopy(records[1])
        changed.update(
            {"evidence_id": "other"}
            if mutation == "wrong-id"
            else {
                "schema_id": EvidenceKind.WITH_SOURCE,
                "raw_ref": "test:raw",
                "processing_steps": [{"operation": "test", "producer": "test"}],
                "parent_evidence_ids": [],
            }
            if mutation == "wrong-kind"
            else {"trusted": True}
        )
        source.records[key] = json_bytes(changed)
    elif mutation == "missing-catalogue":
        raw["evidence_sources"].pop()
    elif mutation == "extra-catalogue":
        raw["evidence_sources"].append({**raw["evidence_sources"][0], "evidence_id": "other"})
    else:
        raw["evidence_sources"].append({**raw["evidence_sources"][0], "schema_id": EvidenceKind.WITH_SOURCE})
    with pytest.raises(SopEvaluationValidationError):
        run(source, state, EvaluationInput.model_validate(raw))


@pytest.mark.parametrize(
    "change",
    [
        "source-pair",
        "source-hash",
        "missing-sop",
        "bad-sop",
        "absent-step",
        "absent-requirement",
        "overlap",
        "resolver",
        "state",
        "binding-extra",
        "state-extra",
    ],
)
def test_declaration_and_input_identity_are_independently_checked(change: str) -> None:
    source, state, inp = setup()
    raw = inp.model_dump(mode="json")
    if change == "source-pair":
        raw["sop_sources"][0]["step_set"] = "other"
    elif change == "source-hash":
        raw["sop_sources"][0]["artifact_hash"]["value"] = "0" * 64
    elif change == "missing-sop":
        source.sops.clear()
    elif change == "bad-sop":
        source.sops[next(iter(source.sops))] = (
            b'{"schema_id":"sop_definition","schema_version":"unexpected_format"}'
        )
    elif change == "absent-step":
        raw["targets"][0]["step_ref"]["step_id"] = "other"
    elif change == "absent-requirement":
        raw["targets"] = [
            {"kind": "requirement", "requirement_ref": synthetic_requirement_ref("absent")}
        ]
    elif change == "overlap":
        raw["targets"].append(
            {"kind": "requirement", "requirement_ref": synthetic_requirement_ref()}
        )
    elif change == "resolver":
        raw["resolver_id"] = "forged-resolver"
    elif change == "state":
        raw["state"]["state_hash"]["value"] = "0" * 64
    elif change == "binding-extra":
        inp = inp.model_copy(update={"trusted": True})
    else:
        state = parse_incident_state(state).model_copy(update={"trusted": True})
    if change != "binding-extra":
        inp = EvaluationInput.model_validate(raw)
    with pytest.raises(SopEvaluationValidationError):
        run(source, state, inp)


def test_imported_result_requires_source_recomputation_even_when_inspection_and_hash_pass() -> None:
    source, state, inp = setup()
    result = run(source, state, inp)
    document = dump_sop_evaluation(result)
    document["requirement_results"][0]["binding"]["value"] = False
    forged = parse_sop_evaluation(document)
    assert hash_sop_evaluation(forged) != hash_sop_evaluation(result)
    with pytest.raises(SopEvaluationValidationError) as error:
        recompute_sop_evaluation(forged, saved_state=state, source_reader=source)
    assert error.value.violations[0].code == EVALUATION_RESULT_MISMATCH


def test_provider_failure_propagates_instead_of_becoming_an_unknown_fact() -> None:
    _source, state, inp = setup()

    class Broken(Sources):
        def evidence_json(self, reference: EvidenceSourceRef) -> bytes | None:
            raise OSError("source unavailable")

    broken = Broken(definition(), [])
    with pytest.raises(OSError, match="source unavailable"):
        run(broken, state, inp)


def test_location_sop_bytes_keep_array_order_and_absent_quality() -> None:
    source, state, inp = setup([evidence({"samples": [{"flag": True}]}, kind=EvidenceKind.WITH_SOURCE)])
    assert "quality" not in json.loads(next(iter(source.records.values())))
    assert run(source, state, inp).requirement_results[0].binding.value is True


@pytest.mark.parametrize(
    "change", ["state-envelope", "unsafe-input", "invalid-input", "source-value"]
)
def test_remaining_source_input_errors_are_closed_and_nondisclosing(change: str) -> None:
    source, state, inp = setup()
    secret = "MUST-NOT-LEAK-source-value"
    if change == "state-envelope":
        state["schema_version"] = "unexpected_format"
    elif change == "unsafe-input":
        inp = inp.model_copy(update={"resolver_id": float("nan")})
    elif change == "invalid-input":
        inp = inp.model_copy(update={"targets": ()})
    else:
        bad = evidence({"samples": [{"flag": True}]})
        bad["source_id"] = secret + " invalid source"
        source.records[(state["run_id"], "synthetic-a")] = json_bytes(bad)
    with pytest.raises(SopEvaluationValidationError) as rejected:
        run(source, state, inp)
    assert secret not in str(rejected.value.to_dict())


@pytest.mark.parametrize("attribute", ["__pydantic_extra__", "__pydantic_private__"])
@pytest.mark.parametrize("target", ["input", "state"])
@pytest.mark.parametrize("nested", [False, True])
def test_missing_model_metadata_reports_the_affected_field(
    attribute: str, target: str, nested: bool
) -> None:
    source, state, inp = setup()
    saved = parse_incident_state(state).model_copy(deep=True)
    candidate = inp.model_copy(deep=True)
    model = (
        (candidate.state.state_hash if nested else candidate)
        if target == "input"
        else (saved.routing_metadata if nested else saved)
    )
    object.__delattr__(model, attribute)
    with pytest.raises(SopEvaluationValidationError) as rejected:
        evaluate_sop("metadata-check", candidate, saved_state=saved, source_reader=source)
    violation = rejected.value.violations[0]
    assert violation.code == INVALID_JSON_VALUE
    assert violation.loc == (("input",) if target == "input" else ("input", "state"))
    assert attribute not in str(rejected.value.to_dict())
    assert source.evidence_calls == [] and source.history_calls == 0


def test_provider_attribute_error_is_not_misclassified_as_bad_model_metadata() -> None:
    _source, state, inp = setup()

    class Broken(Sources):
        def evidence_json(self, reference: EvidenceSourceRef) -> bytes | None:
            raise AttributeError("provider failure remains a provider failure")

    broken = Broken(definition(), [])
    with pytest.raises(AttributeError, match="provider failure remains"):
        run(broken, state, inp)
