"""SOP evaluation inspection consistency, without source/grant verification."""

import copy
import json
from collections.abc import Callable

import pytest
from sop_definition_test_data import Doc, synthetic_requirement_ref
from sop_evaluation_test_data import (
    artifact_hash,
    dt_context_ref,
    evaluation_document,
    step_evaluation_document,
)

from incident_platform.contracts.procedure_applicability import SOP_APPLIES, SOP_DOES_NOT_APPLY
from incident_platform.contracts.procedure_check_codes import (
    ALL_RESULT,
    ANY_RESULT,
    CONDITION_RESULT,
    KNOWN_EQUAL,
    KNOWN_NOT_EQUAL,
    NOT_RESULT,
    PREDICATE_UNKNOWN,
    SOURCE_CONFLICT,
    SOURCE_EXPLICIT_UNKNOWN,
    SOURCE_POLICY_UNAVAILABLE,
    UNKNOWN_FACT,
)
from incident_platform.contracts.strict_json import DUPLICATE_JSON_KEY, InvalidJsonError
from incident_platform.sop.evaluation import (
    SopEvaluationValidationError,
    dump_sop_evaluation,
    hash_sop_evaluation,
    load_sop_evaluation_json,
    parse_sop_evaluation,
    sop_evaluation_json_bytes,
)
from incident_platform.sop.evaluation_sources import SOP_TRUTH_FALSE, SOP_TRUTH_TRUE


def test_inspection_roundtrip_keeps_claims_without_authenticating_them() -> None:
    document = step_evaluation_document()
    claim = load_sop_evaluation_json(json.dumps(document).encode())
    assert dump_sop_evaluation(claim) == document
    assert claim.requirement_results[1].binding.status == "unknown"
    assert not hasattr(claim, "trusted")
    assert not hasattr(claim, "verified")
    # No saved source/grant was supplied. These remain explicitly parsed claims.
    assert claim.input.operator_sources[0].policy_id == "synthetic-policy"


@pytest.mark.parametrize("context_status", ["known", "unknown", "missing", "conflicted"])
@pytest.mark.parametrize("authority", [False, True])
def test_three_way_guard_and_denial_claims_remain_distinct(
    context_status: str, authority: bool
) -> None:
    document = step_evaluation_document(context_status, authority)
    parsed = parse_sop_evaluation(document)
    expected = (
        "unknown"
        if context_status != "known"
        else ("applicable" if authority else SOP_DOES_NOT_APPLY)
    )
    assert parsed.step_results[0].applicability == expected
    assert dump_sop_evaluation(parsed) == document


@pytest.mark.parametrize("field", ["schema_version", "evaluator_rules_version"])
def test_procedure_result_rejects_old_format_fields(field: str) -> None:
    document = evaluation_document()
    document[field] = "unexpected_format"
    with pytest.raises(SopEvaluationValidationError) as rejected:
        parse_sop_evaluation(document)
    assert [(v.code, v.loc) for v in rejected.value.violations] == [("extra_forbidden", (field,))]


@pytest.mark.parametrize("value", [None, [], "sop_evaluation"])
def test_evaluation_reader_requires_an_object(value: object) -> None:
    with pytest.raises(SopEvaluationValidationError):
        parse_sop_evaluation(value)


def test_procedure_result_rejects_duplicate_json_keys() -> None:
    with pytest.raises(InvalidJsonError, match=DUPLICATE_JSON_KEY):
        load_sop_evaluation_json('{"schema_id":"sop_evaluation","schema_id":"sop_evaluation"}')


@pytest.mark.parametrize(
    "mutate",
    [
        pytest.param(lambda d: d.update({"trusted": True}), id="extra-trust-field"),
        pytest.param(lambda d: d["input"]["state"].update({"verified": True}), id="extra-state-field"),
        pytest.param(lambda d: d["input"]["sop_sources"][0]["artifact_hash"].update({"trusted": True}), id="extra-hash-field"),
        pytest.param(lambda d: d["requirement_results"][0]["binding"].update({"authority_override": True}), id="extra-authority-field"),
        pytest.param(lambda d: d["input"].update({"targets": []}), id="empty-targets"),
        pytest.param(lambda d: d["requirement_results"][0]["binding"].update({"value": None}), id="known-value-is-null"),
        pytest.param(lambda d: d["requirement_results"][0]["binding"].update({"source_refs": []}), id="known-value-has-no-source"),
        pytest.param(lambda d: d["requirement_results"][0]["binding"].update({"conflict_refs": ["c"]}), id="known-value-has-conflict"),
        pytest.param(lambda d: d["input"]["evidence_sources"][0].update({"run_id": "other-run"}), id="input-from-another-run"),
        pytest.param(lambda d: d["requirement_results"][0]["binding"]["source_refs"][0].update(
            {"run_id": "other-run"}
        ), id="claim-from-another-run"),
        pytest.param(lambda d: d["requirement_results"][0]["binding"]["source_refs"][0].update(
            {"evidence_id": "absent"}
        ), id="claim-evidence-not-listed"),
        pytest.param(lambda d: d["input"]["sop_sources"][0]["artifact_hash"].update(
            {"hash_fields": "context_record"}
        ), id="wrong-hash-kind"),
        pytest.param(lambda d: d["input"]["sop_sources"][0]["artifact_hash"].update(
            {"hash_algorithm": "sha256"}
        ), id="wrong-hash-method"),
        pytest.param(lambda d: d["input"]["sop_sources"][0].update({"schema_version": "unexpected_format"}), id="wrong-sop-schema"),
        pytest.param(lambda d: d["input"]["sop_sources"][0].update({"step_set": "other-r"}), id="wrong-sop-data"),
        pytest.param(lambda d: d["input"].update({"sop_sources": []}), id="missing-sop-source"),
        pytest.param(lambda d: d["input"]["evidence_sources"].append(
            {**d["input"]["evidence_sources"][0], "schema_version": "unexpected_format"}
        ), id="duplicate-evidence-source"),
        pytest.param(lambda d: d["input"]["sop_sources"].append(
            {
                **d["input"]["sop_sources"][0],
                "artifact_hash": artifact_hash("procedure_definition", "3"),
            }
        ), id="duplicate-sop-source"),
        pytest.param(lambda d: d["requirement_results"][0]["requirement_ref"].update({"step_id": "other-step"}), id="claim-for-wrong-step"),
        pytest.param(lambda d: d.update({"requirement_results": []}), id="no-requirement-results"),
        pytest.param(lambda d: d["input"]["targets"].append(
            {
                "kind": "step",
                "step_ref": {
                    k: v
                    for k, v in synthetic_requirement_ref().items()
                    if k not in ("kind", "requirement_id")
                },
            }
        ), id="wrong-target-kind"),
        pytest.param(lambda d: d["input"].update(
            {"targets": [*d["input"]["targets"], copy.deepcopy(d["input"]["targets"][0])]}
        ), id="duplicate-target"),
        pytest.param(lambda d: d["requirement_results"].append(
            {
                **copy.deepcopy(d["requirement_results"][0]),
                "binding": {**d["requirement_results"][0]["binding"], "reason": "different claim"},
            }
        ), id="repeat-requirement-with-new-claim"),
    ],
)
def test_sop_reader_rejects_invalid_fields_and_source_links(mutate: Callable[[Doc], object]) -> None:
    document = evaluation_document()
    mutate(document)
    with pytest.raises(SopEvaluationValidationError):
        parse_sop_evaluation(document)


@pytest.mark.parametrize("status", ["unknown", "missing", "conflicted"])
def test_nonknown_has_no_nullable_or_false_value_slot(status: str) -> None:
    document = step_evaluation_document(status)
    document["requirement_results"][1]["binding"]["value"] = False
    with pytest.raises(SopEvaluationValidationError):
        parse_sop_evaluation(document)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda d: d["input"].update({"map_refs": []}),
        lambda d: d["input"]["map_refs"].append(
            {**d["input"]["map_refs"][0], "map_id": "other"}
        ),
        lambda d: d["input"]["dt_contexts"].append(
            {**dt_context_ref(), "artifact_hash": artifact_hash("context_record", "4")}
        ),
        lambda d: d["input"].update({"dt_contexts": []}),
        lambda d: d["input"].update({"operator_sources": []}),
        lambda d: d["requirement_results"][1]["binding"]["source_refs"][0]["context"][
            "artifact_hash"
        ].update({"value": "3" * 64}),
        lambda d: d["requirement_results"][2]["binding"]["source_refs"][0].update(
            {"policy_version": "other"}
        ),
        lambda d: d["requirement_results"][1]["binding"].update({"source_refs": []}),
        lambda d: d["requirement_results"][1]["binding"].update(
            {"conflict_refs": ["unproved-state-conflict"]}
        ),
        lambda d: d["requirement_results"][1]["binding"].update(
            {"status": "conflicted", "reason_code": SOURCE_CONFLICT}
        ),
        lambda d: d["requirement_results"][0]["binding"]["source_refs"].append(
            d["requirement_results"][2]["binding"]["source_refs"][0]
        ),
        lambda d: d["input"]["operator_sources"].append(
            copy.deepcopy(d["input"]["operator_sources"][0])
        ),
    ],
)
def test_context_grant_and_fact_status_claim_scopes(mutate: Callable[[Doc], object]) -> None:
    document = step_evaluation_document()
    mutate(document)
    with pytest.raises(SopEvaluationValidationError):
        parse_sop_evaluation(document)


def test_policy_unavailable_is_unknown_without_fabricated_source_reference() -> None:
    document = evaluation_document()
    document["requirement_results"][0]["binding"] = {
        "status": "unknown",
        "source_refs": [],
        "conflict_refs": [],
        "reason_code": SOURCE_POLICY_UNAVAILABLE,
        "reason": "No approved policy adapter.",
    }
    assert parse_sop_evaluation(document).requirement_results[0].binding.status == "unknown"


@pytest.mark.parametrize(
    "mutate",
    [
        lambda d: d["step_results"][0].update({"applicability": SOP_APPLIES}),
        lambda d: d["step_results"][0].update({"reason_code": "APPLICABLE"}),
        lambda d: d["step_results"][0].update({"predicate_result": SOP_TRUTH_FALSE}),
        lambda d: d["step_results"][0].update({"mandatory_guard": []}),
        lambda d: d["step_results"][0]["mandatory_guard"].append(
            synthetic_requirement_ref("req-boolean")
        ),
        lambda d: d["step_results"][0]["authority_results"][0].update({"result": SOP_TRUTH_FALSE}),
        lambda d: d["step_results"][0]["authority_results"][0]["requirement_ref"].update(
            {"step_id": "absent"}
        ),
        lambda d: d["step_results"][0]["authority_results"].append(
            copy.deepcopy(d["step_results"][0]["authority_results"][0])
        ),
        lambda d: d["step_results"][0]["transition_results"][0].update({"result": SOP_TRUTH_TRUE}),
        lambda d: d["step_results"][0]["transition_results"][0].update(
            {"reason_code": CONDITION_RESULT}
        ),
        lambda d: d["step_results"][0]["transition_results"][0].update(
            {"predicate_result": SOP_TRUTH_FALSE}
        ),
        lambda d: d["step_results"][0]["transition_results"].append(
            {**copy.deepcopy(d["step_results"][0]["transition_results"][0]), "reason": "different"}
        ),
        lambda d: d["step_results"].append(
            {**copy.deepcopy(d["step_results"][0]), "reason": "different"}
        ),
        lambda d: d.update({"step_results": []}),
    ],
)
def test_step_guard_authority_and_transition_summaries_cannot_suppress_unknown(
    mutate: Callable[[Doc], object],
) -> None:
    document = step_evaluation_document()
    mutate(document)
    with pytest.raises(SopEvaluationValidationError):
        parse_sop_evaluation(document)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda n: n[0].update({"node_path": [0]}),
        lambda n: n[1].update({"node_path": []}),
        lambda n: n[1].update({"node_path": [8, 0]}),
        lambda n: n[1].update({"node_path": [8]}),
        lambda n: n[0].update({"result": SOP_TRUTH_FALSE}),
        lambda n: n[0].update({"source_refs": []}),
        lambda n: n[0].update({"requirement_refs": []}),
        lambda n: n[3].update({"result": "unknown"}),
        lambda n: n[3].update({"source_refs": n[1]["source_refs"]}),
        lambda n: n[1].update({"requirement_refs": []}),
        lambda n: n[1]["requirement_refs"][0].update({"step_id": "absent"}),
        lambda n: n[1].update({"source_refs": []}),
        lambda n: n[1].update({"result": SOP_TRUTH_FALSE}),
        lambda n: n[5].update({"reason_code": KNOWN_EQUAL}),
        lambda n: n[4].update({"result": SOP_TRUTH_TRUE}),
        lambda n: n[2].update({"reason_code": NOT_RESULT}),
        lambda n: n[0].update({"reason_code": KNOWN_EQUAL}),
    ],
)
def test_predicate_checks_form_a_complete_consistent_preorder_tree(
    mutate: Callable[[list[Doc]], object],
) -> None:
    document = step_evaluation_document()
    mutate(document["step_results"][0]["predicate_results"])
    with pytest.raises(SopEvaluationValidationError):
        parse_sop_evaluation(document)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda d: d.update({"missing_item_links": []}),
        lambda d: d.update({"missing_item_proposals": []}),
        lambda d: d["missing_item_links"][0].update({"missing_information_id": "other"}),
        lambda d: d["missing_item_proposals"][0].update({"missing_information_id": "other"}),
        lambda d: d["input"]["item_bindings"].append(
            {**copy.deepcopy(d["input"]["item_bindings"][0]), "missing_information_id": "other"}
        ),
        lambda d: d["input"]["item_bindings"][1].update(
            {"missing_information_id": d["input"]["item_bindings"][0]["missing_information_id"]}
        ),
        lambda d: d["input"]["item_bindings"][0]["requirement_ref"].update(
            {"requirement_id": "absent"}
        ),
        lambda d: d["missing_item_links"].append(
            {**copy.deepcopy(d["missing_item_links"][0]), "missing_information_id": "other"}
        ),
        lambda d: d["missing_item_proposals"].append(
            {**copy.deepcopy(d["missing_item_proposals"][0]), "question": "different"}
        ),
        lambda d: d["input"].update({"item_bindings": []}),
    ],
)
def test_item_linkage_is_explicit_immutable_and_one_to_one(mutate: Callable[[Doc], object]) -> None:
    document = step_evaluation_document()
    mutate(document)
    with pytest.raises(SopEvaluationValidationError):
        parse_sop_evaluation(document)


def test_known_claim_keeps_the_existing_item_link() -> None:
    document = step_evaluation_document("known")
    existing = {
        **document["input"]["item_bindings"][0],
        "kind": "existing",
        "prior_evaluation": {
            "schema_id": "sop_evaluation",
            "evaluation_id": "synthetic-prior",
            "artifact_hash": artifact_hash("procedure_check"),
        },
    }
    document["input"]["item_bindings"][0] = existing
    document["missing_item_links"] = [copy.deepcopy(existing)]
    parsed = parse_sop_evaluation(document)
    assert parsed.missing_item_links[0].kind == "existing"
    # Open-item State and prior-artifact contents were not supplied or authenticated.
    assert dump_sop_evaluation(parsed) == document
    document["input"]["item_bindings"][0]["prior_evaluation"]["evaluation_id"] = document[
        "evaluation_id"
    ]
    document["missing_item_links"] = [copy.deepcopy(document["input"]["item_bindings"][0])]
    with pytest.raises(SopEvaluationValidationError):
        parse_sop_evaluation(document)


def test_evaluation_and_link_validation_reject_unchecked_copy_fields() -> None:
    parsed = parse_sop_evaluation(step_evaluation_document())
    secret = "DO-NOT-DISCLOSE-EVALUATION-EXTRA"
    forged = parsed.model_copy(update={"trusted": secret})
    nested = parsed.model_copy(
        update={
            "input": parsed.input.model_copy(
                update={"state": parsed.input.state.model_copy(update={"trusted": secret})}
            )
        }
    )
    for value in [forged, nested]:
        for operation in [parse_sop_evaluation, dump_sop_evaluation, hash_sop_evaluation]:
            with pytest.raises(SopEvaluationValidationError) as rejected:
                operation(value)
            assert secret not in str(rejected.value.to_dict())


def test_hash_normalizes_only_declared_sets_and_keeps_payload_paths() -> None:
    document = step_evaluation_document()
    baseline = hash_sop_evaluation(parse_sop_evaluation(document))
    reordered = copy.deepcopy(document)
    for field in ["evidence_sources", "item_bindings"]:
        reordered["input"][field].reverse()
    reordered["requirement_results"].reverse()
    reordered["step_results"][0]["transition_results"].reverse()
    root = reordered["step_results"][0]["predicate_results"][0]
    root["requirement_refs"].reverse()
    root["source_refs"].reverse()
    assert hash_sop_evaluation(parse_sop_evaluation(reordered)) == baseline
    changed = copy.deepcopy(document)
    changed["evaluation_id"] = "synthetic-other"
    assert hash_sop_evaluation(parse_sop_evaluation(changed)) != baseline
    assert sop_evaluation_json_bytes(parse_sop_evaluation(document)).startswith(
        b'{"evaluation_id"'
    )


def test_model_roundtrip_is_detached_and_nonknown_value_absence_stays_the_same() -> None:
    document = step_evaluation_document()
    parsed = parse_sop_evaluation(document)
    document["requirement_results"][1]["binding"]["reason"] = "changed"
    exported = dump_sop_evaluation(parsed)
    assert "value" not in exported["requirement_results"][1]["binding"]
    assert exported["requirement_results"][1]["binding"]["reason"] != "changed"
    exported["input"]["state"]["state_hash"]["value"] = "0" * 64
    assert parsed.input.state.state_hash.value != "0" * 64


@pytest.mark.parametrize("operator", [ALL_RESULT, ANY_RESULT])
@pytest.mark.parametrize("left", [SOP_TRUTH_TRUE, SOP_TRUTH_FALSE, "unknown"])
@pytest.mark.parametrize("right", [SOP_TRUTH_TRUE, SOP_TRUTH_FALSE, "unknown"])
def test_complete_strong_kleene_claim_table_without_mandatory_activation(
    operator: str, left: str, right: str
) -> None:
    document = step_evaluation_document("known")
    requirements = document["requirement_results"][:2]
    document["requirement_results"] = requirements
    document["input"]["item_bindings"] = []
    step = document["step_results"][0]
    step.update({"authority_results": [], "mandatory_guard": [], "transition_results": []})
    children = []
    for index, (truth, result) in enumerate(zip([left, right], requirements, strict=True)):
        binding = result["binding"]
        if truth == "unknown":
            binding.pop("value")
            binding.update({"status": "unknown", "reason_code": SOURCE_EXPLICIT_UNKNOWN})
        children.append(
            {
                "node_path": [index],
                "result": truth,
                "requirement_refs": [result["requirement_ref"]],
                "source_refs": binding["source_refs"],
                "reason_code": UNKNOWN_FACT
                if truth == "unknown"
                else (KNOWN_EQUAL if truth == SOP_TRUTH_TRUE else KNOWN_NOT_EQUAL),
                "reason": "Synthetic optional fact claim.",
            }
        )
    pair = (left, right)
    expected = (
        (SOP_TRUTH_FALSE if SOP_TRUTH_FALSE in pair else "unknown" if "unknown" in pair else SOP_TRUTH_TRUE)
        if operator == ALL_RESULT
        else (SOP_TRUTH_TRUE if SOP_TRUTH_TRUE in pair else "unknown" if "unknown" in pair else SOP_TRUTH_FALSE)
    )
    root = {
        "node_path": [],
        "result": expected,
        "reason_code": operator,
        "requirement_refs": [r["requirement_ref"] for r in requirements],
        "source_refs": [ref for r in requirements for ref in r["binding"]["source_refs"]],
        "reason": "Synthetic strong-Kleene claim.",
    }
    step.update(
        {
            "predicate_results": [root, *children],
            "predicate_result": expected,
            "applicability": {
                SOP_TRUTH_TRUE: "applicable",
                SOP_TRUTH_FALSE: SOP_DOES_NOT_APPLY,
                "unknown": "unknown",
            }[expected],
            "reason_code": {
                SOP_TRUTH_TRUE: "APPLICABLE",
                SOP_TRUTH_FALSE: "NOT_PERMITTED",
                "unknown": PREDICATE_UNKNOWN,
            }[expected],
        }
    )
    assert parse_sop_evaluation(document).step_results[0].predicate_result == expected
    root["result"] = SOP_TRUTH_FALSE if expected == SOP_TRUTH_TRUE else SOP_TRUTH_TRUE
    with pytest.raises(SopEvaluationValidationError):
        parse_sop_evaluation(document)


def test_state_conflict_audit_claim_requires_two_distinct_evidence_witness_ids() -> None:
    document = evaluation_document()
    binding = document["requirement_results"][0]["binding"]
    binding.pop("value")
    second = copy.deepcopy(binding["source_refs"][0])
    second["evidence_id"] = "synthetic-evidence-b"
    binding.update(
        {
            "status": "conflicted",
            "reason_code": SOURCE_CONFLICT,
            "source_refs": [binding["source_refs"][0], second],
            "conflict_refs": ["synthetic-unverified-conflict"],
        }
    )
    # Necessary shape only: no actual values or State conflict contents were supplied.
    assert parse_sop_evaluation(document).requirement_results[0].binding.status == "conflicted"
    second["evidence_id"] = "synthetic-evidence-a"
    second["payload_path"] = ["another", "flag"]
    with pytest.raises(SopEvaluationValidationError):
        parse_sop_evaluation(document)
    binding["conflict_refs"] = []
    # Two paths of one record may claim contradiction, without a State audit link.
    assert parse_sop_evaluation(document).requirement_results[0].binding.status == "conflicted"


def test_known_authority_claim_must_be_boolean_and_missing_has_no_conflict_links() -> None:
    document = step_evaluation_document("known")
    document["requirement_results"][2]["binding"]["value"] = SOP_TRUTH_TRUE
    with pytest.raises(SopEvaluationValidationError):
        parse_sop_evaluation(document)
    document = step_evaluation_document("missing")
    document["requirement_results"][1]["binding"]["conflict_refs"] = ["c"]
    with pytest.raises(SopEvaluationValidationError):
        parse_sop_evaluation(document)


def test_complete_document_hash_keeps_ordered_paths_and_claim_prose() -> None:
    document = evaluation_document()
    baseline = hash_sop_evaluation(parse_sop_evaluation(document))
    document["requirement_results"][0]["binding"]["source_refs"][0]["payload_path"].reverse()
    assert hash_sop_evaluation(parse_sop_evaluation(document)) != baseline
    document = evaluation_document()
    document["requirement_results"][0]["binding"]["reason"] = "Changed saved claim prose."
    assert hash_sop_evaluation(parse_sop_evaluation(document)) != baseline
