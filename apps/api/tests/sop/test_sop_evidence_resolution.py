"""Typed source traversal, uncertainty precedence and requirement-specific conflicts."""

import copy

import pytest
from sop_evaluation_test_setup import definition, evidence, setup

from incident_platform.contracts.procedure_applicability import SOP_APPLICABILITY_UNKNOWN
from incident_platform.contracts.procedure_check_codes import FACT_TYPE_MISMATCH, MANDATORY_UNKNOWN
from incident_platform.sop.evaluation import SopEvaluationValidationError
from incident_platform.sop.evaluation_sources import SOP_TRUTH_FALSE, SOP_TRUTH_TRUE
from incident_platform.sop.evaluator import evaluate_sop


def test_fact_precedence_consults_all_matching_sources_and_missing_alternatives() -> None:
    known = evidence({"samples": [{"flag": True}]})
    unknown = evidence(
        {"flag": {"status": "unknown", "reason": "Uncertain."}}, suffix="b", source="synthetic-b"
    )
    false = evidence({"samples": [{"flag": False}]}, suffix="c")
    absent = evidence({}, suffix="d")
    for records, status in [
        ([known, absent], "known"),
        ([known, unknown], "unknown"),
        ([known, unknown, false, known | {"evidence_id": "synthetic-e"}], "conflicted"),
        ([absent], "missing"),
    ]:
        source, state, inp = setup(records)
        result = evaluate_sop("current", inp, saved_state=state, source_reader=source)
        assert result.requirement_results[0].binding.status == status
        assert len(source.evidence_calls) == len(records)


@pytest.mark.parametrize(
    "payload",
    [
        {"samples": None},
        {"samples": {}},
        {"samples": [None]},
        {"samples": [{"flag": None}]},
        {"samples": [{"flag": 1}]},
        {"samples": [{"flag": 0.0}]},
        {"samples": [{"flag": "unknown"}]},
        {"samples": [{"flag": []}]},
        {"samples": [{"flag": {}}]},
    ],
)
def test_wrong_intermediate_or_selected_types_reject_instead_of_becoming_missing(
    payload: dict[str, object],
) -> None:
    source, state, inp = setup([evidence(payload)])
    with pytest.raises(SopEvaluationValidationError) as rejected:
        evaluate_sop("current", inp, saved_state=state, source_reader=source)
    assert rejected.value.violations[0].code == FACT_TYPE_MISMATCH


@pytest.mark.parametrize(
    "tag",
    [
        None,
        True,
        {},
        {"status": "unknown"},
        {"status": "unknown", "reason": " "},
        {"status": "unknown", "reason": 1},
        {"status": "known"},
        {"status": "known", "value": None},
        {"status": "known", "value": 1},
        {"status": "known", "value": True, "trusted": True},
        {"status": "UNKNOWN", "reason": "Unknown."},
    ],
)
def test_tagged_fact_shape_is_closed_and_null_is_never_unknown(tag: object) -> None:
    source, state, inp = setup([evidence({"flag": tag}, source="synthetic-b")])
    with pytest.raises(SopEvaluationValidationError):
        evaluate_sop("current", inp, saved_state=state, source_reader=source)


@pytest.mark.parametrize("payload", [{}, {"samples": []}, {"samples": [{}]}])
def test_only_actual_path_absence_is_missing(payload: dict[str, object]) -> None:
    source, state, inp = setup([evidence(payload)])
    result = evaluate_sop("current", inp, saved_state=state, source_reader=source)
    assert result.requirement_results[0].binding.status == "missing"


def test_enum_unknown_literal_is_a_known_value_but_tagged_unknown_is_not() -> None:
    sop = definition()
    req = sop["steps"][0]["requirements"][0]
    req["value_type"] = {"kind": "enum", "allowed_values": ["alpha", "unknown"]}
    sop["steps"][0]["applicability"]["expected"] = "unknown"
    sop["steps"][0]["transitions"][0]["condition"]["expected"] = "alpha"
    for value, status in [
        ("unknown", "known"),
        ({"status": "unknown", "reason": "Uncertain."}, "unknown"),
    ]:
        record = (
            evidence({"samples": [{"flag": value}]})
            if isinstance(value, str)
            else evidence({"flag": value}, source="synthetic-b")
        )
        source, state, inp = setup([record], sop=sop)
        assert (
            evaluate_sop("current", inp, saved_state=state, source_reader=source)
            .requirement_results[0]
            .binding.status
            == status
        )
    source, state, inp = setup([evidence({"samples": [{"flag": "undeclared"}]})], sop=sop)
    with pytest.raises(SopEvaluationValidationError):
        evaluate_sop("current", inp, saved_state=state, source_reader=source)


def test_door_and_smoke_conflicts_use_evidence_fields_instead_of_state_text() -> None:
    records = [
        evidence({"door_open": True, "smoke_detected": True}),
        evidence({"door_open": True, "smoke_detected": False}, suffix="b"),
    ]
    for field, status, audit in [
        ("door_open", "known", ()),
        ("smoke_detected", "conflicted", ("synthetic-conflict",)),
    ]:
        sop = definition()
        sop["steps"][0]["requirements"][0]["source_specs"] = [
            {
                "kind": "evidence_field",
                "source_id": "synthetic-a",
                "payload_path": [field],
                "value_encoding": "scalar",
            }
        ]
        source, state, _ = setup(records, sop=sop)
        state["conflicts"] = [
            {
                "conflict_id": "synthetic-conflict",
                "propositions": ["Unrelated prose A.", "Unrelated prose B."],
                "evidence_refs": state["evidence_refs"],
                "status": "unresolved",
                "resolution_basis": None,
            }
        ]
        source, state, inp = setup(records, sop=sop, state=state)
        result = evaluate_sop("current", inp, saved_state=state, source_reader=source)
        assert result.requirement_results[0].binding.status == status
        assert result.requirement_results[0].binding.conflict_refs == audit
        assert state["conflicts"][0]["status"] == "unresolved"
        if status == "conflicted":
            state["conflicts"] = []
            source, state, inp = setup(records, sop=sop, state=state)
            assert (
                evaluate_sop(
                    "without-state-conflict", inp, saved_state=state, source_reader=source
                )
                .requirement_results[0]
                .binding.status
                == "conflicted"
            )


def test_conflict_links_exclude_resolved_or_unrelated_records() -> (
    None
):
    sop = definition()
    req = sop["steps"][0]["requirements"][0]
    req["source_specs"] = [
        {
            "kind": "evidence_field",
            "source_id": "synthetic-a",
            "payload_path": [field],
            "value_encoding": "scalar",
        }
        for field in ["left", "right"]
    ]
    records = [
        evidence({"left": True, "right": False}),
        evidence({"other": True}, suffix="b", source="unrelated"),
    ]
    _, state, _ = setup(records, sop=sop)
    state["conflicts"] = [
        {
            "conflict_id": "synthetic-conflict",
            "propositions": ["A.", "B."],
            "evidence_refs": state["evidence_refs"],
            "status": "unresolved",
            "resolution_basis": None,
        }
    ]
    for resolved in [False, True]:
        candidate = copy.deepcopy(state)
        if resolved:
            candidate["state_version"] = 1
            candidate["conflicts"][0].update(
                {
                    "status": "resolved",
                    "resolution_basis": {"kind": "operator", "decision_id": "synthetic-decision"},
                }
            )
        source, candidate, inp = setup(records, sop=sop, state=candidate)
        binding = (
            evaluate_sop("current", inp, saved_state=candidate, source_reader=source)
            .requirement_results[0]
            .binding
        )
        assert binding.status == "conflicted" and binding.conflict_refs == ()


@pytest.mark.parametrize("operator", ["all", "any"])
@pytest.mark.parametrize("left", [True, False, "unknown"])
@pytest.mark.parametrize("right", [True, False, "unknown"])
def test_real_fact_strong_kleene_table_without_optional_unknown_activation(
    operator: str, left: object, right: object
) -> None:
    sop = definition(mandatory=False)
    step = sop["steps"][0]
    template = step["requirements"][0]
    step["requirements"] = []
    payload = {}
    for field, value in [("left", left), ("right", right)]:
        req = copy.deepcopy(template)
        req["requirement_id"] = field
        req["source_specs"] = [
            {
                "kind": "evidence_field",
                "source_id": "synthetic-a",
                "payload_path": [field],
                "value_encoding": "tagged_fact",
            }
        ]
        step["requirements"].append(req)
        payload[field] = (
            {"status": "unknown", "reason": "Uncertain."}
            if value == "unknown"
            else {"status": "known", "value": value}
        )
    step["applicability"] = {
        "op": operator,
        "operands": [
            {"op": "equals", "requirement_id": field, "expected": True}
            for field in ["left", "right"]
        ],
    }
    step["transitions"] = []
    source, state, inp = setup([evidence(payload)], sop=sop)
    result = evaluate_sop("current", inp, saved_state=state, source_reader=source)
    truths = ["unknown" if x == "unknown" else SOP_TRUTH_TRUE if x else SOP_TRUTH_FALSE for x in [left, right]]
    expected = (
        (SOP_TRUTH_FALSE if SOP_TRUTH_FALSE in truths else "unknown" if "unknown" in truths else SOP_TRUTH_TRUE)
        if operator == "all"
        else (SOP_TRUTH_TRUE if SOP_TRUTH_TRUE in truths else "unknown" if "unknown" in truths else SOP_TRUTH_FALSE)
    )
    assert result.step_results[0].predicate_result == expected
    assert result.missing_item_proposals == ()


@pytest.mark.parametrize("operator", ["all", "any"])
def test_mandatory_guard_overrides_false_all_and_true_any(operator: str) -> None:
    sop = definition()
    sop["steps"][0]["applicability"] = {
        "op": operator,
        "operands": [
            {"op": "literal", "value": operator == "any"},
            {"op": "equals", "requirement_id": "req-boolean", "expected": True},
        ],
    }
    source, state, inp = setup([], sop=sop)
    result = evaluate_sop("current", inp, saved_state=state, source_reader=source)
    step = result.step_results[0]
    assert step.predicate_result == (SOP_TRUTH_TRUE if operator == "any" else SOP_TRUTH_FALSE)
    assert step.applicability == SOP_APPLICABILITY_UNKNOWN and step.reason_code == MANDATORY_UNKNOWN
    assert len(step.predicate_results) == 3 and len(result.missing_item_proposals) == 1
