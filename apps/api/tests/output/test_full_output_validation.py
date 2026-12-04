"""Check output using sample incident records, procedures, and maps."""

import json
from copy import deepcopy

import pytest
from incident_state_test_data import initial_state
from output_test_data import (
    CurrentEvaluations,
    OutputTestData,
    clone_claim,
    handoff,
    information,
    make_test_output,
    optional_unknown,
    raw,
    state_update,
    with_dt,
)
from sop_evaluation_test_setup import History, definition, evidence, prior_ref

from incident_platform.contracts.errors import INVALID_JSON_VALUE
from incident_platform.contracts.incident_reply import INFORMATION_REQUIRED
from incident_platform.contracts.procedure_check_codes import (
    EVALUATION_RESULT_MISMATCH,
    SOP_SOURCE_MISMATCH,
)
from incident_platform.contracts.reply_check_codes import (
    DT_ACTION_NOT_RESOLVED,
    EXECUTION_LIMIT_EXCEEDED,
    OUTPUT_BASIS_MISMATCH,
    UNDELIVERED_EVIDENCE_REFERENCE,
)
from incident_platform.evidence.model import EvidenceKind
from incident_platform.output import (
    dump_full_output,
    load_full_output_json,
    parse_full_output,
    validate_full_output,
)
from incident_platform.output.loader import StructuredOutputValidationError
from incident_platform.sop.evaluation import parse_sop_evaluation
from incident_platform.state import dump_incident_state

VALID_CASES = (
    "final",
    "multiple_actions",
    "multiple_claims",
    "sop_only_action",
    "evidence_with_source",
    "literal_true",
    "not_false",
    "all_true",
    "any_true",
    "optional_unknown",
    "tagged_known",
    "enum_known",
    "handoff_known",
    "handoff_no_sop",
    "raw_evidence",
    "raw_empty",
    "raw_ordered",
    "state_empty",
    "saved_missing_items",
    "new_missing",
    "tagged_unknown",
    "contradiction",
    "false_step",
    "authority_unknown",
    "dt_verified",
    "dt_stale_assessment",
    "dt_incomplete_assessment",
    "retrieval_at_limit",
    "replan_at_limit",
    "calls_at_limit",
    "later_state",
    "uncited_scope",
    "agreeing_witnesses",
    "disjoint_claims",
    "not_applicable_citation",
    "resolved_conflict",
    "unresolved_conflict",
    "multiple_missing",
    "unicode_text",
    "zero_limits",
)


def valid_case(name: str) -> OutputTestData:
    value = make_test_output()
    if name == "multiple_actions":
        action = deepcopy(value.output["proposed_actions"][0])
        action.update(action_id="action-second", claim_id="claim-second-action")
        value.output["proposed_actions"].append(action)
    elif name == "multiple_claims":
        clone_claim(value)
    elif name == "sop_only_action":
        value.output["proposed_actions"][0]["evidence_refs"] = []
    elif name == "evidence_with_source":
        value = make_test_output(records=[evidence({"samples": [{"flag": True}]}, kind=EvidenceKind.WITH_SOURCE)])
    elif name in {"literal_true", "not_false", "all_true", "any_true"}:
        sop = definition()
        sop["steps"][0]["applicability"] = {
            "literal_true": {"op": "literal", "value": True},
            "not_false": {"op": "not", "operand": {"op": "literal", "value": False}},
            "all_true": {
                "op": "all",
                "operands": [
                    {"op": "literal", "value": True},
                    {"op": "equals", "requirement_id": "req-boolean", "expected": True},
                ],
            },
            "any_true": {
                "op": "any",
                "operands": [
                    {"op": "literal", "value": False},
                    {"op": "equals", "requirement_id": "req-boolean", "expected": True},
                ],
            },
        }[name]
        value = make_test_output(sop=sop)
    elif name == "optional_unknown":
        value = optional_unknown()
    elif name == "tagged_known":
        value = make_test_output(
            records=[evidence({"flag": {"status": "known", "value": True}}, source="synthetic-b")]
        )
    elif name == "enum_known":
        sop = definition()
        requirement = sop["steps"][0]["requirements"][0]
        requirement["value_type"] = {"kind": "enum", "allowed_values": ["alpha", "beta"]}
        sop["steps"][0]["applicability"]["expected"] = "alpha"
        sop["steps"][0]["transitions"][0]["condition"]["expected"] = "beta"
        value = make_test_output(records=[evidence({"samples": [{"flag": "alpha"}]})], sop=sop)
    elif name in {"handoff_known", "handoff_no_sop"}:
        handoff(value)
        if name == "handoff_no_sop":
            value.context_update(sop_evaluations=[])
    elif name.startswith("raw_"):
        if name == "raw_empty":
            value = make_test_output(records=[])
        elif name == "raw_ordered":
            value = make_test_output(
                records=[
                    evidence({"samples": [{"flag": True}]}),
                    evidence({"unrelated": True}, suffix="b"),
                ]
            )
        raw(value)
        value.output["mandatory_missing_information"] = []
    elif name == "state_empty":
        value = make_test_output(records=[])
        handoff(value)
        value.output["mandatory_missing_information"] = []
        value.context_update(sop_evaluations=[])
    elif name in {"saved_missing_items", "multiple_missing"}:
        handoff(value)
        needs = [
            {
                "missing_information_id": "missing-app",
                "question": "Synthetic question?",
                "required_by": "Synthetic caller requirement.",
                "candidate_source_or_tool_ids": [],
            }
        ]
        if name == "multiple_missing":
            needs.append(
                {
                    **needs[0],
                    "missing_information_id": "missing-second",
                    "question": "Another synthetic question?",
                }
            )
        state_update(value, mandatory_missing_information=needs)
        information(value)
        value.output["mandatory_missing_information"] = [
            {k: v for k, v in item.items() if k != "candidate_source_or_tool_ids"}
            | {"evidence_refs": []}
            for item in needs
        ]
    elif name == "new_missing":
        value = make_test_output(records=[evidence({})])
    elif name == "tagged_unknown":
        value = make_test_output(
            records=[
                evidence(
                    {"flag": {"status": "unknown", "reason": "Synthetic fact unknown."}},
                    source="synthetic-b",
                )
            ]
        )
    elif name == "contradiction":
        value = make_test_output(
            records=[
                evidence({"samples": [{"flag": True}]}),
                evidence({"samples": [{"flag": False}]}, suffix="b"),
            ]
        )
    elif name == "false_step":
        value = make_test_output(records=[evidence({"samples": [{"flag": False}]})])
        handoff(value)
    elif name == "authority_unknown":
        value = make_test_output(sop=definition(full=True))
        handoff(value)
    elif name.startswith("dt_"):
        value = with_dt(
            as_of="2026-10-24T03:01:00Z"
            if name == "dt_stale_assessment"
            else "2026-10-24T03:00:00Z",
            complete=name != "dt_incomplete_assessment",
        )
    elif name in {"retrieval_at_limit", "replan_at_limit", "calls_at_limit"}:
        counts = value.context.counts.model_dump()
        key = {
            "retrieval_at_limit": "retrieval_count",
            "replan_at_limit": "replan_count",
            "calls_at_limit": "agent_call_count",
        }[name]
        counts[key] = 3
        if key != "agent_call_count":
            assert value.state is not None
            routing = dict(value.state["routing_metadata"])
            routing[key] = 3
            state_update(value, routing_metadata=routing)
            # No SOP catalogue after rebinding: handoff requires no fabricated gate.
            handoff(value)
        value.context_update(counts=counts)
    elif name == "later_state":
        state_update(value, state_version=7)
        handoff(value)
    elif name in {"uncited_scope", "agreeing_witnesses", "disjoint_claims"}:
        value = make_test_output(
            records=[
                evidence({"samples": [{"flag": True}]}),
                evidence({"samples": [{"flag": True}]}, suffix="b"),
            ]
        )
        if name == "uncited_scope":
            value.output["assessment"]["claims"][0]["evidence_refs"] = value.output["assessment"][
                "claims"
            ][0]["evidence_refs"][:1]
        if name == "disjoint_claims":
            second = clone_claim(value)
            refs = second["evidence_refs"]
            second["evidence_refs"] = refs[1:]
            value.output["assessment"]["claims"][0]["evidence_refs"] = refs[:1]
    elif name == "not_applicable_citation":
        value = make_test_output(records=[evidence({"samples": [{"flag": False}]})])
        citation = value.output["proposed_actions"][0]["sop_refs"]
        handoff(value)
        value.output["assessment"]["claims"][0]["sop_refs"] = citation
    elif name in {"resolved_conflict", "unresolved_conflict"}:
        handoff(value)
        ref = {
            "run_id": value.context.run_id,
            "evidence_id": value.context.evidence_sources[0].evidence_id,
        }
        conflict = {
            "conflict_id": "synthetic-conflict",
            "propositions": ["Synthetic one.", "Synthetic two."],
            "evidence_refs": [ref],
            "status": "unresolved",
            "resolution_basis": None,
        }
        if name == "resolved_conflict":
            conflict.update(
                status="resolved",
                resolution_basis={"kind": "operator", "decision_id": "synthetic-decision"},
            )
        state_update(value, conflicts=[conflict])
        if name == "unresolved_conflict":
            value.output["unresolved_conflicts"] = [
                {
                    "conflict_id": conflict["conflict_id"],
                    "propositions": conflict["propositions"],
                    "evidence_refs": value.output["assessment"]["claims"][0]["evidence_refs"],
                }
            ]
    elif name == "unicode_text":
        value.output["assessment"]["summary"] = "Đánh giá thử nghiệm, không vận hành."
    elif name == "zero_limits":
        value.context_update(
            policy=value.context.policy.model_dump()
            | {"max_retrievals": 0, "max_replans": 0, "max_agent_calls": 0}
        )
    return value


@pytest.mark.parametrize("name", VALID_CASES)
def test_valid_full_outputs_keep_their_claims_when_saved_and_read(name: str) -> None:
    value = valid_case(name)
    result = value.validate()
    assert result.is_valid, (name, result.violations)
    assert (
        len(result.claims)
        == len(value.output["assessment"]["claims"]) + len(value.output["proposed_actions"]) + 1
    )
    exported = dump_full_output(result.output)
    assert dump_full_output(load_full_output_json(json.dumps(exported))) == exported


INVALID_CASES = (
    "wrong_schema",
    "obsolete_version_field",
    "extra_root",
    "extra_nested",
    "missing_basis",
    "null_basis",
    "cross_run",
    "cross_incident",
    "different_state_hash",
    "duplicate_claim",
    "duplicate_action",
    "empty_actions",
    "action_no_sop",
    "final_outcome_mismatch",
    "final_has_missing",
    "information_no_need",
    "handoff_no_question",
    "nonhandoff_question",
    "empty_assessment",
    "blank_claim",
    "duplicate_evidence",
    "wrong_evidence_kind",
    "foreign_evidence",
    "unsaved_evidence",
    "missing_body",
    "invalid_body",
    "changed_body_identity",
    "changed_sop_hash",
    "missing_sop_body",
    "missing_evaluation",
    "changed_evaluation_hash",
    "uncatalogued_sop",
    "wrong_step",
    "nonapplicable_action",
    "authority_action",
    "missing_information_left_out",
    "altered_missing",
    "conflict_left_out",
    "altered_conflict",
    "raw_action",
    "raw_sop_claim",
    "raw_hidden_state",
    "raw_wrong_order",
    "retrieval_over",
    "replan_over",
    "calls_over",
    "counter_mismatch",
    "incomplete_scope",
    "duplicate_source_identity",
    "dt_unavailable",
    "dt_outside_scope",
    "dt_stale_action",
    "unverified_dt",
    "newer_state",
)


def invalid_case(name: str) -> OutputTestData:
    value = make_test_output()
    out = value.output
    claim = out["assessment"]["claims"][0]
    action = out["proposed_actions"][0]
    if name == "wrong_schema":
        out["schema_id"] = "state_delta"
    elif name == "obsolete_version_field":
        out["schema_version"] = "unexpected_format"
    elif name == "extra_root":
        out["trusted"] = True
    elif name == "extra_nested":
        action["authority_override"] = True
    elif name == "missing_basis":
        del out["basis"]
    elif name == "null_basis":
        out["basis"] = None
    elif name == "cross_run":
        out["run_id"] = "other"
    elif name == "cross_incident":
        out["incident_id"] = "other"
    elif name == "different_state_hash":
        out["basis"] = deepcopy(out["basis"])
        out["basis"]["state"]["state_hash"]["value"] = "0" * 64
    elif name == "duplicate_claim":
        action["claim_id"] = claim["claim_id"]
    elif name == "duplicate_action":
        out["proposed_actions"].append(deepcopy(action))
    elif name == "empty_actions":
        out["proposed_actions"] = []
    elif name == "action_no_sop":
        action["sop_refs"] = []
    elif name == "final_outcome_mismatch":
        out["outcome"]["status"] = INFORMATION_REQUIRED
    elif name == "final_has_missing":
        out["mandatory_missing_information"] = [
            {
                "missing_information_id": "x",
                "question": "Synthetic?",
                "required_by": "Synthetic.",
                "evidence_refs": [],
            }
        ]
    elif name == "information_no_need":
        information(value)
    elif name == "handoff_no_question":
        handoff(value)
        out["outcome"]["operator_decision_requested"] = None
    elif name == "nonhandoff_question":
        out["outcome"]["operator_decision_requested"] = "Synthetic?"
    elif name == "empty_assessment":
        out["assessment"]["claims"] = []
    elif name == "blank_claim":
        claim["statement"] = "  "
    elif name == "duplicate_evidence":
        claim["evidence_refs"] *= 2
    elif name == "wrong_evidence_kind":
        claim["evidence_refs"][0]["schema_id"] = EvidenceKind.WITH_SOURCE
    elif name == "foreign_evidence":
        claim["evidence_refs"][0]["run_id"] = "other"
    elif name == "unsaved_evidence":
        claim["evidence_refs"][0]["evidence_id"] = "other"
    elif name == "missing_body":
        value.sources.records.clear()
    elif name == "invalid_body":
        value.sources.records[next(iter(value.sources.records))] = b'{"bad":true}'
    elif name == "changed_body_identity":
        key = next(iter(value.sources.records))
        record = json.loads(value.sources.records[key])
        record["evidence_id"] = "other"
        value.sources.records[key] = json.dumps(record).encode()
    elif name == "changed_sop_hash":
        key = next(iter(value.sources.sops))
        sop = json.loads(value.sources.sops[key])
        sop["description"] = "Changed source."
        value.sources.sops[key] = json.dumps(sop).encode()
    elif name == "missing_sop_body":
        value.sources.sops.clear()
    elif name == "missing_evaluation":
        value.sources.history.evaluations.clear()
    elif name == "changed_evaluation_hash":
        source = value.context.sop_evaluations[0].model_dump()
        source["artifact_hash"]["value"] = "0" * 64
        value.context_update(sop_evaluations=[source])
    elif name == "uncatalogued_sop":
        value.context_update(sop_evaluations=[])
    elif name == "wrong_step":
        action["sop_refs"][0]["step_ref"]["step_id"] = "other"
    elif name == "nonapplicable_action":
        value = make_test_output(records=[evidence({"samples": [{"flag": False}]})])
    elif name == "authority_action":
        value = make_test_output(sop=definition(full=True))
        value.output.update(
            recommended_decision="recommend_action", mandatory_missing_information=[]
        )
        value.output["proposed_actions"] = [action]
        value.output["outcome"] = out["outcome"]
    elif name in {"missing_information_left_out", "altered_missing"}:
        value = valid_case("saved_missing_items")
        if name == "missing_information_left_out":
            handoff(value)
            value.output["mandatory_missing_information"] = []
        else:
            value.output["mandatory_missing_information"][0]["question"] = "Changed?"
    elif name in {"conflict_left_out", "altered_conflict"}:
        value = valid_case("unresolved_conflict")
        if name == "conflict_left_out":
            value.output["unresolved_conflicts"] = []
        else:
            value.output["unresolved_conflicts"][0]["propositions"] = [
                "Changed one.",
                "Changed two.",
            ]
    elif name == "raw_action":
        original = deepcopy(action)
        raw(value)
        out.update(
            recommended_decision="recommend_action",
            proposed_actions=[original],
            decision_state={
                "status": "final_recommendation",
                "reason": "Synthetic.",
                "operator_decision_requested": None,
            },
        )
    elif name == "raw_sop_claim":
        citation = deepcopy(action["sop_refs"])
        raw(value)
        claim["sop_refs"] = citation
    elif name == "raw_hidden_state":
        raw(value)
        value.state = dump_incident_state(initial_state())
    elif name == "raw_wrong_order":
        value = valid_case("raw_ordered")
        value.context_update(evidence_sources=list(reversed(value.context.evidence_sources)))
    elif name in {"retrieval_over", "replan_over", "calls_over", "counter_mismatch"}:
        counts = value.context.counts.model_dump()
        counts[
            {
                "retrieval_over": "retrieval_count",
                "replan_over": "replan_count",
                "calls_over": "agent_call_count",
                "counter_mismatch": "retrieval_count",
            }[name]
        ] = 1 if name == "counter_mismatch" else 4
        value.context_update(counts=counts)
    elif name == "incomplete_scope":
        value.context_update(evidence_sources=[])
    elif name == "duplicate_source_identity":
        source = value.context.evidence_sources[0].model_dump()
        source["schema_id"] = EvidenceKind.WITH_SOURCE
        value.context_update(evidence_sources=[*value.context.evidence_sources, source])
    elif name.startswith("dt_") or name == "unverified_dt":
        value = with_dt(
            as_of="2026-10-24T03:01:00Z" if name == "dt_stale_action" else "2026-10-24T03:00:00Z"
        )
        citation = value.output["assessment"]["claims"][0]["digital_twin_refs"][0]
        if name == "dt_unavailable":
            value.dt_service = None
        elif name == "dt_outside_scope":
            citation["entity_ids"] = ["undelivered-entity"]
        elif name == "dt_stale_action":
            value.output["proposed_actions"][0]["digital_twin_refs"] = [citation]
        else:
            value.context_update(dt_contexts=[])
    elif name == "newer_state":
        assert value.state is not None
        value.state["state_version"] += 1
    return value


@pytest.mark.parametrize("name", INVALID_CASES)
def test_invalid_full_outputs_return_errors_without_claims(name: str) -> None:
    value = invalid_case(name)
    result = value.validate()
    assert not result.is_valid, name
    assert result.violations and not result.claims and result.output is None


def test_output_mismatch_and_limit_errors_are_reported_in_order() -> None:
    value = invalid_case("different_state_hash")
    value.context_update(
        run_id="other",
        counts={"retrieval_count": 4, "replan_count": 4, "agent_call_count": 4},
    )

    result = value.validate()

    assert [(error.code, error.loc) for error in result.violations] == [
        ("OUTPUT_IDENTITY_MISMATCH", ()),
        (OUTPUT_BASIS_MISMATCH, ("basis",)),
        (EXECUTION_LIMIT_EXCEEDED, ("context", "counts", "retrieval_count")),
        (EXECUTION_LIMIT_EXCEEDED, ("context", "counts", "replan_count")),
        (EXECUTION_LIMIT_EXCEEDED, ("context", "counts", "agent_call_count")),
    ]
    assert result.output is None and not result.claims


@pytest.mark.parametrize("target", ["root", "claim", "basis", "outcome"])
def test_model_copy_extras_rejected_before_export(target: str) -> None:
    parsed = parse_full_output(make_test_output().output)
    if target == "root":
        bad = parsed.model_copy(update={"trusted": True})
    elif target == "claim":
        bad = parsed.model_copy(
            update={
                "assessment": parsed.assessment.model_copy(
                    update={
                        "claims": (
                            parsed.assessment.claims[0].model_copy(update={"trusted": True}),
                        )
                    }
                )
            }
        )
    elif target == "basis":
        bad = parsed.model_copy(update={"basis": parsed.basis.model_copy(update={"trusted": True})})
    else:
        bad = parsed.model_copy(
            update={"outcome": parsed.outcome.model_copy(update={"trusted": True})}
        )
    with pytest.raises(StructuredOutputValidationError):
        dump_full_output(bad)


def test_report_and_state_readers_reject_each_others_formats() -> None:
    from incident_platform.output import parse_structured_output

    with pytest.raises(StructuredOutputValidationError):
        parse_structured_output(make_test_output().output)
    with pytest.raises(StructuredOutputValidationError):
        parse_full_output({"schema_id": "report_output"})


@pytest.mark.parametrize(
    "candidate",
    [None, [], {"schema_id": "state_output", "bad": float("nan")}],
)
def test_invalid_python_source_is_structured(candidate: object) -> None:
    with pytest.raises(StructuredOutputValidationError):
        parse_full_output(candidate)


@pytest.mark.parametrize(
    "raw_text",
    ['{"schema_id":', '{"schema_id":"structured_output","schema_id":"structured_output"}', "NaN"],
)
def test_raw_json_rejection_is_a_result(raw_text: str) -> None:
    from incident_platform.output import validate_full_output

    value = make_test_output()
    result = validate_full_output(
        raw_text, value.context, saved_state=value.state, source_reader=value.sources
    )
    assert not result.is_valid and result.violations


def test_raw_output_size_limit_is_checked_before_json_parsing() -> None:
    from incident_platform.output import validate_full_output

    value = make_test_output()
    value.context_update(policy=value.context.policy.model_dump() | {"max_raw_output_chars": 1})
    result = validate_full_output(
        "xx", value.context, saved_state=value.state, source_reader=value.sources
    )
    assert result.violations[0].code == "OUTPUT_TOO_LARGE"


@pytest.mark.parametrize("metadata", ["__pydantic_extra__", "__pydantic_private__"])
def test_full_output_checks_reject_invalid_model_details(metadata: str) -> None:
    from pydantic import ValidationError

    from incident_platform.output.full_model import FullStructuredOutput

    parsed = parse_full_output(make_test_output().output)
    object.__delattr__(parsed, metadata)
    with pytest.raises(StructuredOutputValidationError) as error:
        parse_full_output(parsed)
    assert error.value.violations[0].code == INVALID_JSON_VALUE
    with pytest.raises(ValidationError):
        FullStructuredOutput.model_validate({"basis": parsed})


def test_direct_full_model_rejects_original_extra_and_cycles() -> None:
    from pydantic import ValidationError

    from incident_platform.output.full_model import FullStructuredOutput

    parsed = parse_full_output(make_test_output().output).model_copy(update={"trusted": True})
    with pytest.raises(ValidationError):
        FullStructuredOutput.model_validate(parsed)
    value = make_test_output().output
    value["cycle"] = value
    with pytest.raises(StructuredOutputValidationError):
        parse_full_output(value)


@pytest.mark.parametrize("kind", ["extra", "metadata"])
def test_saved_state_rejects_unchecked_original_models(kind: str) -> None:
    from incident_platform.state import parse_incident_state

    value = make_test_output()
    state = parse_incident_state(value.state)
    if kind == "extra":
        state = state.model_copy(update={"trusted": True})
    else:
        object.__delattr__(state, "__pydantic_extra__")
    value.state = state
    result = value.validate()
    assert not result.is_valid and result.violations[0].code in {
        "extra_forbidden",
        INVALID_JSON_VALUE,
    }


def test_application_context_is_revalidated_not_a_constructible_capability() -> None:
    from incident_platform.output import InvalidFullOutputContextError

    value = make_test_output()
    value.context = value.context.model_copy(update={"trusted": True})
    with pytest.raises(InvalidFullOutputContextError) as error:
        value.validate()
    assert error.value.to_dict()["violations"]


def test_full_result_cannot_carry_rejected_output_material() -> None:
    from incident_platform.contracts.errors import ContractViolation
    from incident_platform.output import FullOutputValidationResult

    value = make_test_output().validate()
    with pytest.raises(ValueError):
        FullOutputValidationResult(
            value.output, (ContractViolation("X", (), "Rejected."),), value.claims
        )


def test_source_provider_failure_propagates_without_becoming_missing() -> None:
    from sop_evaluation_test_setup import Sources

    from incident_platform.sop.evaluation_sources import EvidenceSourceRef

    class FailingSources(Sources):
        def evidence_json(self, reference: EvidenceSourceRef) -> bytes | None:
            raise RuntimeError("registered source unavailable")

    value = make_test_output()
    value.sources.__class__ = FailingSources
    with pytest.raises(RuntimeError, match="registered source unavailable"):
        value.validate()


def test_duplicate_evaluation_identity_even_with_distinct_hash_rejected() -> None:
    value = make_test_output()
    other = value.context.sop_evaluations[0].model_dump()
    other["artifact_hash"]["value"] = "0" * 64
    value.context_update(sop_evaluations=[*value.context.sop_evaluations, other])
    assert value.validate().violations[0].code == "DUPLICATE_SOURCE_IDENTITY"


def test_unresolved_item_cannot_cite_undelivered_evidence() -> None:
    value = valid_case("saved_missing_items")
    value.output["mandatory_missing_information"][0]["evidence_refs"] = [
        value.context.evidence_sources[0]
        .model_copy(update={"evidence_id": "unsaved"})
        .model_dump()
    ]
    assert any(v.code == UNDELIVERED_EVIDENCE_REFERENCE for v in value.validate().violations)


def test_reverified_dt_action_and_empty_selection_are_distinct() -> None:
    value = with_dt()
    citation = value.output["assessment"]["claims"][0]["digital_twin_refs"][0]
    value.output["proposed_actions"][0]["digital_twin_refs"] = [citation]
    assert value.validate().is_valid
    citation.update(entity_ids=[], relation_ids=[])
    assert any(v.code == DT_ACTION_NOT_RESOLVED for v in value.validate().violations)


@pytest.mark.parametrize("metadata", ["__pydantic_extra__", "__pydantic_private__"])
def test_context_metadata_rejected_before_pydantic_extraction(metadata: str) -> None:
    from incident_platform.output import InvalidFullOutputContextError

    value = make_test_output()
    object.__delattr__(value.context, metadata)
    with pytest.raises(InvalidFullOutputContextError) as error:
        value.validate()
    assert error.value.violations[0].code == INVALID_JSON_VALUE


def test_wrong_application_policy_type_is_structured_context_error() -> None:
    from incident_platform.output import InvalidFullOutputContextError

    value = make_test_output()
    value.context = value.context.model_copy(update={"policy": {"trusted": True}})
    with pytest.raises(InvalidFullOutputContextError):
        value.validate()


def test_current_sop_candidate_validates_without_entering_saved_history() -> None:
    value = make_test_output()
    evaluation_reader = CurrentEvaluations(value)
    reference = value.context.sop_evaluations[0]
    value.sources.history = History()
    assert not value.validate().is_valid
    result = validate_full_output(
        value.output, value.context, saved_state=value.state,
        source_reader=value.sources, evaluation_reader=evaluation_reader,
    )
    assert result.is_valid and result.claims[1].sops
    assert value.sources.history.evaluation_json(reference) is None
    assert not value.sources.history.requirements and not value.sources.history.items


@pytest.mark.parametrize(
    ("mutation", "expected"),
    [
        ("missing", "INPUT_IDENTITY_MISMATCH"),
        ("id", SOP_SOURCE_MISMATCH),
        ("hash", SOP_SOURCE_MISMATCH),
        ("state", SOP_SOURCE_MISMATCH),
        ("result", EVALUATION_RESULT_MISMATCH),
    ],
)
def test_failed_current_source_read_skips_history_and_blocks_validation(
    mutation: str, expected: str,
) -> None:
    value = make_test_output()
    evaluation_reader = CurrentEvaluations(value)
    reference = value.context.sop_evaluations[0]
    # Leave the favorable history make_test_output intact to detect unsafe fallback.
    document = json.loads(evaluation_reader.documents[reference.evaluation_id])
    if mutation == "missing":
        evaluation_reader.documents.clear()
    else:
        if mutation == "id":
            document["evaluation_id"] = "different-evaluation"
        elif mutation == "state":
            document["input"]["state"]["state_hash"]["value"] = "0" * 64
        else:
            document["step_results"][0]["reason"] = "Untrusted replacement reason."
        evaluation_reader.documents[reference.evaluation_id] = json.dumps(document).encode()
        if mutation in ("state", "result"):
            changed = prior_ref(parse_sop_evaluation(document))
            value.context_update(sop_evaluations=[changed])
            value.output["proposed_actions"][0]["sop_refs"][0]["evaluation"] = changed
    result = validate_full_output(
        value.output, value.context, saved_state=value.state,
        source_reader=value.sources, evaluation_reader=evaluation_reader,
    )
    assert not result.is_valid and result.violations[0].code == expected
