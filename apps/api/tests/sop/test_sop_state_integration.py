"""Rebuild the incident state after adding and clearing missing procedure facts."""

import pytest
from incident_state_test_data import delta, ref
from sop_definition_test_data import (
    Doc,  # Test JSON can contain several value types.
)
from sop_evaluation_test_setup import (
    History,
    Sources,
    definition,
    evidence,
    existing_input,
    json_bytes,
    setup,
)

from incident_platform.contracts.procedure_applicability import SOP_DOES_NOT_APPLY
from incident_platform.contracts.procedure_check_codes import (
    EVALUATION_RESULT_MISMATCH,
    INVALID_MISSING_ITEM_LINK,
)
from incident_platform.evidence.model import EvidenceKind
from incident_platform.sop.evaluation import SopEvaluationValidationError, parse_sop_evaluation
from incident_platform.sop.evaluation_model import MissingProposal, SopEvaluation
from incident_platform.sop.evaluation_sources import EvaluationInput
from incident_platform.sop.evaluator import evaluate_sop
from incident_platform.sop.state_updates import (
    SopMissingInformationTransition,
    apply_sop_missing_information_delta,
)
from incident_platform.state import (
    IncidentState,
    StateDelta,
    StateVersionConflictError,
    apply_state_delta,
    dump_incident_state,
    hash_incident_state,
    parse_incident_state,
    replay_state_deltas,
)
from incident_platform.state.binding import bind_incident_state


def addition(proposal: MissingProposal) -> Doc:
    return {"op": "add_missing_information", "missing_information": {
        "missing_information_id": proposal.missing_information_id,
        "question": proposal.question, "required_by": proposal.required_by,
        "candidate_source_or_tool_ids": list(proposal.candidate_source_or_tool_ids),
    }}


def resolution(item_id: str, evidence_id: str) -> Doc:
    return {"op": "resolve_missing_information", "missing_information_id": item_id,
            "resolution_basis": {"kind": "evidence", "evidence_ref": ref(evidence_id)}}


def opened() -> tuple[Sources, IncidentState, EvaluationInput, SopMissingInformationTransition]:
    sources, document, inp = setup([evidence({"samples": [{}]})])
    state = parse_incident_state(document)
    evaluation = evaluate_sop("eval-open", inp, saved_state=state, source_reader=sources)
    sources.history = History((evaluation,))
    command = delta(state.state_version, [addition(evaluation.missing_item_proposals[0])])
    accepted = apply_sop_missing_information_delta(state, command, evaluation, source_reader=sources)
    sources.history = History((evaluation,))
    return sources, state, inp, accepted


def with_answer(value: bool = True, *, include_unrelated: bool = False) -> tuple[
    Sources, IncidentState, SopMissingInformationTransition, StateDelta, IncidentState,
    EvaluationInput, SopEvaluation,
]:
    sources, initial, inp, accepted = opened()
    record = evidence({"samples": [{"flag": value}]}, suffix="b")
    sources.records[(initial.run_id, record["evidence_id"])] = json_bytes(record)
    changes = [{"op": "add_evidence_ref", "evidence_ref": ref(record["evidence_id"])}]
    extra_records = [record]
    if include_unrelated:
        unrelated = evidence({"samples": [{"flag": value}]}, suffix="unrelated", source="other")
        sources.records[(initial.run_id, unrelated["evidence_id"])] = json_bytes(unrelated)
        changes.append({"op": "add_evidence_ref", "evidence_ref": ref(unrelated["evidence_id"])})
        extra_records.append(unrelated)
    incoming = delta(accepted.state.state_version, changes)
    current = apply_state_delta(accepted.state, incoming)
    raw = existing_input(inp, accepted.evaluation, dump_incident_state(current)).model_dump(mode="json")
    raw["evidence_sources"] += [{
        "schema_id": r["schema_id"],
        "run_id": current.run_id, "evidence_id": r["evidence_id"],
    } for r in extra_records]
    inp = EvaluationInput.model_validate(raw)
    evaluation = evaluate_sop("eval-answer", inp, saved_state=current, source_reader=sources)
    sources.history = History((accepted.evaluation, evaluation))
    return sources, initial, accepted, incoming, current, inp, evaluation


@pytest.mark.parametrize("answer", [True, False])
def test_create_and_explicitly_resolve_known_answer_without_mutating_input(answer: bool) -> None:
    sources, initial, first, incoming, current, _inp, evaluation = with_answer(answer)
    before = hash_incident_state(current)
    item_id = first.state.mandatory_missing_information[0].missing_information_id
    command = delta(current.state_version, [resolution(item_id, "synthetic-b")])
    accepted = apply_sop_missing_information_delta(current, command, evaluation, source_reader=sources)
    assert accepted.state.mandatory_missing_information == ()
    assert current.mandatory_missing_information
    assert hash_incident_state(current) == before
    assert accepted.evaluation_ref.evaluation_id == evaluation.evaluation_id
    assert accepted.evaluation.requirement_results[0].binding.value is answer
    if not answer:
        assert accepted.evaluation.step_results[0].applicability == SOP_DOES_NOT_APPLY
    replayed = replay_state_deltas(initial, [first.delta, incoming, accepted.delta])
    assert replayed.state_hash == hash_incident_state(accepted.state)
    assert replayed.uncertainty_audit[0].resolution_basis.evidence_ref.evidence_id == "synthetic-b"


def test_creation_copies_declared_text_and_candidate_set() -> None:
    sop = definition()
    sop["steps"][0]["requirements"][0]["candidate_source_or_tool_ids"] = ["synthetic-a", "synthetic-b"]
    sources, document, inp = setup([evidence({"samples": [{}]})], sop=sop)
    state = parse_incident_state(document)
    evaluation = evaluate_sop("eval-create", inp, saved_state=state, source_reader=sources)
    proposal = evaluation.missing_item_proposals[0]
    change = addition(proposal)
    change["missing_information"]["candidate_source_or_tool_ids"].reverse()
    accepted = apply_sop_missing_information_delta(state, delta(0, [change]), evaluation, source_reader=sources)
    item = accepted.state.mandatory_missing_information[0]
    assert item.question == proposal.question and item.required_by == proposal.required_by
    assert set(item.candidate_source_or_tool_ids) == set(proposal.candidate_source_or_tool_ids)
    assert state.mandatory_missing_information == ()


@pytest.mark.parametrize("field,value", [
    ("question", "Unrelated question."), ("required_by", "Unrelated requirement."),
    ("candidate_source_or_tool_ids", ["unrelated"]), ("missing_information_id", "unrelated"),
])
def test_unapproved_addition_cannot_change_verified_proposal(field: str, value: object) -> None:
    sources, document, inp = setup([evidence({"samples": [{}]})])
    state = parse_incident_state(document)
    evaluation = evaluate_sop("eval-proposal", inp, saved_state=state, source_reader=sources)
    change = addition(evaluation.missing_item_proposals[0])
    change["missing_information"][field] = value
    before = hash_incident_state(state)
    with pytest.raises(SopEvaluationValidationError) as failure:
        apply_sop_missing_information_delta(state, delta(0, [change]), evaluation, source_reader=sources)
    assert failure.value.violations[0].code == INVALID_MISSING_ITEM_LINK
    assert failure.value.violations[0].loc == ("delta", "changes", 0)
    assert hash_incident_state(state) == before


def test_state_evidence_membership_alone_cannot_answer_an_unrelated_requirement() -> None:
    sources, _, first, _, current, _, evaluation = with_answer(include_unrelated=True)
    item_id = first.state.mandatory_missing_information[0].missing_information_id
    with pytest.raises(SopEvaluationValidationError):
        apply_sop_missing_information_delta(
            current, delta(current.state_version, [resolution(item_id, "synthetic-unrelated")]),
            evaluation, source_reader=sources,
        )
    assert current.mandatory_missing_information


def test_missing_answer_is_maintained_despite_an_explicit_attempt_to_resolve() -> None:
    sources, _, inp, first = opened()
    current = first.state
    linked = existing_input(inp, first.evaluation, dump_incident_state(current))
    evaluation = evaluate_sop("eval-still-missing", linked, saved_state=current, source_reader=sources)
    item_id = current.mandatory_missing_information[0].missing_information_id
    with pytest.raises(SopEvaluationValidationError):
        apply_sop_missing_information_delta(
            current, delta(current.state_version, [resolution(item_id, "synthetic-a")]),
            evaluation, source_reader=sources,
        )
    assert current.mandatory_missing_information


def test_known_fact_still_needs_existing_typed_link_and_verified_evidence_basis() -> None:
    sources, document, inp = setup()
    state = parse_incident_state(document)
    evaluation = evaluate_sop("eval-unlinked", inp, saved_state=state, source_reader=sources)
    with pytest.raises(SopEvaluationValidationError):
        apply_sop_missing_information_delta(
            state, delta(0, [resolution("missing-req-boolean", "synthetic-a")]),
            evaluation, source_reader=sources,
        )


@pytest.mark.parametrize("basis", [
    {"kind": "duplicate_or_invalid_record", "evidence_ref": ref("synthetic-b")},
    {"kind": "sop", "sop_id": "synthetic-sop", "step_set": "basic_steps", "step_id": "step-a"},
])
def test_this_evidence_adapter_does_not_invent_other_resolution_policies(basis: object) -> None:
    sources, _, first, _, current, _, evaluation = with_answer()
    change = resolution(first.state.mandatory_missing_information[0].missing_information_id, "synthetic-b")
    change["resolution_basis"] = basis
    with pytest.raises(SopEvaluationValidationError):
        apply_sop_missing_information_delta(
            current, delta(current.state_version, [change]), evaluation, source_reader=sources
        )


def test_unrelated_delta_and_duplicate_item_changes_are_not_silently_consumed() -> None:
    sources, document, inp = setup([evidence({"samples": [{}]})])
    state = parse_incident_state(document)
    evaluation = evaluate_sop("eval-selection", inp, saved_state=state, source_reader=sources)
    for changes in [
        [{"op": "increment_routing_counter", "counter": "retrieval"}],
        [addition(evaluation.missing_item_proposals[0])] * 2,
    ]:
        with pytest.raises(SopEvaluationValidationError):
            apply_sop_missing_information_delta(state, delta(0, changes), evaluation, source_reader=sources)


def test_internally_valid_proposal_tampering_is_recomputed_before_transition() -> None:
    sources, document, inp = setup([evidence({"samples": [{}]})])
    state = parse_incident_state(document)
    evaluation = evaluate_sop("eval-authored", inp, saved_state=state, source_reader=sources)
    proposal = evaluation.missing_item_proposals[0].model_copy(update={"question": "Forged question."})
    forged = parse_sop_evaluation(evaluation.model_copy(update={"missing_item_proposals": (proposal,)}))
    with pytest.raises(SopEvaluationValidationError) as failure:
        apply_sop_missing_information_delta(state, delta(0, [addition(proposal)]), forged, source_reader=sources)
    assert failure.value.violations[0].code == EVALUATION_RESULT_MISMATCH
    assert state.mandatory_missing_information == ()


def test_sop_change_based_on_an_old_state_is_rejected() -> None:
    sources, _, first, _, current, _, evaluation = with_answer()
    command = delta(current.state_version-1, [resolution(
        first.state.mandatory_missing_information[0].missing_information_id, "synthetic-b"
    )])
    with pytest.raises(StateVersionConflictError):
        apply_sop_missing_information_delta(current, command, evaluation, source_reader=sources)
    assert current.mandatory_missing_information


def test_provider_failure_is_not_replaced_by_a_lifecycle_or_unknown_result(monkeypatch: pytest.MonkeyPatch) -> None:
    sources, _, first, _, current, _, evaluation = with_answer()
    def broken(reference: object) -> bytes:
        raise RuntimeError("source unavailable")
    monkeypatch.setattr(sources, "evidence_json", broken)
    with pytest.raises(RuntimeError, match="source unavailable"):
        apply_sop_missing_information_delta(current, delta(current.state_version, [resolution(
            first.state.mandatory_missing_information[0].missing_information_id, "synthetic-b"
        )]), evaluation, source_reader=sources)
    assert current.mandatory_missing_information


def test_unknown_answer_never_silently_resolves() -> None:
    sources, _, inp, first = opened()
    record = evidence({"flag": {"status": "unknown", "reason": "Synthetic test uncertainty."}},
                      source="synthetic-b", suffix="unknown")
    sources.records[(first.state.run_id, record["evidence_id"])] = json_bytes(record)
    current = apply_state_delta(first.state, delta(first.state.state_version, [
        {"op": "add_evidence_ref", "evidence_ref": ref(record["evidence_id"])}
    ]))
    raw = existing_input(inp, first.evaluation, dump_incident_state(current)).model_dump(mode="json")
    raw["evidence_sources"].append({"schema_id": EvidenceKind.RECORD,
                                    "run_id": current.run_id, "evidence_id": record["evidence_id"]})
    evaluation = evaluate_sop("eval-unknown", EvaluationInput.model_validate(raw),
                              saved_state=current, source_reader=sources)
    assert evaluation.requirement_results[0].binding.status == "unknown"
    item_id = current.mandatory_missing_information[0].missing_information_id
    with pytest.raises(SopEvaluationValidationError):
        apply_sop_missing_information_delta(current, delta(current.state_version, [
            resolution(item_id, record["evidence_id"])
        ]), evaluation, source_reader=sources)
    assert current.mandatory_missing_information


def test_explicit_recurrence_keeps_id_and_complete_replay_audit() -> None:
    sources, initial, first, incoming, current, inp, answered = with_answer(False)
    item_id = first.state.mandatory_missing_information[0].missing_information_id
    closed = apply_sop_missing_information_delta(current, delta(current.state_version, [
        resolution(item_id, "synthetic-b")
    ]), answered, source_reader=sources)
    sources.history = History((first.evaluation, answered))
    record = evidence({"samples": [{"flag": True}]}, suffix="c")
    sources.records[(current.run_id, record["evidence_id"])] = json_bytes(record)
    new_evidence = delta(closed.state.state_version, [
        {"op": "add_evidence_ref", "evidence_ref": ref(record["evidence_id"])}
    ])
    changed = apply_state_delta(closed.state, new_evidence)
    raw = inp.model_dump(mode="json")
    raw["state"] = bind_incident_state(changed).model_dump(mode="json")
    raw["evidence_sources"].append({"schema_id": EvidenceKind.RECORD,
                                    "run_id": current.run_id, "evidence_id": record["evidence_id"]})
    raw["item_bindings"][0] = {"kind": "proposed", "missing_information_id": item_id,
                                "requirement_ref": raw["item_bindings"][0]["requirement_ref"]}
    recurring = evaluate_sop("eval-recurring", EvaluationInput.model_validate(raw),
                             saved_state=changed, source_reader=sources)
    assert recurring.requirement_results[0].binding.status == "conflicted"
    assert changed.mandatory_missing_information == ()
    # No proposal mutates State; only the explicit accepted delta adds the item again.
    repeated = apply_sop_missing_information_delta(changed, delta(changed.state_version, [
        addition(recurring.missing_item_proposals[0])
    ]), recurring, source_reader=sources)
    assert repeated.state.mandatory_missing_information[0].missing_information_id == item_id
    replayed = replay_state_deltas(initial, [first.delta, incoming, closed.delta, new_evidence, repeated.delta])
    assert replayed.state_hash == hash_incident_state(repeated.state)
    assert len(replayed.uncertainty_audit) == 2
    assert replayed.uncertainty_audit[0].resolved_in_version == closed.state.state_version
    assert replayed.uncertainty_audit[1].resolved_in_version is None
    linked = existing_input(EvaluationInput.model_validate(raw), recurring, dump_incident_state(repeated.state))
    sources.history = History((first.evaluation, answered, recurring))
    still_conflicted = evaluate_sop("eval-still-conflicted", linked,
                                   saved_state=repeated.state, source_reader=sources)
    with pytest.raises(SopEvaluationValidationError):
        apply_sop_missing_information_delta(repeated.state, delta(repeated.state.state_version, [
            resolution(item_id, "synthetic-b")
        ]), still_conflicted, source_reader=sources)
