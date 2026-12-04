"""Check how history links to the incident and its stable IDs."""

import copy

import pytest
from sop_definition_test_data import Doc, synthetic_requirement_ref
from sop_evaluation_test_setup import (
    History,
    Sources,
    definition,
    evidence,
    existing_input,
    json_bytes,
    prior_ref,
    setup,
)

from incident_platform.contracts.procedure_applicability import SOP_DOES_NOT_APPLY
from incident_platform.contracts.procedure_check_codes import (
    INVALID_MISSING_ITEM_LINK,
    UNTRUSTED_SOURCE_CONTEXT,
)
from incident_platform.sop.evaluation import (
    SopEvaluationValidationError,
    dump_sop_evaluation,
    load_sop_evaluation_json,
)
from incident_platform.sop.evaluation_model import SopEvaluation
from incident_platform.sop.evaluation_sources import EvaluationInput
from incident_platform.sop.evaluator import evaluate_sop, recompute_sop_evaluation
from incident_platform.state import incident_state_json_bytes, parse_incident_state
from incident_platform.state.binding import bind_incident_state


def missing_prior() -> SopEvaluation:
    source, state, inp = setup([])
    return evaluate_sop("prior", inp, saved_state=state, source_reader=source)


def case() -> tuple[Sources, Doc, EvaluationInput, SopEvaluation]:
    prior = missing_prior()
    source, state, inp = setup()
    state["state_version"] = 1
    proposal = prior.missing_item_proposals[0]
    state["mandatory_missing_information"] = [
        {
            "missing_information_id": proposal.missing_information_id,
            "question": proposal.question,
            "required_by": proposal.required_by,
            "candidate_source_or_tool_ids": list(proposal.candidate_source_or_tool_ids),
        }
    ]
    source.history = History((prior,))
    return source, state, existing_input(inp, prior, state), prior


def test_existing_link_stays_open_after_known_answer_and_applicability_drift() -> None:
    source, state, inp, _ = case()
    before = incident_state_json_bytes(parse_incident_state(state))
    result = evaluate_sop("current", inp, saved_state=state, source_reader=source)
    assert result.requirement_results[0].binding.status == "known"
    assert result.missing_item_links[0].kind == "existing" and result.missing_item_proposals == ()
    assert incident_state_json_bytes(parse_incident_state(state)) == before
    source.records[(state["run_id"], "synthetic-a")] = json_bytes(
        evidence({"samples": [{"flag": False}]})
    )
    result = evaluate_sop("later", inp, saved_state=state, source_reader=source)
    assert result.step_results[0].applicability == SOP_DOES_NOT_APPLY
    assert len(result.missing_item_links) == 1 and state["mandatory_missing_information"]


def test_same_version_reevaluation_keeps_exact_state_identity() -> None:
    prior = missing_prior()
    source, state, inp = setup([])
    source.history = History((prior,))
    result = evaluate_sop("different-evaluation", inp, saved_state=state, source_reader=source)
    assert (
        result.missing_item_proposals[0].missing_information_id
        == prior.missing_item_proposals[0].missing_information_id
    )
    source, changed, changed_input = setup()
    source.history = History((prior,))
    with pytest.raises(SopEvaluationValidationError):
        evaluate_sop(
            "same-version-different-state",
            changed_input,
            saved_state=changed,
            source_reader=source,
        )


def test_stable_id_recurrence_after_resolution_is_only_a_new_proposal() -> None:
    prior = missing_prior()
    source, state, inp = setup([])
    state["state_version"] = 2
    source.history = History((prior,))
    raw = inp.model_dump(mode="json")
    raw["state"] = bind_incident_state(state).model_dump()
    before = copy.deepcopy(state)
    result = evaluate_sop(
        "recurrence",
        EvaluationInput.model_validate(raw),
        saved_state=state,
        source_reader=source,
    )
    assert result.missing_item_links[0].kind == "proposed"
    assert (
        result.missing_item_proposals[0].missing_information_id
        == prior.missing_item_proposals[0].missing_information_id
    )
    assert state == before and state["mandatory_missing_information"] == []


@pytest.mark.parametrize(
    "change",
    [
        "future",
        "same-id",
        "run",
        "incident",
        "missing-prior",
        "prior-hash",
        "prior-id",
        "closed-existing",
        "changed-id",
        "proposed-open",
        "missing-binding",
        "extra-binding",
    ],
)
def test_history_and_current_state_fail_closed(change: str) -> None:
    source, state, inp, prior = case()
    raw = inp.model_dump(mode="json")
    prior_document = dump_sop_evaluation(prior)
    if change in ("future", "same-id", "run", "incident"):
        if change == "future":
            prior_document["input"]["state"]["state_version"] = 2
        elif change == "same-id":
            prior_document["evaluation_id"] = "current"
        elif change == "run":
            prior_document["input"]["state"]["run_id"] = "other-run"
        else:
            prior_document["input"]["state"]["incident_id"] = "other-incident"
        changed_prior = load_sop_evaluation_json(json_bytes(prior_document))
        source.history = History((changed_prior,))
        raw["item_bindings"][0]["prior_evaluation"] = prior_ref(changed_prior)
    elif change == "missing-prior":
        source.history.evaluations.clear()
    elif change == "prior-hash":
        raw["item_bindings"][0]["prior_evaluation"]["artifact_hash"]["value"] = "0" * 64
    elif change == "prior-id":
        raw["item_bindings"][0]["prior_evaluation"]["evaluation_id"] = "wrong"
        source.history.evaluations["wrong"] = json_bytes(prior_document)
    elif change == "closed-existing":
        state["mandatory_missing_information"] = []
        raw["state"] = bind_incident_state(state).model_dump()
    elif change == "changed-id":
        raw["item_bindings"][0]["missing_information_id"] = "different-item"
    elif change == "proposed-open":
        raw["item_bindings"][0]["kind"] = "proposed"
        del raw["item_bindings"][0]["prior_evaluation"]
    elif change == "missing-binding":
        raw["item_bindings"] = []
    else:
        raw["item_bindings"].append(
            {
                "kind": "proposed",
                "requirement_ref": synthetic_requirement_ref("other"),
                "missing_information_id": "other",
            }
        )
    with pytest.raises(SopEvaluationValidationError):
        evaluate_sop(
            "current",
            EvaluationInput.model_validate(raw),
            saved_state=state,
            source_reader=source,
        )


def test_matching_text_cannot_link_an_existing_question() -> None:
    source, state, inp, _ = case()
    source.history = History()
    raw = inp.model_dump(mode="json")
    raw["item_bindings"][0] = {
        "kind": "proposed",
        "requirement_ref": synthetic_requirement_ref(),
        "missing_information_id": "missing-req-boolean",
    }
    with pytest.raises(SopEvaluationValidationError):
        evaluate_sop(
            "current",
            EvaluationInput.model_validate(raw),
            saved_state=state,
            source_reader=source,
        )


def test_historical_id_of_another_requirement_is_not_reused() -> None:
    sop = definition(full=True)
    sop["steps"][0]["requirements"][0]["mandatory"] = True
    source, state, inp = setup([], sop=sop)
    prior_input = inp.model_dump(mode="json")
    prior_input["targets"] = [
        {"kind": "requirement", "requirement_ref": synthetic_requirement_ref("req-enum")}
    ]
    prior_input["item_bindings"] = [
        {
            "kind": "proposed",
            "requirement_ref": synthetic_requirement_ref("req-enum"),
            "missing_information_id": "missing-req-boolean",
        }
    ]
    prior = evaluate_sop(
        "prior",
        EvaluationInput.model_validate(prior_input),
        saved_state=state,
        source_reader=source,
    )
    source.history = History((prior,))
    raw = inp.model_dump(mode="json")
    raw["targets"] = [{"kind": "requirement", "requirement_ref": synthetic_requirement_ref()}]
    raw["item_bindings"] = [raw["item_bindings"][0]]
    with pytest.raises(SopEvaluationValidationError):
        evaluate_sop(
            "current",
            EvaluationInput.model_validate(raw),
            saved_state=state,
            source_reader=source,
        )


def test_historical_requirement_keeps_its_stable_id() -> None:
    source, state, inp = setup([])
    source.history = History((missing_prior(),))
    raw = inp.model_dump(mode="json")
    raw["item_bindings"][0]["missing_information_id"] = "new-id"
    with pytest.raises(SopEvaluationValidationError):
        evaluate_sop(
            "current",
            EvaluationInput.model_validate(raw),
            saved_state=state,
            source_reader=source,
        )


def test_conflicting_history_identity_and_unrelated_item_index_reject() -> None:
    prior = missing_prior()
    source, state, inp = setup([])
    altered = json_bytes(dump_sop_evaluation(prior)).replace(
        b"missing-req-boolean", b"different-item"
    )
    source.history = History((prior, load_sop_evaluation_json(altered)))
    with pytest.raises(SopEvaluationValidationError):
        evaluate_sop("current", inp, saved_state=state, source_reader=source)
    source.history = History((prior,))
    source.history.items["different-item"] = [json_bytes(dump_sop_evaluation(prior))]
    raw = inp.model_dump(mode="json")
    raw["item_bindings"][0]["missing_information_id"] = "different-item"
    with pytest.raises(SopEvaluationValidationError):
        evaluate_sop(
            "current",
            EvaluationInput.model_validate(raw),
            saved_state=state,
            source_reader=source,
        )


def test_history_is_required_and_existing_needs_an_emitted_prior_link() -> None:
    source, state, inp = setup()
    source.history = None
    with pytest.raises(SopEvaluationValidationError):
        evaluate_sop("current", inp, saved_state=state, source_reader=source)
    source, state, prior_input = setup()
    prior = evaluate_sop("prior", prior_input, saved_state=state, source_reader=source)
    state["state_version"] = 1
    state["mandatory_missing_information"] = [
        {
            "missing_information_id": "missing-req-boolean",
            "question": "Old example text.",
            "required_by": "Old example text.",
            "candidate_source_or_tool_ids": [],
        }
    ]
    source.history = History((prior,))
    with pytest.raises(SopEvaluationValidationError):
        evaluate_sop(
            "current",
            existing_input(prior_input, prior, state),
            saved_state=state,
            source_reader=source,
        )


def test_inconsistent_historical_bijection_and_unrelated_requirement_index_reject() -> None:
    prior = missing_prior()
    source, state, inp = setup([])
    raw = (
        json_bytes(dump_sop_evaluation(prior))
        .replace(b'"prior"', b'"prior-other"')
        .replace(b"missing-req-boolean", b"different-item")
    )
    source.history = History((prior, load_sop_evaluation_json(raw)))
    with pytest.raises(SopEvaluationValidationError) as rejected:
        evaluate_sop("current", inp, saved_state=state, source_reader=source)
    assert rejected.value.violations[0].code == INVALID_MISSING_ITEM_LINK
    source.history = History()
    other = inp.model_dump(mode="json")
    other["targets"][0]["step_ref"]["step_id"] = "step-b"
    other["item_bindings"] = []
    unrelated = evaluate_sop(
        "unrelated",
        EvaluationInput.model_validate(other),
        saved_state=state,
        source_reader=source,
    )
    source.history.requirements[inp.item_bindings[0].requirement_ref] = [
        json_bytes(dump_sop_evaluation(unrelated))
    ]
    with pytest.raises(SopEvaluationValidationError) as rejected:
        evaluate_sop("current", inp, saved_state=state, source_reader=source)
    assert rejected.value.violations[0].code == UNTRUSTED_SOURCE_CONTEXT


def test_history_provider_failure_is_not_an_implicit_empty_history() -> None:
    from incident_platform.sop.definition_model import RequirementRef

    source, state, inp = setup([])

    class BrokenHistory(History):
        def for_requirement(self, reference: RequirementRef) -> tuple[bytes, ...]:
            raise TimeoutError("saved history unavailable")

    source.history = BrokenHistory()
    with pytest.raises(TimeoutError, match="saved history unavailable"):
        evaluate_sop("current", inp, saved_state=state, source_reader=source)


@pytest.mark.parametrize("size", [8, 16])
@pytest.mark.parametrize("mismatch", [None, "digest", "identity"])
def test_full_prior_hash_is_cached_across_existing_bindings(
    size: int, mismatch: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    from incident_platform.contracts.artifact_references import ArtifactHash
    from incident_platform.sop import item_links as item_linkage

    sop = definition()
    step = sop["steps"][0]
    template = step["requirements"][0]
    step["requirements"] = [
        {**copy.deepcopy(template), "requirement_id": f"requirement-{i}"} for i in range(size)
    ]
    step["applicability"] = {"op": "literal", "value": True}
    step["transitions"] = []
    source, state, inp = setup([], sop=sop)
    prior = evaluate_sop("prior", inp, saved_state=state, source_reader=source)
    reference = prior_ref(prior)
    state["state_version"] = 1
    state["mandatory_missing_information"] = [
        {
            "missing_information_id": p.missing_information_id,
            "question": p.question,
            "required_by": p.required_by,
            "candidate_source_or_tool_ids": list(p.candidate_source_or_tool_ids),
        }
        for p in prior.missing_item_proposals
    ]
    source.history = History((prior,))
    raw = inp.model_dump(mode="json")
    raw["state"] = bind_incident_state(state).model_dump()
    for binding in raw["item_bindings"]:
        binding.update({"kind": "existing", "prior_evaluation": copy.deepcopy(reference)})
    if mismatch == "digest":
        raw["item_bindings"][-1]["prior_evaluation"]["artifact_hash"]["value"] = "0" * 64
    elif mismatch == "identity":
        raw["item_bindings"][-1]["prior_evaluation"]["evaluation_id"] = "different-prior"
        source.history.evaluations["different-prior"] = source.history.evaluations["prior"]
    parsed = EvaluationInput.model_validate(raw)
    original = item_linkage.hash_sop_evaluation
    calls = 0

    def counted(artifact: SopEvaluation) -> ArtifactHash:
        nonlocal calls
        calls += 1
        return original(artifact)

    monkeypatch.setattr(item_linkage, "hash_sop_evaluation", counted)
    if mismatch is None:
        result = evaluate_sop("current", parsed, saved_state=state, source_reader=source)
        assert len(result.missing_item_links) == size
    else:
        with pytest.raises(SopEvaluationValidationError) as rejected:
            evaluate_sop("current", parsed, saved_state=state, source_reader=source)
        assert rejected.value.violations[0].code == "INPUT_IDENTITY_MISMATCH"
    assert calls == 1


@pytest.mark.parametrize("existing", [False, True])
def test_saved_current_candidate_can_be_recomputed_without_filtering_history(existing: bool) -> None:
    if existing:
        source, state, inp, prior = case()
        previous = (prior,)
    else:
        source, state, inp = setup([])
        previous = ()
    candidate = evaluate_sop("saved-current", inp, saved_state=state, source_reader=source)
    source.history = History((*previous, candidate))
    recomputed = recompute_sop_evaluation(candidate, saved_state=state, source_reader=source)
    assert dump_sop_evaluation(recomputed) == dump_sop_evaluation(candidate)


def test_saved_current_id_cannot_be_reused_for_changed_content() -> None:
    source, state, inp = setup([])
    candidate = evaluate_sop("saved-current", inp, saved_state=state, source_reader=source)
    document = dump_sop_evaluation(candidate)
    document["requirement_results"][0]["binding"]["reason"] = "Different saved explanation."
    saved = load_sop_evaluation_json(json_bytes(document))
    source.history = History((saved,))
    with pytest.raises(SopEvaluationValidationError) as rejected:
        recompute_sop_evaluation(candidate, saved_state=state, source_reader=source)
    assert rejected.value.violations[0].code == "INPUT_IDENTITY_MISMATCH"
