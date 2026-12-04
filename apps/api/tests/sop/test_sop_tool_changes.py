"""Check that source findings follow the rules for changing an incident state."""

import pytest
from incident_state_test_data import delta
from sop_evaluation_test_setup import evidence, setup
from test_sop_state_integration import with_answer

from incident_platform.sop.evaluator import evaluate_sop
from incident_platform.sop.state_updates import (
    apply_sop_applicability_delta,
    apply_sop_missing_information_delta,
)
from incident_platform.sop.tool_changes import sop_changes
from incident_platform.state.delta import dump_state_delta
from incident_platform.state.loader import parse_incident_state


@pytest.mark.parametrize("known", [False, True])
@pytest.mark.parametrize("missing", [False, True])
def test_generated_source_changes_are_not_a_new_acceptance_engine(known: bool, missing: bool) -> None:
    sources, document, inp = setup([evidence({"samples": [{"flag": True} if known else {}]})])
    state = parse_incident_state(document)
    evaluation = evaluate_sop("current_procedure_check", inp, saved_state=state, source_reader=sources)
    changes = sop_changes(state, evaluation, missing=missing)
    if known and missing:
        assert changes == ()
        return
    command = delta(0, [change.model_dump(mode="json") for change in changes])
    if missing:
        accepted = apply_sop_missing_information_delta(state, command, evaluation, source_reader=sources)
        assert accepted.state.mandatory_missing_information
    else:
        accepted = apply_sop_applicability_delta(state, command, evaluation, source_reader=sources)
        assert accepted.state.sop_applicability
    assert dump_state_delta(accepted.delta) == dump_state_delta(command)


@pytest.mark.parametrize("answer", [True, False])
def test_known_source_answer_can_explicitly_resolve_but_never_infer_operator_grants(answer: bool) -> None:
    sources, _initial, _opened, _incoming, state, _input, evaluation = with_answer(answer)
    changes = sop_changes(state, evaluation, missing=True)
    assert len(changes) == 1 and changes[0].op == "resolve_missing_information"
    assert changes[0].resolution_basis.kind == "evidence"
    command = delta(state.state_version, [c.model_dump(mode="json") for c in changes])
    accepted = apply_sop_missing_information_delta(state, command, evaluation, source_reader=sources)
    assert accepted.state.mandatory_missing_information == ()
