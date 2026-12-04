"""Check how one accepted change updates the state."""

from pathlib import Path
from typing import Any  # Tests include invalid JSON values.

import pytest
from incident_state_test_data import (
    CAMERA,
    GUARD,
    GUARD_CLEAR,
    GUARD_CONFLICT,
    HEAT,
    OPERATOR,
    REINSPECTION,
    SMOKE,
    Doc,
    add_evidence,
    assess,
    delta,
    delta_doc,
    fire_history,
    initial_state,
    ref,
)

from incident_platform.contracts.procedure_applicability import SOP_APPLIES, SOP_DOES_NOT_APPLY
from incident_platform.contracts.procedure_check_codes import (
    INVALID_RECORD_NOT_IN_CONFLICT,
    NON_ADJACENT_STATE_VERSIONS,
)
from incident_platform.state import (
    IncidentState,
    IncidentStateValidationError,
    StateDeltaValidationError,
    StateTransitionError,
    StateVersionConflictError,
    apply_state_delta,
    hash_incident_state,
    parse_state_delta,
)
from incident_platform.state.model import PLAN_SUPPORTED
from incident_platform.state.transition import OPEN_INCIDENT_CHANGE_RULE

TEST_DATA_DIR = Path(__file__).parents[1] / "test_data" / "state_delta" / "fire_with_conflicting_reports"
EXAMPLE_SOP = {"sop_id": "example-sop", "step_set": "sample-procedure", "step_id": "step-1"}
EXAMPLE_DT = {"map_id": "example-dt", "map_revision": "sample-building-map"}


def state_at(version: int) -> IncidentState:
    state = initial_state()
    for proposed in fire_history()[:version]:
        state = apply_state_delta(state, proposed)
    return state


Found = list[tuple[str, tuple[Any, ...]]]


def codes(error: StateTransitionError | StateDeltaValidationError) -> Found:
    return [(v.code, v.loc) for v in error.violations]


def transition_error(
    state: IncidentState, changes: list[Doc], **kwargs: Any
) -> StateTransitionError:
    with pytest.raises(StateTransitionError) as raised:
        apply_state_delta(state, delta(state.state_version, changes, **kwargs))
    return raised.value


# --- #19: application and versions ------------------------------------------------


def test_test_data_uses_the_engine_change_rule() -> None:
    assert OPEN_INCIDENT_CHANGE_RULE == "update_open_incident"


def test_same_change_gives_same_state_and_increases_version_once() -> None:
    state = initial_state()
    proposed = fire_history()[0]

    first = apply_state_delta(state, proposed)
    second = apply_state_delta(state, proposed)

    assert first.state_version == state.state_version + 1 == 1
    assert first == second
    assert hash_incident_state(first) == hash_incident_state(second)
    assert state.state_version == 0 and state.evidence_refs == ()  # input untouched


@pytest.mark.parametrize(
    ("from_version", "code"), [(0, "STALE_STATE_VERSION"), (5, "FUTURE_STATE_VERSION")]
)
def test_version_mismatch_is_a_conflict_result(from_version: int, code: str) -> None:
    state = state_at(2)

    with pytest.raises(StateVersionConflictError) as raised:
        apply_state_delta(state, delta(from_version, add_evidence(GUARD_CLEAR)))

    assert codes(raised.value) == [(code, ("from_state_version",))]
    assert raised.value.current_state_version == 2
    assert raised.value.to_dict()["current_state_version"] == 2


def test_a_delta_for_another_run_incident_or_rule_set_is_rejected() -> None:
    error = transition_error(
        initial_state(),
        [{"op": "increment_routing_counter", "counter": "retrieval"}],
        run_id="run-other",
        incident_id="inc-other",
        change_rule="unknown_change_rule",
        references={"evidence_refs": [], "sop_refs": [], "digital_twin_refs": []},
    )

    assert codes(error) == [
        ("RUN_ID_MISMATCH", ("run_id",)),
        ("INCIDENT_ID_MISMATCH", ("incident_id",)),
        ("UNSUPPORTED_TRANSITION_RULES", ("change_rule",)),
    ]


def test_an_unvalidated_delta_is_rejected_before_any_change() -> None:
    bypass = fire_history()[0].model_copy(update={"to_state_version": 9})

    with pytest.raises(StateDeltaValidationError):
        apply_state_delta(initial_state(), bypass)


def test_an_unvalidated_state_is_rejected_before_any_change() -> None:
    bypass = initial_state().model_copy(update={"state_version": -1})

    with pytest.raises(IncidentStateValidationError):
        apply_state_delta(bypass, delta(0, add_evidence(SMOKE)))


INVALID_CHANGE_CASES: list[tuple[str, int, list[Doc], str, tuple[Any, ...]]] = [
    ("duplicate-evidence", 1, add_evidence(SMOKE), "DUPLICATE_EVIDENCE_REFERENCE",
     ("changes", 0, "evidence_ref")),
    ("duplicate-hypothesis", 0, [{"op": "add_hypothesis", "hypothesis": {
        "hypothesis_id": "hyp-fire-room-201", "statement": "Again.", "assessment": "unknown",
        "evidence_refs": []}}], "DUPLICATE_HYPOTHESIS",
     ("changes", 0, "hypothesis", "hypothesis_id")),
    ("unknown-hypothesis", 1, [{**assess("supported", SMOKE), "hypothesis_id": "hyp-x"}],
     "UNKNOWN_HYPOTHESIS", ("changes", 0, "hypothesis_id")),
    ("supported-without-evidence", 1, [assess("supported")], "MISSING_ASSESSMENT_EVIDENCE",
     ("changes", 0, "evidence_refs")),
    ("duplicate-conflict", 3, [{"op": "add_conflict", "conflict": {
        **GUARD_CONFLICT, "propositions": ["Replacement claim A.", "Replacement claim B."],
        "evidence_refs": [ref(SMOKE)]}}],
     "DUPLICATE_CONFLICT", ("changes", 0, "conflict", "conflict_id")),
    ("unknown-conflict", 3, [{
        "op": "resolve_conflict", "conflict_id": "conflict-x",
        "resolution_basis": {"kind": "evidence", "evidence_ref": ref(GUARD)}}],
     "UNKNOWN_CONFLICT", ("changes", 0, "conflict_id")),
    ("duplicate-missing", 3,
     [{"op": "add_missing_information", "missing_information": REINSPECTION}],
     "DUPLICATE_MISSING_INFORMATION",
     ("changes", 0, "missing_information", "missing_information_id")),
    ("unknown-missing", 3, [{"op": "resolve_missing_information", "missing_information_id": "x",
                             "resolution_basis": {"kind": "evidence", "evidence_ref": ref(GUARD)}}],
     "UNKNOWN_MISSING_INFORMATION", ("changes", 0, "missing_information_id")),
    ("undeclared-evidence", 0, [assess("supported", SMOKE)], "UNDECLARED_EVIDENCE_REFERENCE",
     ("resulting_state", "hypotheses", 0, "evidence_refs", 0)),
    ("conflict-basis-not-in-state", 3, [{
        "op": "resolve_conflict", "conflict_id": "conflict-guard-reports",
        "resolution_basis": {"kind": "evidence", "evidence_ref": ref("ev-unknown")}}],
     "UNDECLARED_EVIDENCE_REFERENCE",
     ("resulting_state", "conflicts", 0, "resolution_basis", "evidence_ref")),
    ("missing-basis-not-in-state", 3, [{
        "op": "resolve_missing_information", "missing_information_id": "missing-reinspection",
        "resolution_basis": {"kind": "sop", **EXAMPLE_SOP}}],
     "UNRESOLVED_RESOLUTION_BASIS", ("changes", 0, "resolution_basis")),
]


@pytest.mark.parametrize(
    ("version", "changes", "code", "loc"),
    [case[1:] for case in INVALID_CHANGE_CASES],
    ids=[case[0] for case in INVALID_CHANGE_CASES],
)
def test_invalid_changes_are_rejected_at_their_path(
    version: int, changes: list[Doc], code: str, loc: tuple[Any, ...]
) -> None:
    state = state_at(version)
    before = hash_incident_state(state)
    original_conflicts = state.conflicts

    error = transition_error(state, changes)

    assert (code, loc) in codes(error)
    assert state.conflicts == original_conflicts
    assert hash_incident_state(state) == before


def test_a_delta_applies_entirely_or_not_at_all() -> None:
    state = state_at(1)
    before = hash_incident_state(state)

    error = transition_error(state, [*add_evidence(CAMERA), *add_evidence(SMOKE)])

    assert codes(error) == [("DUPLICATE_EVIDENCE_REFERENCE", ("changes", 1, "evidence_ref"))]
    assert hash_incident_state(state) == before
    assert CAMERA not in {r.evidence_id for r in state.evidence_refs}


def test_every_failing_change_is_reported() -> None:
    error = transition_error(
        state_at(1), [*add_evidence(SMOKE), {**assess("supported", SMOKE), "hypothesis_id": "x"}]
    )

    assert [code for code, _ in codes(error)] == [
        "DUPLICATE_EVIDENCE_REFERENCE",
        "UNKNOWN_HYPOTHESIS",
    ]


def test_a_resolved_conflict_cannot_be_resolved_again() -> None:
    error = transition_error(
        state_at(5),
        [{"op": "resolve_conflict", "conflict_id": "conflict-guard-reports",
          "resolution_basis": {"kind": "evidence", "evidence_ref": ref(GUARD)}}],
    )

    assert codes(error) == [("CONFLICT_ALREADY_RESOLVED", ("changes", 0, "conflict_id"))]


def test_conflict_and_missing_resolutions_keep_their_basis() -> None:
    state = state_at(5)

    (conflict,) = state.conflicts
    assert conflict.status == "resolved"
    assert conflict.resolution_basis is not None
    assert conflict.resolution_basis.kind == "operator"
    assert state.mandatory_missing_information == ()
    resolving = fire_history()[4]
    assert resolving.actor.kind == "operator"
    assert [c.op for c in resolving.changes][:2] == [
        "resolve_conflict",
        "resolve_missing_information",
    ]


def test_missing_information_can_be_resolved_by_delivered_evidence() -> None:
    state = state_at(3)

    resolved = apply_state_delta(
        state,
        delta(
            3,
            [{"op": "resolve_missing_information", "missing_information_id": "missing-reinspection",
              "resolution_basis": {"kind": "evidence", "evidence_ref": ref(GUARD)}}],
        ),
    )

    assert resolved.mandatory_missing_information == ()


def test_sop_and_digital_twin_context_are_upserted_by_identity() -> None:
    state = initial_state()
    context = {**EXAMPLE_DT, "entity_ids": ["room-201"], "relation_ids": [],
               "resolution_status": "unresolved"}
    first = apply_state_delta(
        state,
        delta(0, [
            {"op": "set_sop_applicability", "sop_applicability": {
                **EXAMPLE_SOP, "applicability": "unknown", "reason": "Not evaluated yet."}},
            {"op": "set_digital_twin_context", "digital_twin_context": context},
        ]),
    )
    second = apply_state_delta(
        first,
        delta(1, [
            {"op": "set_sop_applicability", "sop_applicability": {
                **EXAMPLE_SOP, "applicability": SOP_APPLIES, "reason": "Smoke confirmed."}},
            {"op": "set_digital_twin_context",
             "digital_twin_context": {**context, "resolution_status": "resolved"}},
        ], references={"evidence_refs": [], "sop_refs": [EXAMPLE_SOP],
                       "digital_twin_refs": [{**EXAMPLE_DT, "entity_ids": ["room-201"],
                                              "relation_ids": []}]}),
    )

    assert [s.applicability for s in second.sop_applicability] == ["applicable"]
    assert [d.resolution_status for d in second.digital_twin_context_refs] == ["resolved"]


def test_an_ambiguous_digital_twin_context_is_not_upserted() -> None:
    contexts = [
        {**EXAMPLE_DT, "entity_ids": [e], "relation_ids": [], "resolution_status": "resolved"}
        for e in ("room-201", "room-202")
    ]
    state = IncidentState.model_validate(
        {**initial_state().model_dump(), "digital_twin_context_refs": contexts}
    )

    error = transition_error(
        state, [{"op": "set_digital_twin_context", "digital_twin_context": contexts[0]}]
    )

    assert codes(error) == [
        ("AMBIGUOUS_DIGITAL_TWIN_CONTEXT", ("changes", 0, "digital_twin_context"))
    ]


def test_delta_references_must_resolve_in_the_resulting_state() -> None:
    error = transition_error(
        initial_state(),
        add_evidence(SMOKE),
        references={
            "evidence_refs": [ref(HEAT)],
            "sop_refs": [EXAMPLE_SOP],
            "digital_twin_refs": [{**EXAMPLE_DT, "entity_ids": ["room-201"], "relation_ids": []}],
        },
    )

    assert codes(error) == [
        ("UNRESOLVED_DELTA_REFERENCE", ("references", "evidence_refs", 0)),
        ("UNRESOLVED_DELTA_REFERENCE", ("references", "sop_refs", 0)),
        ("UNRESOLVED_DELTA_REFERENCE", ("references", "digital_twin_refs", 0)),
    ]


@pytest.mark.parametrize(
    "basis",
    [
        {"kind": "evidence", "evidence_ref": ref("ev-unknown")},
        {"kind": "digital_twin", **EXAMPLE_DT, "entity_id": "room-201"},
    ],
    ids=["evidence", "digital-twin"],
)
def test_missing_information_bases_must_resolve(basis: Doc) -> None:
    error = transition_error(
        state_at(3),
        [{"op": "resolve_missing_information", "missing_information_id": "missing-reinspection",
          "resolution_basis": basis}],
    )

    assert codes(error) == [("UNRESOLVED_RESOLUTION_BASIS", ("changes", 0, "resolution_basis"))]


def test_missing_information_basis_resolves_against_state_context() -> None:
    context = {**EXAMPLE_DT, "entity_ids": ["room-201"], "relation_ids": [],
               "resolution_status": "resolved"}
    sop = {**EXAMPLE_SOP, "applicability": SOP_APPLIES, "reason": "Confirmed."}
    state = apply_state_delta(
        state_at(3),
        delta(3, [
            {"op": "set_sop_applicability", "sop_applicability": sop},
            {"op": "set_digital_twin_context", "digital_twin_context": context},
            {"op": "add_missing_information",
             "missing_information": {**REINSPECTION, "missing_information_id": "missing-2"}},
        ]),
    )

    resolved = apply_state_delta(
        state,
        delta(4, [
            {"op": "resolve_missing_information", "missing_information_id": "missing-reinspection",
             "resolution_basis": {"kind": "sop", **EXAMPLE_SOP}},
            {"op": "resolve_missing_information", "missing_information_id": "missing-2",
             "resolution_basis": {"kind": "digital_twin", **EXAMPLE_DT, "entity_id": "room-201"}},
        ]),
    )

    assert resolved.mandatory_missing_information == ()


def test_operator_resolution_needs_an_operator_actor() -> None:
    resolved = apply_state_delta(
        state_at(3),
        delta(3, [{"op": "resolve_conflict", "conflict_id": "conflict-guard-reports",
                   "resolution_basis": {"kind": "operator", "decision_id": "decision-1"}}],
              actor=OPERATOR),
    )

    assert resolved.conflicts[0].status == "resolved"


def test_plan_recommendation_and_counters_change_only_through_deltas() -> None:
    state = state_at(6)

    assert [step.plan_step_id for step in state.current_plan] == ["step-evacuate"]
    assert state.recommendation_verification is not None
    assert state.recommendation_verification.verification_status == PLAN_SUPPORTED
    assert (state.routing_metadata.retrieval_count, state.routing_metadata.replan_count) == (1, 0)
    replanned = apply_state_delta(
        state,
        delta(6, [{"op": "replace_current_plan", "current_plan": []},
                  {"op": "increment_routing_counter", "counter": "replan"}]),
    )
    assert replanned.current_plan == ()
    assert replanned.routing_metadata.replan_count == 1
    assert replanned.recommendation_verification == state.recommendation_verification


def test_a_counter_beyond_the_safe_range_is_reported() -> None:
    document = initial_state().model_dump()
    document["state_version"] = 1
    document["routing_metadata"]["retrieval_count"] = 2**53 - 1
    state = IncidentState.model_validate(document)

    error = transition_error(state, [{"op": "increment_routing_counter", "counter": "retrieval"}])

    assert codes(error) == [
        ("less_than_equal", ("resulting_state", "routing_metadata", "retrieval_count"))
    ]


def test_a_change_that_breaks_a_component_rule_is_an_invalid_delta() -> None:
    document = delta_doc(1, [{"op": "set_recommendation", "recommendation_verification": {
        "recommendation_id": "rec-x", "summary": "Act.", "verification_status": PLAN_SUPPORTED,
        "evidence_refs": []}}])

    with pytest.raises(StateDeltaValidationError) as raised:
        parse_state_delta(document)

    assert [v.code for v in raised.value.violations] == ["MISSING_VERIFICATION_EVIDENCE"]


def test_conflict_evidence_must_be_registered_before_the_conflict() -> None:
    error = transition_error(state_at(2), [{"op": "add_conflict", "conflict": GUARD_CONFLICT}])

    assert codes(error) == [
        ("UNDECLARED_EVIDENCE_REFERENCE", ("resulting_state", "conflicts", 0, "evidence_refs", 1))
    ]


def test_a_new_hypothesis_can_be_added_with_its_evidence() -> None:
    added = apply_state_delta(
        state_at(2),
        delta(2, [{"op": "add_hypothesis", "hypothesis": {
            "hypothesis_id": "hyp-false-alarm",
            "statement": "The alarm in room 201 is false.",
            "assessment": "contradicted",
            "evidence_refs": [ref(CAMERA)],
        }}]),
    )

    assert [h.hypothesis_id for h in added.hypotheses] == ["hyp-fire-room-201", "hyp-false-alarm"]
    assert added.hypotheses[1].assessment == "contradicted"


# --- resolution bases  -----------------------------------

RESOLVE_GUARD_CONFLICT = {"op": "resolve_conflict", "conflict_id": "conflict-guard-reports"}


@pytest.mark.parametrize(
    ("basis", "code"),
    [
        ({"kind": "evidence", "evidence_ref": ref(GUARD_CLEAR)}, "CIRCULAR_RESOLUTION_BASIS"),
        ({"kind": "duplicate_or_invalid_record", "evidence_ref": ref(SMOKE)},
         INVALID_RECORD_NOT_IN_CONFLICT),
    ],
    ids=["same-record-as-new-evidence", "invalid-record-outside-conflict"],
)
def test_a_conflict_basis_must_be_checkable(basis: Doc, code: str) -> None:
    error = transition_error(state_at(3), [{**RESOLVE_GUARD_CONFLICT, "resolution_basis": basis}])

    assert codes(error) == [(code, ("changes", 0, "resolution_basis", "evidence_ref"))]


@pytest.mark.parametrize(
    ("basis", "actor"),
    [
        ({"kind": "duplicate_or_invalid_record", "evidence_ref": ref(GUARD_CLEAR)}, None),
        ({"kind": "evidence", "evidence_ref": ref(CAMERA)}, None),
        ({"kind": "operator", "decision_id": "decision-1"}, OPERATOR),
    ],
    ids=["same-record-is-invalid", "new-evidence-outside-conflict", "operator-decision"],
)
def test_checkable_conflict_bases_resolve(basis: Doc, actor: Doc | None) -> None:
    state = state_at(3)
    original = state.conflicts[0]
    before = hash_incident_state(state)
    proposed = delta(3, [{**RESOLVE_GUARD_CONFLICT, "resolution_basis": basis}], actor=actor)

    resolved = apply_state_delta(state, proposed)

    recorded = resolved.conflicts[0]
    assert recorded.status == "resolved"
    assert recorded.conflict_id == original.conflict_id
    assert recorded.propositions == original.propositions
    assert recorded.evidence_refs == original.evidence_refs
    assert recorded.resolution_basis is not None
    assert recorded.resolution_basis.model_dump(mode="json") == basis
    assert (proposed.from_state_version, proposed.to_state_version) == (3, 4)
    assert resolved.state_version == 4
    assert state.state_version == 3 and original.status == "unresolved"
    assert original.resolution_basis is None
    assert hash_incident_state(state) == before


def test_declaring_a_record_invalid_does_not_answer_missing_information() -> None:
    error = transition_error(
        state_at(3),
        [{"op": "resolve_missing_information", "missing_information_id": "missing-reinspection",
          "resolution_basis": {"kind": "duplicate_or_invalid_record", "evidence_ref": ref(GUARD)}}],
    )

    assert codes(error) == [
        ("INVALID_MISSING_INFORMATION_BASIS", ("changes", 0, "resolution_basis", "kind"))
    ]


# --- a plan uses only permitted SOP steps  -------------------


def _plan_citing_example_step() -> Doc:
    return {"op": "replace_current_plan", "current_plan": [{
        "plan_step_id": "step-1", "description": "Follow the example step.",
        "evidence_refs": [], "sop_refs": [EXAMPLE_SOP], "digital_twin_refs": []}]}


def _applicability(value: str) -> Doc:
    return {"op": "set_sop_applicability",
            "sop_applicability": {**EXAMPLE_SOP, "applicability": value, "reason": "Evaluated."}}


@pytest.mark.parametrize("value", ["unknown", SOP_DOES_NOT_APPLY])
def test_a_plan_cannot_cite_a_step_that_is_not_applicable(value: str) -> None:
    error = transition_error(initial_state(), [_applicability(value), _plan_citing_example_step()])

    assert codes(error) == [
        ("PLAN_STEP_NOT_PERMITTED", ("resulting_state", "current_plan", 0, "sop_refs", 0))
    ]


def test_withdrawing_a_step_requires_replanning_in_the_same_delta() -> None:
    planned = apply_state_delta(
        initial_state(), delta(0, [_applicability("applicable"), _plan_citing_example_step()])
    )

    error = transition_error(planned, [_applicability(SOP_DOES_NOT_APPLY)])
    replanned = apply_state_delta(
        planned,
        delta(1, [_applicability(SOP_DOES_NOT_APPLY),
                  {"op": "replace_current_plan", "current_plan": []}]),
    )

    assert [code for code, _ in codes(error)] == ["PLAN_STEP_NOT_PERMITTED"]
    assert replanned.current_plan == ()


SOP_BASIS = {"kind": "sop", **EXAMPLE_SOP}
RESOLVE_REINSPECTION = {"op": "resolve_missing_information",
                        "missing_information_id": "missing-reinspection"}


@pytest.mark.parametrize("value", ["unknown", SOP_DOES_NOT_APPLY])
@pytest.mark.parametrize(
    "resolve", [RESOLVE_GUARD_CONFLICT, RESOLVE_REINSPECTION], ids=["conflict", "missing"]
)
def test_an_sop_step_that_is_not_applicable_cannot_resolve_uncertainty(
    resolve: Doc, value: str
) -> None:
    error = transition_error(
        state_at(3), [_applicability(value), {**resolve, "resolution_basis": SOP_BASIS}]
    )

    assert codes(error) == [("SOP_BASIS_NOT_APPLICABLE", ("changes", 1, "resolution_basis"))]


def test_a_later_reevaluation_does_not_reopen_an_sop_resolution() -> None:
    resolved = apply_state_delta(
        state_at(3),
        delta(3, [_applicability("applicable"),
                  {**RESOLVE_GUARD_CONFLICT, "resolution_basis": SOP_BASIS}]),
    )

    reevaluated = apply_state_delta(resolved, delta(4, [_applicability(SOP_DOES_NOT_APPLY)]))

    assert reevaluated.conflicts[0].status == "resolved"
    assert reevaluated.conflicts[0].resolution_basis == resolved.conflicts[0].resolution_basis


# --- only resolved Digital Twin context is a basis or plan context ----------------------

DT_BASIS = {"kind": "digital_twin", **EXAMPLE_DT, "entity_id": "room-201"}
UNSETTLED_DT_STATUSES = ["unresolved", "ambiguous", "stale"]


def _context(status: str) -> Doc:
    return {"op": "set_digital_twin_context", "digital_twin_context": {
        **EXAMPLE_DT, "entity_ids": ["room-201"], "relation_ids": [],
        "resolution_status": status}}


def _plan_citing_example_context() -> Doc:
    return {"op": "replace_current_plan", "current_plan": [{
        "plan_step_id": "step-1", "description": "Inspect room 201.", "evidence_refs": [],
        "sop_refs": [], "digital_twin_refs": [
            {**EXAMPLE_DT, "entity_ids": ["room-201"], "relation_ids": []}]}]}


@pytest.mark.parametrize("status", UNSETTLED_DT_STATUSES)
@pytest.mark.parametrize(
    "resolve", [RESOLVE_GUARD_CONFLICT, RESOLVE_REINSPECTION], ids=["conflict", "missing"]
)
def test_unsettled_digital_twin_context_cannot_resolve_uncertainty(
    resolve: Doc, status: str
) -> None:
    error = transition_error(
        state_at(3), [_context(status), {**resolve, "resolution_basis": DT_BASIS}]
    )

    assert codes(error) == [("DT_BASIS_NOT_RESOLVED", ("changes", 1, "resolution_basis"))]


@pytest.mark.parametrize("status", UNSETTLED_DT_STATUSES)
def test_a_plan_cannot_act_on_unsettled_digital_twin_context(status: str) -> None:
    error = transition_error(initial_state(), [_context(status), _plan_citing_example_context()])

    assert codes(error) == [
        ("PLAN_CONTEXT_NOT_RESOLVED",
         ("resulting_state", "current_plan", 0, "digital_twin_refs", 0))
    ]


def test_old_map_context_requires_replanning_and_keeps_resolved_items() -> None:
    planned = apply_state_delta(
        state_at(3),
        delta(3, [_context("resolved"), _plan_citing_example_context(),
                  {**RESOLVE_GUARD_CONFLICT, "resolution_basis": DT_BASIS}]),
    )

    error = transition_error(planned, [_context("stale")])
    replanned = apply_state_delta(
        planned, delta(4, [_context("stale"), {"op": "replace_current_plan", "current_plan": []}])
    )

    assert [code for code, _ in codes(error)] == ["PLAN_CONTEXT_NOT_RESOLVED"]
    assert replanned.conflicts[0].status == "resolved"


# --- scale --------------------------------------------------------------------------


def test_a_large_delta_is_applied_with_indexed_lookups() -> None:
    many = delta(0, [{"op": "add_evidence_ref", "evidence_ref": ref(f"ev-{i}")}
                     for i in range(5000)])

    applied = apply_state_delta(initial_state(), many)

    assert len(applied.evidence_refs) == 5000
    assert applied.evidence_refs[0].evidence_id == "ev-0"  # order kept as proposed


def test_the_engine_keeps_versions_adjacent_even_for_unvalidated_input() -> None:
    from incident_platform.state.transition import _transition_validated

    bypass = delta(0, add_evidence(SMOKE)).model_copy(update={"to_state_version": 9})

    with pytest.raises(StateTransitionError) as raised:
        _transition_validated(initial_state(), bypass)

    assert codes(raised.value) == [(NON_ADJACENT_STATE_VERSIONS, ("to_state_version",))]


def test_many_digital_twin_contexts_and_references_use_indexed_lookups() -> None:
    def context(i: int) -> Doc:
        return {"map_id": f"dt-{i}", "map_revision": "sample_locations",
                "entity_ids": [f"e-{i}"], "relation_ids": [], "resolution_status": "resolved"}

    many = apply_state_delta(
        initial_state(),
        delta(0, [{"op": "set_digital_twin_context", "digital_twin_context": context(i)}
                  for i in range(2000)]),
    )
    cited = apply_state_delta(
        many,
        delta(1, [{"op": "increment_routing_counter", "counter": "retrieval"}], references={
            "evidence_refs": [], "sop_refs": [],
            "digital_twin_refs": [{"map_id": f"dt-{i}", "map_revision": "sample_locations",
                                   "entity_ids": [f"e-{i}"], "relation_ids": []}
                                  for i in range(2000)]}),
    )

    assert len(cited.digital_twin_context_refs) == 2000


def test_transition_rejects_an_invalid_version_zero_root_before_applying_changes() -> None:
    root = initial_state().model_copy(update={
        "routing_metadata": initial_state().routing_metadata.model_copy(
            update={"retrieval_count": 1})})

    with pytest.raises(IncidentStateValidationError) as raised:
        apply_state_delta(root, delta(0, add_evidence(SMOKE)))

    assert [violation.code for violation in raised.value.violations] == [
        "NONZERO_INITIAL_ROUTING_COUNTER"]
    assert root.state_version == 0 and root.evidence_refs == ()
