"""STATE-02C (#20): deterministic IncidentState replay from an initial state and deltas."""

import json
from pathlib import Path
from random import Random
from typing import Any  # JSON fixtures intentionally include malformed boundary inputs.

import pytest
from state_fixtures import (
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
    fire_history,
    initial_state,
    ref,
)

from incident_platform.state import (
    IncidentState,
    IncidentStateValidationError,
    StateDelta,
    StateReplayError,
    apply_state_delta,
    canonical_incident_state_bytes,
    dump_incident_state,
    hash_incident_state,
    load_incident_state_json,
    load_state_delta_json,
    replay_state_deltas,
)

FIXTURES = Path(__file__).parent / "fixtures" / "state_delta" / "fire-conflicting"
# Golden identity of the committed history's final state (plan04-jcs-rfc8785-v1).
FINAL_STATE_HASH = "c24ca35c166932fde5d3164b82a097312f45c2fe67159dd75ef39b4bbeb36724"


def problems(error: StateReplayError) -> list[tuple[str, tuple[Any, ...]]]:
    return [(v.code, v.loc) for v in error.violations]


def replay_error(
    deltas: list[StateDelta], initial: IncidentState | None = None
) -> StateReplayError:
    with pytest.raises(StateReplayError) as raised:
        replay_state_deltas(initial or initial_state(), deltas)
    assert raised.value.to_dict()["violations"]
    return raised.value


# --- normal replay ------------------------------------------------------------------


def test_replaying_the_committed_wire_history_reproduces_the_golden_state() -> None:
    initial = load_incident_state_json((FIXTURES / "initial-state.json").read_bytes())
    deltas = [load_state_delta_json(p.read_bytes()) for p in sorted(FIXTURES.glob("delta-*.json"))]

    result = replay_state_deltas(initial, deltas, expected_state_hash=FINAL_STATE_HASH)

    assert (result.applied_deltas, result.state.state_version) == (6, 6)
    assert result.state_hash.value == FINAL_STATE_HASH
    assert result.state_hash.canonicalization_id == "plan04-jcs-rfc8785-v1"
    golden = (FIXTURES / "final-state.canonical.json").read_bytes()
    assert canonical_incident_state_bytes(result.state) == golden


def test_replay_is_deterministic_and_equals_stepwise_application() -> None:
    first = replay_state_deltas(initial_state(), fire_history())
    second = replay_state_deltas(initial_state(), fire_history())

    stepwise = initial_state()
    for proposed in fire_history():
        stepwise = apply_state_delta(stepwise, proposed)

    assert first.state_hash == second.state_hash == hash_incident_state(stepwise)
    assert dump_incident_state(first.state) == dump_incident_state(stepwise)


def test_replay_from_a_trusted_snapshot_equals_full_replay() -> None:
    history = fire_history()
    snapshot = replay_state_deltas(initial_state(), history[:3]).state

    from_snapshot = replay_state_deltas(snapshot, history[3:])

    assert snapshot.state_version == 3
    assert from_snapshot.state_hash.value == FINAL_STATE_HASH
    assert from_snapshot.applied_deltas == 3


def test_an_empty_history_returns_the_initial_state() -> None:
    result = replay_state_deltas(initial_state(), [])

    assert result.state == initial_state()
    assert result.applied_deltas == 0


# --- the replay root is held to what a transition guarantees (review of #82/#90) ----

SNAPSHOT_SOP = {"sop_id": "fire-sop", "sop_data_version": "fire-sop-r1", "step_id": "evacuate"}


def _root(version: int, edit: Any) -> IncidentState:
    """A state at `version` from the committed history, edited as a loaded root."""
    base = replay_state_deltas(initial_state(), fire_history()[:version]).state
    document = dump_incident_state(base)
    edit(document)
    return load_incident_state_json(json.dumps(document).encode())


def _resolved_by_operator(document: dict[str, Any]) -> None:
    document["conflicts"] = [{**GUARD_CONFLICT, "status": "resolved",
                              "resolution_basis": {"kind": "operator", "decision_id": "d-1"}}]


def _plan_on_withdrawn_step(document: dict[str, Any]) -> None:
    document["sop_applicability"] = [
        {**SNAPSHOT_SOP, "applicability": "not_applicable", "reason": "No smoke on 2F."}]
    document["current_plan"] = [{
        "plan_step_id": "step-1", "description": "Evacuate.", "evidence_refs": [],
        "sop_refs": [SNAPSHOT_SOP], "digital_twin_refs": []}]


def _circular_resolution(document: dict[str, Any]) -> None:
    conflict = document["conflicts"][0]
    conflict.update(status="resolved", resolution_basis={
        "kind": "evidence", "evidence_ref": conflict["evidence_refs"][0]})


def test_a_version_zero_root_cannot_contain_a_resolution_even_without_deltas() -> None:
    document = dump_incident_state(initial_state())
    document["evidence_refs"] = [ref(GUARD), ref(GUARD_CLEAR)]
    _resolved_by_operator(document)
    # Deliberately bypass the artifact reader, which already checks initial roots.
    root = IncidentState.model_validate(document)

    error = replay_error([], root)

    assert problems(error) == [
        ("INVALID_INITIAL_CONFLICT_STATUS", ("initial", "conflicts", 0, "status"))
    ]


@pytest.mark.parametrize(
    ("edit", "expected"),
    [
        (_plan_on_withdrawn_step,
         ("PLAN_STEP_NOT_PERMITTED", ("current_plan", 0, "sop_refs", 0))),
        (_circular_resolution,
         ("CIRCULAR_RESOLUTION_BASIS",
          ("conflicts", 0, "resolution_basis", "evidence_ref"))),
    ],
    ids=["plan-on-withdrawn-step", "circular-resolution"],
)
def test_snapshot_and_replay_use_the_same_shared_state_invariants(
    edit: Any, expected: tuple[str, tuple[Any, ...]]
) -> None:
    base = replay_state_deltas(initial_state(), fire_history()[:3]).state
    document = dump_incident_state(base)
    edit(document)

    with pytest.raises(IncidentStateValidationError) as loaded:
        load_incident_state_json(json.dumps(document).encode())
    # Unsafe construction must not evade the same shared model at replay ingress.
    bypass = IncidentState.model_construct(**document)
    with pytest.raises(IncidentStateValidationError) as replayed:
        replay_state_deltas(bypass, [])

    assert expected in [(v.code, v.loc) for v in loaded.value.violations]
    assert expected in [(v.code, v.loc) for v in replayed.value.violations]


def test_initial_only_problems_do_not_hide_invalid_history_diagnostics() -> None:
    root = initial_state().model_copy(update={
        "routing_metadata": initial_state().routing_metadata.model_copy(
            update={"retrieval_count": 1})})
    history = fire_history()
    history[1] = history[1].model_copy(update={"cause": " "})

    found = problems(replay_error(history, root))

    assert ("NONZERO_INITIAL_ROUTING_COUNTER", ("initial", "routing_metadata")) in found
    assert ("BLANK_TEXT", ("deltas", 1, "cause")) in found


def test_a_snapshot_keeps_a_resolution_whose_sop_step_was_later_withdrawn() -> None:
    # Resolution-time rules held when the delta was accepted; only the delta log can
    # show it, so a snapshot is not re-judged by them (persistence vouches for it).
    def edit(document: dict[str, Any]) -> None:
        document["sop_applicability"] = [
            {**SNAPSHOT_SOP, "applicability": "not_applicable", "reason": "Re-evaluated."}]
        document["conflicts"][0].update(
            status="resolved", resolution_basis={"kind": "sop", **SNAPSHOT_SOP})

    result = replay_state_deltas(_root(3, edit), [])

    assert result.state.conflicts[0].status == "resolved"


def test_set_order_in_the_history_does_not_change_the_state_identity() -> None:
    def history(order: tuple[str, ...]) -> list[StateDelta]:
        return [
            delta(0, add_evidence(*order)),
            delta(1, [assess("supported", *reversed(order))]),
        ]

    forward = replay_state_deltas(initial_state(), history((SMOKE, HEAT, CAMERA)))
    backward = replay_state_deltas(initial_state(), history((CAMERA, HEAT, SMOKE)))

    assert forward.state_hash == backward.state_hash
    assert forward.state.evidence_refs != backward.state.evidence_refs  # order kept as written


def test_a_different_history_has_a_different_identity() -> None:
    changed = fire_history()
    changed[3] = delta(3, [{"op": "increment_routing_counter", "counter": "replan"}])

    result = replay_state_deltas(initial_state(), changed)

    assert result.state_hash.value != FINAL_STATE_HASH


# --- conflict and missing-information cases ---------------------------------------


def test_replay_preserves_conflicts_and_missing_information_with_their_references() -> None:
    at_conflict = replay_state_deltas(initial_state(), fire_history()[:3]).state

    (conflict,) = at_conflict.conflicts
    assert conflict.status == "unresolved"
    assert {r.evidence_id for r in conflict.evidence_refs} == {GUARD, GUARD_CLEAR}
    (missing,) = at_conflict.mandatory_missing_information
    assert missing.missing_information_id == "missing-reinspection"
    assert at_conflict.hypotheses[0].assessment == "unknown"


def test_replay_preserves_resolutions_and_their_basis() -> None:
    final = replay_state_deltas(initial_state(), fire_history()).state

    (conflict,) = final.conflicts
    assert conflict.status == "resolved"
    assert conflict.resolution_basis is not None
    assert conflict.resolution_basis.kind == "operator"
    assert final.mandatory_missing_information == ()
    assert final.hypotheses[0].assessment == "supported"
    assert {r.evidence_id for r in final.evidence_refs} == {SMOKE, HEAT, CAMERA, GUARD, GUARD_CLEAR}


def test_a_history_that_resolves_without_a_valid_basis_fails_at_that_delta() -> None:
    history = fire_history()[:3]
    history.append(
        delta(3, [{"op": "resolve_conflict", "conflict_id": "conflict-guard-reports",
                   "resolution_basis": {"kind": "evidence",
                                        "evidence_ref": {"run_id": "run-fire-conflicting-1",
                                                         "evidence_id": "ev-unknown"}}}])
    )

    error = replay_error(history)

    assert problems(error) == [
        (
            "UNDECLARED_EVIDENCE_REFERENCE",
            ("deltas", 3, "resulting_state", "conflicts", 0, "resolution_basis", "evidence_ref"),
        )
    ]


# --- version errors ----------------------------------------------------------------


def test_a_missing_delta_is_a_gap() -> None:
    history = fire_history()
    del history[2]

    error = replay_error(history)

    assert ("STATE_VERSION_GAP", ("deltas",)) in problems(error)
    assert "version 2" in error.violations[0].message


def test_out_of_order_deltas_are_detected() -> None:
    history = fire_history()
    history[1], history[2] = history[2], history[1]

    # The delta from version 1 is listed after the one from version 2.
    assert problems(replay_error(history)) == [
        ("DELTA_OUT_OF_ORDER", ("deltas", 2, "from_state_version"))
    ]


def test_invalid_deltas_do_not_hide_independent_sequencing_problems() -> None:
    history = fire_history()
    invalid = history[0].model_copy(update={"to_state_version": 5})  # non-adjacent
    repeated = history[2].model_copy(update={"delta_id": history[1].delta_id})
    mixed = [invalid, repeated, history[1], *history[3:]]

    found = problems(replay_error(mixed))

    assert ("NON_ADJACENT_STATE_VERSIONS", ("deltas", 0, "to_state_version")) in [
        (code, loc[:3]) for code, loc in found
    ]
    assert ("DUPLICATE_DELTA_ID", ("deltas", 1, "delta_id")) in found
    assert ("DUPLICATE_DELTA_ID", ("deltas", 2, "delta_id")) in found
    assert ("DELTA_OUT_OF_ORDER", ("deltas", 2, "from_state_version")) in found
    # The invalid delta still states version 0, so it is no gap.
    assert "STATE_VERSION_GAP" not in [code for code, _ in found]


def test_an_invalid_delta_still_counts_for_duplicate_ids() -> None:
    history = fire_history()
    invalid = history[0].model_copy(update={"to_state_version": 5})
    same_id = history[1].model_copy(update={"delta_id": history[0].delta_id})

    found = problems(replay_error([invalid, same_id, *history[2:]]))

    assert ("DUPLICATE_DELTA_ID", ("deltas", 0, "delta_id")) in found
    assert ("DUPLICATE_DELTA_ID", ("deltas", 1, "delta_id")) in found


def test_an_invalid_delta_still_counts_for_duplicate_state_versions() -> None:
    history = fire_history()
    second_from_zero = history[0].model_copy(
        update={"delta_id": "delta-extra", "to_state_version": 5})

    found = problems(replay_error([history[0], second_from_zero, *history[1:]]))

    assert ("DUPLICATE_STATE_VERSION", ("deltas", 0, "from_state_version")) in found
    assert ("DUPLICATE_STATE_VERSION", ("deltas", 1, "from_state_version")) in found


def test_no_gap_is_claimed_when_an_invalid_delta_hides_its_version() -> None:
    history = fire_history()
    unreadable = StateDelta.model_construct(
        **{**dict(history[1]), "from_state_version": "one"})

    found = problems(replay_error([history[0], unreadable, *history[2:]]))

    assert found
    assert all(loc[:2] == ("deltas", 1) for _, loc in found)  # only the invalid delta
    assert "STATE_VERSION_GAP" not in [code for code, _ in found]


def test_a_gap_does_not_also_report_every_later_delta_as_out_of_order() -> None:
    history = fire_history()

    found = problems(replay_error([history[0], *history[2:]]))

    assert found == [("STATE_VERSION_GAP", ("deltas",))]


def test_a_repeated_delta_is_detected() -> None:
    history = fire_history()
    history.insert(2, history[1])

    found = problems(replay_error(history))

    assert ("DUPLICATE_DELTA_ID", ("deltas", 1, "delta_id")) in found
    assert ("DUPLICATE_STATE_VERSION", ("deltas", 2, "from_state_version")) in found


def test_two_deltas_from_the_same_version_are_detected() -> None:
    history = fire_history()[:2]
    history.append(delta(1, add_evidence(GUARD_CLEAR), delta_id="delta-alternative"))

    found = problems(replay_error(history))

    assert ("DUPLICATE_STATE_VERSION", ("deltas", 1, "from_state_version")) in found
    assert ("STATE_VERSION_GAP", ("deltas",)) in found


def test_a_delta_older_than_the_snapshot_is_stale() -> None:
    history = fire_history()
    snapshot = replay_state_deltas(initial_state(), history[:3]).state

    error = replay_error([history[2], *history[3:]], initial=snapshot)

    assert ("STALE_DELTA", ("deltas", 0, "from_state_version")) in problems(error)


def test_a_delta_of_another_incident_fails_with_its_position() -> None:
    history = fire_history()
    history[1] = delta(1, [{"op": "increment_routing_counter", "counter": "replan"}],
                       incident_id="inc-other")

    assert problems(replay_error(history)) == [
        ("INCIDENT_ID_MISMATCH", ("deltas", 1, "incident_id"))
    ]


def test_a_recorded_hash_that_does_not_match_fails() -> None:
    with pytest.raises(StateReplayError) as raised:
        replay_state_deltas(initial_state(), fire_history(), expected_state_hash="0" * 64)

    assert problems(raised.value) == [("REPLAY_HASH_MISMATCH", ())]


def test_every_invalid_delta_is_reported_at_its_position() -> None:
    history = fire_history()
    history[1] = history[1].model_copy(update={"to_state_version": 9})
    history[4] = history[4].model_copy(update={"cause": " "})

    assert problems(replay_error(history)) == [
        ("NON_ADJACENT_STATE_VERSIONS", ("deltas", 1, "to_state_version")),
        ("BLANK_TEXT", ("deltas", 4, "cause")),
    ]


# --- scale (NF6 is checked at acceptance; this records correctness at 500 deltas) ---


def test_five_hundred_deltas_replay_to_the_expected_state() -> None:
    history = [
        delta(version, [{"op": "increment_routing_counter", "counter": "retrieval"}],
              delta_id=f"delta-{version + 1:05d}")
        for version in range(500)
    ]

    result = replay_state_deltas(initial_state(), history)

    assert result.state.state_version == 500
    assert result.state.routing_metadata.retrieval_count == 500


# --- boundary errors -----------------------------------------------------------------


def test_an_unvalidated_initial_state_is_a_structured_error() -> None:
    bypass = initial_state().model_copy(update={"state_version": "zero"})

    with pytest.raises(IncidentStateValidationError):
        replay_state_deltas(bypass, fire_history())


@pytest.mark.parametrize(
    "value",
    [FINAL_STATE_HASH.upper(), "abc", FINAL_STATE_HASH + "0", FINAL_STATE_HASH.encode()],
    ids=["uppercase", "short", "long", "bytes"],
)
def test_a_malformed_expected_hash_is_a_caller_error(value: object) -> None:
    with pytest.raises(ValueError):
        replay_state_deltas(
            initial_state(),
            fire_history(),
            expected_state_hash=value,  # type: ignore[arg-type]  # rejected input
        )


# --- uncertainty audit derived from the delta log (research report §3.3, ν_k) --------


def test_replay_reports_when_uncertainty_appeared_and_how_it_was_resolved() -> None:
    audit = replay_state_deltas(initial_state(), fire_history()).uncertainty_audit

    conflict, missing = audit
    assert (conflict.kind, conflict.item_id) == ("conflict", "conflict-guard-reports")
    assert (missing.kind, missing.item_id) == ("missing_information", "missing-reinspection")
    for entry in audit:
        assert (entry.detected_in_version, entry.detected_at) == (3, "2026-10-22T10:02:00.000000Z")
        assert (entry.resolved_in_version, entry.resolved_at) == (5, "2026-10-22T10:04:00.000000Z")
        assert entry.resolved_by is not None and entry.resolved_by.kind == "operator"
        assert entry.resolution_basis is not None and entry.resolution_basis.kind == "operator"


def test_items_older_than_the_snapshot_have_no_detection_version() -> None:
    history = fire_history()
    snapshot = replay_state_deltas(initial_state(), history[:3]).state
    resolved_snapshot = replay_state_deltas(initial_state(), history[:5]).state

    open_items = replay_state_deltas(snapshot, history[3:]).uncertainty_audit
    closed_items = replay_state_deltas(resolved_snapshot, history[5:]).uncertainty_audit

    assert [(e.item_id, e.detected_in_version, e.resolved_in_version) for e in open_items] == [
        ("conflict-guard-reports", None, 5),
        ("missing-reinspection", None, 5),
    ]
    (conflict,) = closed_items  # resolved missing information leaves the state
    assert conflict.detected_in_version is None and conflict.resolved_in_version is None
    assert conflict.resolution_basis is not None and conflict.resolution_basis.kind == "operator"


def test_a_re_added_item_gets_its_own_audit_entry() -> None:
    history = fire_history()
    history.append(delta(6, [{"op": "add_missing_information",
                              "missing_information": REINSPECTION}]))

    audit = replay_state_deltas(initial_state(), history).uncertainty_audit

    entries = [e for e in audit if e.item_id == "missing-reinspection"]
    assert [(e.detected_in_version, e.resolved_in_version) for e in entries] == [(3, 5), (7, None)]


def test_an_item_added_and_resolved_in_one_delta_is_audited_once() -> None:
    history = fire_history()[:2]
    history.append(delta(2, [
        *add_evidence(GUARD_CLEAR),
        {"op": "add_conflict", "conflict": GUARD_CONFLICT},
        {"op": "resolve_conflict", "conflict_id": "conflict-guard-reports",
         "resolution_basis": {"kind": "duplicate_or_invalid_record",
                              "evidence_ref": {"run_id": "run-fire-conflicting-1",
                                               "evidence_id": GUARD_CLEAR}}},
    ]))

    (entry,) = replay_state_deltas(initial_state(), history).uncertainty_audit

    assert (entry.detected_in_version, entry.resolved_in_version) == (3, 3)
    assert entry.resolution_basis is not None
    assert entry.resolution_basis.kind == "duplicate_or_invalid_record"


def _random_plan(state: IncidentState, version: int, evidence: list[Doc]) -> Doc:
    sop_refs = [
        {"sop_id": item.sop_id, "sop_data_version": item.sop_data_version, "step_id": item.step_id}
        for item in state.sop_applicability
        if item.applicability == "applicable"
    ]
    digital_twin_refs = [
        {
            "dt_snapshot_id": item.dt_snapshot_id,
            "dt_snapshot_version": item.dt_snapshot_version,
            "entity_ids": list(item.entity_ids),
            "relation_ids": list(item.relation_ids),
        }
        for item in state.digital_twin_context_refs
        if item.resolution_status == "resolved"
    ]
    return {
        "op": "replace_current_plan",
        "current_plan": [{
            "plan_step_id": f"plan-random-{version}",
            "description": "Review current observations.",
            "evidence_refs": evidence,
            "sop_refs": sop_refs,
            "digital_twin_refs": digital_twin_refs,
        }],
    }


def _random_missing_information_change(random: Random, state: IncidentState, version: int) -> Doc:
    if state.mandatory_missing_information and random.choice((True, False)):
        item = random.choice(state.mandatory_missing_information)
        return {
            "op": "resolve_missing_information",
            "missing_information_id": item.missing_information_id,
            "resolution_basis": {"kind": "operator", "decision_id": f"decision-{version}"},
        }
    return {
        "op": "add_missing_information",
        "missing_information": {
            **REINSPECTION, "missing_information_id": f"missing-random-{version}",
        },
    }


def _random_conflict_change(
    random: Random, state: IncidentState, version: int, evidence: list[Doc]
) -> Doc:
    unresolved = [item for item in state.conflicts if item.status == "unresolved"]
    if unresolved and random.choice((True, False)):
        return {
            "op": "resolve_conflict",
            "conflict_id": random.choice(unresolved).conflict_id,
            "resolution_basis": {"kind": "operator", "decision_id": f"decision-{version}"},
        }
    return {
        "op": "add_conflict",
        "conflict": {
            **GUARD_CONFLICT,
            "conflict_id": f"conflict-random-{version}",
            "evidence_refs": evidence or [ref(state.evidence_refs[0].evidence_id)],
        },
    }


def _random_changes(random: Random, state: IncidentState, version: int) -> list[Doc]:
    operation = random.choice((
        "evidence", "assessment", "counter", "missing", "conflict",
        "sop", "context", "plan", "recommendation",
    ))
    references = [ref(reference.evidence_id) for reference in state.evidence_refs]
    selected = random.sample(references, random.randint(0, len(references)))
    if operation == "evidence":
        return add_evidence(*(
            f"ev-random-{version}-{index}" for index in range(random.randint(1, 3))
        ))
    if operation == "assessment":
        assessment = random.choice(("unknown", "supported", "contradicted")) if selected else "unknown"
        return [assess(assessment, *(reference["evidence_id"] for reference in selected))]
    if operation == "missing":
        return [_random_missing_information_change(random, state, version)]
    if operation == "conflict" and references:
        return [_random_conflict_change(random, state, version, selected)]
    if operation == "sop":
        # The plan must be replaced in the same delta if its context is withdrawn.
        return [
            {"op": "replace_current_plan", "current_plan": []},
            {"op": "set_sop_applicability", "sop_applicability": {
                **SNAPSHOT_SOP,
                "applicability": random.choice(("applicable", "not_applicable", "unknown")),
                "reason": "A deterministic synthetic reevaluation.",
            }},
        ]
    if operation == "context":
        return [
            {"op": "replace_current_plan", "current_plan": []},
            {"op": "set_digital_twin_context", "digital_twin_context": {
                "dt_snapshot_id": "example-dt",
                "dt_snapshot_version": "r1",
                "entity_ids": ["room-201"],
                "relation_ids": [],
                "resolution_status": random.choice(("resolved", "unresolved", "ambiguous", "stale")),
            }},
        ]
    if operation == "plan":
        return [_random_plan(state, version, selected)]
    if operation == "recommendation":
        return [{"op": "set_recommendation", "recommendation_verification": {
            "recommendation_id": f"recommendation-{version}",
            "summary": "Review the synthetic incident.",
            "verification_status": "supported" if selected else "uncertain",
            "evidence_refs": selected,
        }}]
    return [{
        "op": "increment_routing_counter", "counter": random.choice(("retrieval", "replan")),
    }]


@pytest.mark.parametrize("seed", range(100))
def test_randomized_histories_replay_identically_and_match_trusted_snapshots(seed: int) -> None:
    """Vary approved operations and history length without external or random I/O."""
    random = Random(seed)
    root = initial_state()
    stepwise = root
    states = [root]
    history: list[StateDelta] = []
    for version in range(random.randint(12, 40)):
        proposed = delta(version, _random_changes(random, stepwise, version), actor=OPERATOR)
        history.append(proposed)
        stepwise = apply_state_delta(stepwise, proposed)
        states.append(stepwise)

    expected = hash_incident_state(stepwise)
    first = replay_state_deltas(root, history, expected_state_hash=expected.value)
    second = replay_state_deltas(root, history)
    checkpoint = random.randrange(len(states))
    trusted_snapshot = load_incident_state_json(json.dumps(dump_incident_state(states[checkpoint])))
    resumed = replay_state_deltas(trusted_snapshot, history[checkpoint:])

    assert first.state_hash == second.state_hash == resumed.state_hash == expected
    assert canonical_incident_state_bytes(first.state) == canonical_incident_state_bytes(stepwise)
    assert first.applied_deltas == len(history)
    assert resumed.applied_deltas == len(history) - checkpoint


def test_stale_versions_do_not_hide_duplicate_state_versions() -> None:
    history = fire_history()
    snapshot = replay_state_deltas(initial_state(), history[:3]).state
    stale_again = history[2].model_copy(update={"delta_id": "delta-stale-again"})

    found = problems(replay_error([history[2], stale_again], snapshot))

    for index in range(2):
        location = ("deltas", index, "from_state_version")
        assert ("STALE_DELTA", location) in found
        assert ("DUPLICATE_STATE_VERSION", location) in found
