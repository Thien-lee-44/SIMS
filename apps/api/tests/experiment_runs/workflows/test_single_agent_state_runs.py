"""B2 runs with case reports and incident state using a fixed model reply."""

import asyncio
import dataclasses
import itertools
import json
from collections.abc import Callable

import pytest
from incident_state_test_data import (
    GUARD_CONFLICT,
    REINSPECTION,
    RUN_ID,
    add_evidence,
    delta,
    initial_state,
)
from sop_evaluation_test_setup import setup
from test_action_trace_runtime import new_session
from test_digital_twin_context import _environment
from test_digital_twin_state_integration import change
from test_raw_evidence_runs import CATALOG, ORIGIN, SCENARIO_IDS
from test_sop_state_integration import addition

from incident_platform.contracts.errors import EVIDENCE_ID_CONFLICT
from incident_platform.evidence.loader import dump_evidence
from incident_platform.experiments.runs.run_from_state import run_state_scenario
from incident_platform.experiments.storage.run_records import RUN_FAILED
from incident_platform.ingestion.service import record_from_submission
from incident_platform.scenario.case_sets import REPORTS_WITH_COPIES
from incident_platform.scenario.model import BASE_REPORTS, EvidenceVariant
from incident_platform.scenario.run import select_scenario_run
from incident_platform.scenario.runner import RunRequest
from incident_platform.scenario.scheduler import EvidenceSubmission, ReplayConfig, build_submissions
from incident_platform.scenario.variants import EVIDENCE_VARIANTS
from incident_platform.sop.evaluator import evaluate_sop
from incident_platform.state.binding import bind_incident_state
from incident_platform.state.change_error_codes import (
    DUPLICATE_DELTA_ID,
    STATE_SESSION_ACTOR_MISMATCH,
    STATE_SESSION_ALREADY_USED,
    STATE_SESSION_CONTEXT_UNVERIFIED,
)
from incident_platform.state.delta import DeltaActor
from incident_platform.state.evidence_session import EvidenceStateSession
from incident_platform.state.loader import dump_incident_state
from incident_platform.state.replay import replay_state_deltas
from incident_platform.state.transition import StateTransitionError, StateVersionConflictError
from incident_platform.tracing.errors import TRACE_ACTION_LIFECYCLE_INVALID

ACTOR = DeltaActor(kind="agent", actor_id="b2-agent", role=None)
CREATED_AT = "2026-10-24T03:00:00.000000Z"
REPLAY = ReplayConfig(ORIGIN, "unpaced")


def session(*, new_delta_id: Callable[[], str] | None = None) -> EvidenceStateSession:
    ids = itertools.count(1)
    return EvidenceStateSession(
        initial_state(),
        actor=ACTOR,
        new_delta_id=new_delta_id or (lambda: f"accepted-{next(ids)}"),
        created_at=lambda: CREATED_AT,
    )


def submissions(variant: EvidenceVariant = BASE_REPORTS) -> tuple[EvidenceSubmission, ...]:
    loaded = select_scenario_run(CATALOG, SCENARIO_IDS[0], REPORTS_WITH_COPIES, variant)
    return build_submissions(loaded, REPLAY, RUN_ID)


@pytest.mark.parametrize("scenario_id", SCENARIO_IDS)
@pytest.mark.parametrize("variant", EVIDENCE_VARIANTS)
async def test_state_replay_loads_exact_delivered_sources_for_each_case(
    scenario_id: str, variant: EvidenceVariant
) -> None:
    run = session()
    execution = await run_state_scenario(
        CATALOG,
        RunRequest(scenario_id, REPORTS_WITH_COPIES, variant),
        run,
        REPLAY,
        clock=lambda: ORIGIN,
        monotonic=lambda: 0.0,
    )
    assert execution.succeeded
    history = execution.history
    loaded = select_scenario_run(CATALOG, scenario_id, REPORTS_WITH_COPIES, variant)
    delivered = build_submissions(loaded, REPLAY, RUN_ID)
    expected = {}
    for submission in delivered:
        record = record_from_submission(submission)
        expected.setdefault(record.evidence_id, dump_evidence(record))
    actual = [dump_evidence(record) for record in history.stored_evidence_records]
    assert actual == list(expected.values())
    assert history.current_state.state_version == len(expected)
    assert [d.to_state_version for d in history.accepted_deltas] == list(
        range(1, len(expected) + 1)
    )
    assert all(d.actor == ACTOR and d.created_at == CREATED_AT for d in history.accepted_deltas)
    assert all([c.op for c in d.changes] == ["add_evidence_ref"] for d in history.accepted_deltas)
    assert history.current_state.hypotheses == initial_state().hypotheses
    assert history.current_state.risk_severity.assessment == "unknown"
    assert history.current_state.conflicts == ()
    assert history.current_state.mandatory_missing_information == ()
    replayed = replay_state_deltas(
        history.initial_state,
        history.accepted_deltas,
        expected_state_hash=history.final_binding.state_hash.value,
    )
    assert replayed.state == history.current_state
    assert bind_incident_state(replayed.state) == history.final_binding
    reasoning_input = run.reasoning_input()
    assert reasoning_input["current_state"] == dump_incident_state(history.current_state)
    assert reasoning_input["stored_evidence_records"] == actual
    text = json.dumps(reasoning_input)
    for field in (
        "expected_answer",
        "answer_key",
        "evidence_variant",
        "scenario_instance_id",
        "scenario_id",
        "event_id",
        "sequence",
        "source_path",
    ):
        assert f'"{field}":' not in text


async def test_no_future_records_and_same_id_redelivery_creates_no_delta() -> None:
    run = session()
    first, future, *_ = submissions()
    assert (await run.submit(first)).status == "accepted"
    before = run.history
    assert run.reasoning_input()["stored_evidence_records"] == [
        dump_evidence(record_from_submission(first))
    ]
    unavailable = delta(1, add_evidence(future.evidence_input.evidence_id))
    with pytest.raises(StateTransitionError, match="state-transition"):
        run.accept_delta(unavailable)
    nested = delta(
        1,
        [
            {
                "op": "add_hypothesis",
                "hypothesis": {
                    "hypothesis_id": "future-proposal",
                    "statement": "Explicit test proposal.",
                    "assessment": "supported",
                    "evidence_refs": [
                        {
                            "run_id": RUN_ID,
                            "evidence_id": future.evidence_input.evidence_id,
                        }
                    ],
                },
            }
        ],
    )
    with pytest.raises(StateTransitionError) as rejected:
        run.accept_delta(nested)
    assert rejected.value.violations[0].code == "UNAVAILABLE_B2_EVIDENCE"
    duplicate = dataclasses.replace(first, received_at=future.received_at)
    assert (await run.submit(duplicate)).status == "duplicate"
    assert run.history == before
    assert (await run.submit(future)).status == "accepted"
    assert run.current_state.state_version == 2


async def test_run_isolation_malformed_and_identity_conflicts_keep_state() -> None:
    first = submissions()[0]
    run = session()
    assert (await run.submit(dataclasses.replace(first, run_id="other-run"))).status == "rejected"
    assert (
        await run.submit(dataclasses.replace(first, received_at="malformed"))
    ).status == "rejected"
    assert run.current_state.state_version == 0
    assert (await run.submit(first)).status == "accepted"
    before = run.history
    document = first.evidence_input.model_dump(mode="python")
    document["payload"] = {"different": True}
    conflict = dataclasses.replace(
        first, evidence_input=type(first.evidence_input).model_validate(document)
    )
    rejected = await run.submit(conflict)
    assert rejected.status == "rejected"
    assert rejected.detail["code"] == EVIDENCE_ID_CONFLICT
    assert run.history == before
    new_session = session()
    assert new_session.current_state.state_version == 0
    assert new_session.reasoning_input()["stored_evidence_records"] == []
    assert (await new_session.submit(first)).status == "accepted"
    assert new_session.history == before


async def test_explicit_conflict_missing_and_unknown_remain_audited() -> None:
    run = session()
    for submission in submissions("conflicting"):
        assert (await run.submit(submission)).status in {"accepted", "duplicate"}
    version = run.current_state.state_version
    conflict = dict(GUARD_CONFLICT, evidence_refs=[
        {"run_id": RUN_ID, "evidence_id": "guard_report_of_smoke"},
        {"run_id": RUN_ID, "evidence_id": "guard_report_of_clear_room"},
    ])
    command = delta(
        version,
        [
            {"op": "add_conflict", "conflict": conflict},
            {"op": "add_missing_information", "missing_information": REINSPECTION},
        ],
    )
    run.accept_delta(command)
    state = run.history.current_state
    assert state.conflicts[0].status == "unresolved"
    assert state.conflicts[0].resolution_basis is None
    assert state.mandatory_missing_information[0].question == REINSPECTION["question"]
    assert state.risk_severity.assessment == "unknown"
    assert run.history.accepted_deltas[-1] == command
    with pytest.raises(StateVersionConflictError):
        run.accept_delta(
            delta(
                version,
                [{"op": "increment_routing_counter", "counter": "replan"}],
                delta_id="stale-proposal",
            )
        )
    assert run.current_state == state


async def test_transition_failure_is_recorded_with_replayable_partial_history() -> None:
    run = session(new_delta_id=lambda: "invalid delta id")
    execution = await run_state_scenario(
        CATALOG,
        RunRequest(SCENARIO_IDS[0], REPORTS_WITH_COPIES, "clean"),
        run,
        REPLAY,
        clock=lambda: ORIGIN,
        monotonic=lambda: 0.0,
    )
    assert not execution.succeeded
    assert execution.scenario_run.execution_status == RUN_FAILED
    assert execution.scenario_run.failure_class == "ingestion_error"
    assert execution.scenario_run.failure_details["error_type"] == "StateDeltaValidationError"
    assert len(execution.history.stored_evidence_records) == 1
    assert execution.history.accepted_deltas == ()
    assert execution.history.final_binding == bind_incident_state(initial_state())


async def test_load_failure_keeps_version_zero_state() -> None:
    execution = await run_state_scenario(
        CATALOG,
        RunRequest("missing-scenario", REPORTS_WITH_COPIES, "clean"),
        session(),
        REPLAY,
        clock=lambda: ORIGIN,
        monotonic=lambda: 0.0,
    )
    assert not execution.succeeded
    assert execution.scenario_run.failure_class == "load_rejected"
    assert execution.history.current_state == initial_state()


def test_initial_state_cannot_preload_evidence_or_unverified_context() -> None:
    root = initial_state()
    evidence = root.model_copy(
        update={
            "evidence_refs": (
                {
                    "run_id": RUN_ID,
                    "evidence_id": "future",
                },
            )
        }
    )
    with pytest.raises(StateTransitionError):
        EvidenceStateSession(
            evidence, actor=ACTOR, new_delta_id=lambda: "id", created_at=lambda: CREATED_AT
        )
    later = root.model_copy(update={"state_version": 1})
    with pytest.raises(StateTransitionError):
        EvidenceStateSession(later, actor=ACTOR, new_delta_id=lambda: "id", created_at=lambda: CREATED_AT)
    contextual = root.model_copy(
        update={
            "sop_applicability": (
                {
                    "sop_id": "sop",
                    "step_set": "basic_steps",
                    "step_id": "step",
                    "applicability": "unknown",
                    "reason": "Explicit unknown fixture.",
                },
            )
        }
    )
    with pytest.raises(StateTransitionError):
        EvidenceStateSession(
            contextual, actor=ACTOR, new_delta_id=lambda: "id", created_at=lambda: CREATED_AT
        )


def test_sop_missing_and_dt_context_use_existing_verified_adapters() -> None:
    run = session()
    env = _environment(state=bind_incident_state(run.current_state))
    env.sources.state = dump_incident_state(run.current_state)
    context = env.service.retrieve(env.query)
    reference = env.sources.save_context(context)
    command = delta(0, [change(context)])
    with pytest.raises(StateTransitionError) as rejected:
        run.accept_delta(command)
    assert rejected.value.violations[0].code == STATE_SESSION_CONTEXT_UNVERIFIED
    run.accept_dt_context(command, reference, context_service=env.service)
    assert run.history.current_state.digital_twin_context_refs[0].resolution_status == "resolved"
    assert run.history.verified_dt_contexts[0].context_ref == reference

    missing = session()
    sources, _state, inp = setup([])
    evaluation = evaluate_sop(
        "b2-test-missing", inp, saved_state=missing.current_state, source_reader=sources
    )
    command = delta(0, [addition(evaluation.missing_item_proposals[0])])
    missing.accept_sop_missing_information(command, evaluation, source_reader=sources)
    assert missing.history.current_state.mandatory_missing_information
    assert missing.history.verified_sop_evaluations[0].evaluation == evaluation


async def test_duplicate_delta_and_actor_spoof_cannot_change_history() -> None:
    run = session()
    assert (await run.submit(submissions()[0])).status == "accepted"
    command = delta(1, [{"op": "increment_routing_counter", "counter": "replan"}])
    run.accept_delta(command)
    before = run.history
    with pytest.raises(StateTransitionError) as rejected:
        run.accept_delta(command)
    assert rejected.value.violations[0].code == DUPLICATE_DELTA_ID
    spoof = delta(
        2,
        [{"op": "increment_routing_counter", "counter": "replan"}],
        actor={"kind": "operator", "actor_id": "spoof", "role": None},
    )
    with pytest.raises(StateTransitionError) as rejected:
        run.accept_delta(spoof)
    assert rejected.value.violations[0].code == STATE_SESSION_ACTOR_MISMATCH
    assert run.history == before


async def test_scenario_attempt_cannot_reuse_a_previous_state_session() -> None:
    run = session()
    execution = await run_state_scenario(
        CATALOG,
        RunRequest(SCENARIO_IDS[0], REPORTS_WITH_COPIES, "clean"),
        run,
        REPLAY,
        clock=lambda: ORIGIN,
        monotonic=lambda: 0.0,
    )
    assert execution.succeeded
    with pytest.raises(StateTransitionError) as rejected:
        await run_state_scenario(
            CATALOG,
            RunRequest(SCENARIO_IDS[0], REPORTS_WITH_COPIES, "clean"),
            run,
            REPLAY,
            clock=lambda: ORIGIN,
            monotonic=lambda: 0.0,
        )
    assert rejected.value.violations[0].code == STATE_SESSION_ALREADY_USED


def test_trace_scope_cannot_be_borrowed_from_another_run() -> None:
    trace = new_session()
    root = initial_state().model_copy(update={"run_id": "foreign-run"})
    with pytest.raises(StateTransitionError) as caught:
        EvidenceStateSession(root, actor=ACTOR, new_delta_id=lambda: "delta", created_at=lambda: CREATED_AT,
                       trace=trace)
    assert caught.value.violations[0].code == "B2_TRACE_SCOPE_MISMATCH"
    assert trace.read_trace().events == ()


@pytest.mark.parametrize("cancelled", [False, True])
async def test_original_transition_error_survives_failed_finish_recording(
    monkeypatch: pytest.MonkeyPatch, cancelled: bool,
) -> None:
    from incident_platform.tracing.errors import TraceValidationError
    from incident_platform.tracing.session import TraceSession

    trace = new_session()
    run_id, _, incident_id = trace.context_ids
    root = initial_state().model_copy(update={"run_id": run_id, "incident_id": incident_id})
    run = EvidenceStateSession(root, actor=ACTOR, new_delta_id=lambda: "delta",
                         created_at=lambda: CREATED_AT, trace=trace)
    failure = asyncio.CancelledError() if cancelled else RuntimeError("private original")

    def reject(*args: object, **kwargs: object) -> None:
        raise failure

    def fail_finish(*args: object, **kwargs: object) -> None:
        raise TraceValidationError(TRACE_ACTION_LIFECYCLE_INVALID)

    monkeypatch.setattr(run, "accept_delta", reject)
    monkeypatch.setattr(TraceSession, "finish", fail_finish)
    submission = dataclasses.replace(submissions()[0], run_id=run_id)
    with pytest.raises(type(failure)) as caught:
        await run.submit(submission)
    assert caught.value is failure
    assert caught.value.__notes__ == ["Could not record the state change failure."]
    assert run.history.accepted_deltas == ()
    assert len(trace.read_trace().events) == 1
    assert "private" not in trace.read_trace().model_dump_json()
