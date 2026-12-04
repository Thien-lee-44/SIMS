"""Check which operations B4 counts against its routing limits."""

from dataclasses import replace

import pytest
from adaptive_workflow_test_setup import build_adaptive_workflow
from test_adaptive_router import facts
from test_adaptive_run_admission import installed
from test_fixed_role_execution import reply

from incident_platform.agents.role_ids import ROLE_SOP_CONTEXT_RETRIEVAL
from incident_platform.agents.route_choices import ROUTE_HANDOFF, ROUTE_PLAN, ROUTE_READ_SOURCES
from incident_platform.agents.router import ROUTE_FACT_TRUE, ROUTE_FACT_UNKNOWN
from incident_platform.inference.model import InferenceRequest, InferenceResult, Measurement, Usage
from incident_platform.persistence.adaptive.adaptive_run_records import (
    EPISODE_COMPLETED,
    EpisodeObserved,
)
from incident_platform.persistence.adaptive.adaptive_run_report import (
    inspect_adaptive_child_usage,
    inspect_adaptive_routing,
    inspect_adaptive_workflow_result,
)
from incident_platform.persistence.adaptive.adaptive_workflow_records import B4_RESULT_FAILED
from incident_platform.persistence.decisions.final_decision_records import DECISION_COMMITTED
from incident_platform.persistence.roles.role_tool_history import replay_single_role
from incident_platform.persistence.roles.role_tool_records import (
    SourceToolReserved,
    ToolCallReserved,
)


@pytest.mark.asyncio
async def test_unfinished_source_read_leaves_child_measurements_unknown(monkeypatch) -> None:
    store, storage, _value, adapter, children = await installed(monkeypatch)
    history = await store.route("adaptive")

    audit = inspect_adaptive_routing(history)
    assert audit.execution_id == "adaptive"
    assert audit.trace_id == history.execution.trace_id
    assert audit.profile_hash == history.execution.profile_hash
    assert audit.policy_id == history.execution.profile.policy.policy_id
    assert len(audit.decisions) == 1
    decision = audit.decisions[0]
    assert (decision.action, decision.reason, decision.counter_kind) == (
        ROUTE_READ_SOURCES, "retrieval_needed", "retrieval"
    )
    assert decision.facts.basis == decision.before
    assert decision.after.state_version == decision.before.state_version + 1
    assert decision.counter_receipt_id is not None
    assert decision.source_receipt_ids == ()
    assert decision.remaining_calls == history.execution.profile.policy.max_agent_calls
    assert audit.retrieval_admissions == 1 and audit.replan_admissions == 0
    assert audit.unfinished_step_decision_id == decision.decision_id and not audit.stopped
    assert len(audit.episodes) == 1
    assert audit.episodes[0].decision_id == decision.decision_id
    assert audit.episodes[0].role_id == ROLE_SOP_CONTEXT_RETRIEVAL
    assert audit.episodes[0].outcome is None
    assert not audit.episodes[0].child_history_available
    assert audit.episodes[0].agent_calls is None
    assert audit.episodes[0].provider_calls is None
    assert audit.episodes[0].handler_calls is None
    assert audit.episodes[0].input_tokens.availability == "unavailable"
    assert audit.episodes[0].wall_duration_ms.reason == "child-history-not-supplied"
    assert audit.episodes[0].provider_cost.availability == "unavailable"
    assert audit.observed_provider_calls == 0 and audit.observed_handler_calls == 0
    unknown_totals = inspect_adaptive_child_usage(audit)
    assert unknown_totals.child_count == 1
    assert unknown_totals.available_child_histories == 0
    assert unknown_totals.provider_calls.availability == "unavailable"
    assert unknown_totals.input_tokens.value is None
    assert not adapter.received and storage.state.routing_metadata.retrieval_count == 1

    child_producer, = children.values()
    assert history.step_to_finish is not None and history.step_to_finish.child_execution_id is not None
    child = await child_producer.inspect(history.step_to_finish.child_execution_id)
    supplied = inspect_adaptive_routing(history, (child,)).episodes[0]
    assert supplied.child_history_available and supplied.outcome is None
    assert (
        supplied.agent_calls,
        supplied.provider_calls,
        supplied.handler_calls,
    ) == (0, 0, 0)
    assert supplied.input_tokens.value == supplied.output_tokens.value == 0
    known_totals = inspect_adaptive_child_usage(inspect_adaptive_routing(history, (child,)))
    assert known_totals.provider_calls.value == known_totals.handler_calls.value == 0
    assert known_totals.input_tokens.value == known_totals.output_tokens.value == 0
    assert supplied.provider_latency_ms.value == supplied.wall_duration_ms.value == 0


@pytest.mark.asyncio
async def test_actual_child_and_following_unknown_are_distinct_from_finish_acceptance(
    monkeypatch,
) -> None:
    store, storage, _value, adapter, children = await installed(monkeypatch)
    original = adapter.generate

    async def scripted(request: InferenceRequest) -> InferenceResult:
        # The default fake adapter deliberately reports token/latency as
        # unavailable; provide explicit synthetic usage for this measured case.
        response = reply(request, request_tool=not adapter.received)
        adapter._replies.append(
            replace(
                response,
                usage=Usage(
                    input_tokens=Measurement.reported(10),
                    output_tokens=Measurement.reported(4),
                    provider_latency_ms=Measurement.reported(6),
                ),
            )
        )
        return await original(request)

    adapter.generate = scripted
    in_flight_history = await store.route("adaptive")
    await store.run_reserved_step("adaptive")
    history = await store.route("adaptive")

    child_producer, = children.values()
    observed_child = history.events[1].observation
    assert isinstance(observed_child, EpisodeObserved)
    child_history = await child_producer.inspect(observed_child.child_execution_id)
    # An unfinished call can already have used resources. Its partial
    # observed count is not a measurement of the eventual dispatch count.
    for reserved_type, counts in (
        (ToolCallReserved, (None, 0)),
        (SourceToolReserved, (1, None)),
    ):
        end = next(
            i + 1
            for i, event in enumerate(child_history.events)
            if isinstance(event.observation, reserved_type)
        )
        interrupted_child = replay_single_role(
            child_history.execution, child_history.events[:end]
        )
        interrupted = inspect_adaptive_routing(
            in_flight_history, (interrupted_child,)
        ).episodes[0]
        assert (interrupted.provider_calls, interrupted.handler_calls) == counts
    audit = inspect_adaptive_routing(history, (child_history,))
    assert audit.stopped and audit.unfinished_step_decision_id is None
    assert [(item.action, item.reason) for item in audit.decisions] == [
        (ROUTE_READ_SOURCES, "retrieval_needed"),
        (ROUTE_HANDOFF, "unknown"),
    ]
    assert audit.decisions[1].facts.handoff_required == ROUTE_FACT_UNKNOWN
    assert audit.decisions[1].disposition == "handoff_proposal"
    assert len(audit.episodes) == 1
    episode = audit.episodes[0]
    assert episode.role_id == ROLE_SOP_CONTEXT_RETRIEVAL
    assert episode.outcome == EPISODE_COMPLETED
    assert episode.child_history_available and episode.agent_calls == 2
    assert (episode.provider_calls, episode.handler_calls) == (2, 1)
    assert episode.input_tokens.value == 20
    assert episode.output_tokens.value == 8
    assert episode.provider_latency_ms.value == 12
    assert episode.wall_duration_ms.value is not None
    assert episode.provider_cost.amount is None
    child_totals = inspect_adaptive_child_usage(audit)
    assert child_totals.provider_calls.value == 2
    assert child_totals.handler_calls.value == 1
    assert child_totals.input_tokens.value == 20
    assert child_totals.output_tokens.value == 8
    assert child_totals.provider_latency_ms.value == 12
    assert child_totals.provider_cost.amount is None
    assert (audit.observed_provider_calls, audit.observed_handler_calls) == (2, 1)
    assert audit.retrieval_admissions == 1 and audit.replan_admissions == 0
    assert len(adapter.received) == 2
    assert storage.state.routing_metadata.retrieval_count == 1

    with pytest.raises(ValueError, match="exact replayed history"):
        inspect_adaptive_routing(
            history,
            (replace(child_history, provider_calls=child_history.provider_calls + 1),),
        )


@pytest.mark.asyncio
async def test_replan_is_a_separate_admission(
    monkeypatch,
) -> None:
    store, _storage, _value, adapter, _children = await installed(
        monkeypatch, facts_from_state=lambda state: facts(state, replan_needed=ROUTE_FACT_TRUE)
    )
    history = await store.route("adaptive")
    audit = inspect_adaptive_routing(history)
    assert [(item.action, item.reason, item.counter_kind) for item in audit.decisions] == [
        (ROUTE_PLAN, "replan_needed", "replan"),
    ]
    assert audit.retrieval_admissions == 0 and audit.replan_admissions == 1
    assert audit.episodes[0].outcome is None and not adapter.received


@pytest.mark.asyncio
async def test_unknown_policy_stop_does_not_fabricate_a_child_or_provider_call(
    monkeypatch,
) -> None:
    stop_store, _storage, _value, stop_adapter, _ = await installed(
        monkeypatch, facts_from_state=lambda state: facts(state, handoff_required=ROUTE_FACT_UNKNOWN)
    )
    stopped = inspect_adaptive_routing(await stop_store.route("adaptive"))
    assert stopped.stopped and not stopped.episodes
    assert stopped.decisions[0].action == ROUTE_HANDOFF
    assert stopped.decisions[0].reason == "unknown"
    assert (stopped.observed_provider_calls, stopped.observed_handler_calls) == (0, 0)
    assert stopped.retrieval_admissions == stopped.replan_admissions == 0
    assert not stop_adapter.received


@pytest.mark.asyncio
async def test_fabricated_aggregate_and_rebound_event_are_rejected(monkeypatch) -> None:
    store, _storage, _value, _adapter, _children = await installed(monkeypatch)
    history = await store.route("adaptive")

    with pytest.raises(ValueError, match="exact replayed adaptive history"):
        inspect_adaptive_routing(replace(history, provider_calls=99))
    forged = history.events[0].model_copy(
        update={"previous_hash": history.execution.profile_hash}
    )
    with pytest.raises(ValueError, match="stopped, gapped or rebound"):
        inspect_adaptive_routing(replace(history, events=(forged,)))


@pytest.mark.asyncio
async def test_checked_finish_keeps_state_and_source_history(
    monkeypatch,
) -> None:
    from test_adaptive_workflow_recovery import sourceful

    workflow, _created, _storage, _adapter = await sourceful(monkeypatch)
    result = await workflow.run("workflow")
    audit = inspect_adaptive_workflow_result(result)

    assert audit.workflow_disposition == "finished_after_review"
    assert audit.workflow_id == result.run_status.execution.execution_id
    assert (audit.run_id, audit.incident_id, audit.trace_id) == (
        result.run_status.execution.initial_basis.run_id,
        result.run_status.execution.initial_basis.incident_id,
        result.run_status.execution.trace_id,
    )
    assert audit.routing.execution_id == result.run_status.history.execution.execution_id
    decision_state = audit.completion
    assert decision_state.lane == "assessed" and decision_state.disposition == DECISION_COMMITTED
    assert decision_state.state is not None and decision_state.state.schema_id == "incident_decision_state"
    assert decision_state.active_basis == result.run_status.history.basis
    assert decision_state.state.state_version == decision_state.active_basis.state_version + 1
    assert decision_state.assessment_id == result.assessed.state.final_decision.assessment.assessment_id
    context = result.run_status.history.verification.entry.context
    assert decision_state.evidence_ids == tuple(ref.evidence_id for ref in context.evidence_sources)
    assert decision_state.sop_evaluation_ids == tuple(
        ref.evaluation_id for ref in context.sop_evaluations
    )
    assert decision_state.dt_context_ids == tuple(ref.context_id for ref in context.dt_contexts)
    assert decision_state.unresolved_conflict_ids == result.assessed.state.final_decision.unresolved_conflict_ids
    assert decision_state.mandatory_missing_information_ids == (
        result.assessed.state.final_decision.mandatory_missing_information_ids
    )
    assert decision_state.unverified_claim_ids == result.assessed.state.final_decision.unverified_claim_ids

    for changed_execution in (
        result.run_status.execution.model_copy(
            update={"execution_id": "different-workflow"}
        ),
        result.run_status.execution.model_copy(
            update={
                "initial_basis": result.run_status.execution.initial_basis.model_copy(
                    update={
                        "state_version": (
                            result.run_status.execution.initial_basis.state_version + 1
                        )
                    }
                )
            }
        ),
        result.run_status.execution.model_copy(update={"service_id": "other-run-store"}),
        result.run_status.execution.model_copy(
            update={"source_receipt_ids": ("different-receipt",)}
        ),
        result.run_status.execution.model_copy(
            update={"profile_hash": result.run_status.history.execution.profile_hash}
        ),
    ):
        rebound = replace(
            result,
            run_status=replace(result.run_status, execution=changed_execution),
        )
        with pytest.raises(ValueError, match="exact adaptive execution"):
            inspect_adaptive_workflow_result(rebound)

    for changed_outcome in (
        result.assessed.model_copy(update={"command_id": "different-command"}),
        result.assessed.model_copy(
            update={"request_hash": result.run_status.history.execution.profile_hash}
        ),
    ):
        with pytest.raises(ValueError, match="exact request"):
            inspect_adaptive_workflow_result(replace(result, assessed=changed_outcome))


@pytest.mark.asyncio
async def test_policy_stop_keeps_its_reason_and_source_history(monkeypatch) -> None:
    from test_adaptive_workflow_recovery import profile, transactions
    from test_policy_handoff import setup


    _command, _selector, run_service, _adapter, _db, storage, _transaction = await setup(
        monkeypatch
    )
    transactions(monkeypatch)
    workflow = build_adaptive_workflow(run_service.adaptive, profile(run_service.adaptive))
    await workflow.create(
        "workflow", storage.state.run_id, storage.state.incident_id, "parent-trace"
    )
    result = await workflow.run("workflow")
    audit = inspect_adaptive_workflow_result(result)

    assert audit.workflow_disposition == "policy_handoff"
    decision_state = audit.completion
    assert decision_state.lane == "policy" and decision_state.disposition == DECISION_COMMITTED
    assert decision_state.state is not None and decision_state.state.schema_id == "policy_handoff_state"
    assert decision_state.active_basis == result.run_status.history.basis
    assert decision_state.state.state_version == decision_state.active_basis.state_version + 1
    observation = result.policy.state.observation
    assert decision_state.reason == observation.trigger == "unknown"
    assert decision_state.source_receipt_ids == observation.source_receipt_ids
    assert decision_state.unresolved_conflict_ids == observation.unresolved_conflict_ids
    assert decision_state.mandatory_missing_information_ids == (
        observation.mandatory_missing_information_ids
    )
    for changed_outcome in (
        result.policy.model_copy(update={"command_id": "different-command"}),
        result.policy.model_copy(
            update={"request_hash": result.run_status.history.execution.profile_hash}
        ),
    ):
        with pytest.raises(ValueError, match="exact request"):
            inspect_adaptive_workflow_result(replace(result, policy=changed_outcome))


@pytest.mark.asyncio
async def test_finish_disposition_requires_the_original_saved_outcome(
    monkeypatch,
) -> None:
    from test_adaptive_workflow_recovery import sourceful

    _workflow, created, _storage, _adapter = await sourceful(monkeypatch)
    from incident_platform.persistence.adaptive.adaptive_workflow_records import AdaptiveRunResult

    fabricated = AdaptiveRunResult(created, "finished_after_review")
    with pytest.raises(ValueError, match="original saved result"):
        inspect_adaptive_workflow_result(fabricated)
    with pytest.raises(ValueError, match="exact adaptive history"):
        inspect_adaptive_workflow_result(AdaptiveRunResult(created, B4_RESULT_FAILED))
