"""Synthetic P7 dispatch, unchanged gates, cancellation, replay and B3 parity."""

import asyncio
import json
from collections.abc import Callable
from copy import deepcopy
from datetime import UTC, datetime
from itertools import count
from typing import Any  # Deliberately malformed source/result fixtures.

import pytest
from full_output_fixtures import Fixture, fixture, handoff
from test_adaptive_router import facts, policy
from test_fixed_workflow import proposal, response, script, workflow
from test_full_output_acceptance import judgments

from incident_platform.agents.adaptive import AdaptiveResult, AdaptiveWorkflow
from incident_platform.agents.roles import ROLE_SET
from incident_platform.agents.router import RoutingFacts, StateV1RoutingDeriver
from incident_platform.agents.state_session import ROUTER_ACTOR
from incident_platform.agents.workflow import RoleExecutionPolicy
from incident_platform.inference import FakeReply, ProviderError
from incident_platform.state import dump_incident_state, parse_incident_state
from incident_platform.state.binding import bind_incident_state
from incident_platform.state.model import IncidentState
from incident_platform.state.replay import replay_state_deltas
from incident_platform.state.transition import StateTransitionError, apply_state_delta
from incident_platform.tracing.model import FinishedEvent, RoutingResult, StartedEvent


class Recorder:
    def __init__(self) -> None:
        self.results: list[AdaptiveResult] = []

    def record(self, result: AdaptiveResult) -> None:
        self.results.append(result)


class Deriver:
    def __init__(self, derive: Callable[[IncidentState], RoutingFacts]) -> None:
        self._derive = derive

    def derive(self, state: IncidentState) -> RoutingFacts:
        return self._derive(state)


def trial(
    value: Fixture,
    replies: list[FakeReply],
    derive: Callable[[IncidentState], RoutingFacts],
    **limits: Any,
) -> tuple[AdaptiveWorkflow, Any, Recorder]:
    base, adapter, _, _ = workflow(value, replies)
    limits.setdefault("max_agent_calls", 10)
    ids = count()
    recorder = Recorder()
    flow = AdaptiveWorkflow(
        base.state_session,
        inference=base.inference,
        policy=policy(**limits),
        port=base.port,
        trace=base.trace,
        tools=base.tools,
        output_context=base.output_context,
        new_call_id=base.new_call_id,
        new_decision_id=lambda: "decision-" + str(next(ids)),
        new_delta_id=lambda: "routing-delta-" + str(next(ids)),
        clock=lambda: datetime(2026, 10, 24, tzinfo=UTC),
        deriver=Deriver(derive),
        recorder=recorder,
    )
    return flow, adapter, recorder


@pytest.mark.asyncio
async def test_unknown_and_a6_claim_cannot_bypass_actual_common_acceptance() -> None:
    value = fixture()
    for derive, reason in [
        (facts, "COMMON_ACCEPTANCE_REQUIRED"),
        (StateV1RoutingDeriver().derive, "unknown"),
    ]:
        options = (
            {}
            if derive is facts
            else {
                "derivation_id": "state1-inspection",
                "derivation_version": "state1-inspection-r1",
            }
        )
        flow, adapter, recorder = trial(value, [], derive, **options)
        result = await flow.run()
        assert result.status == "handoff_proposal" and result.reason == reason
        assert result.acceptance is None and adapter.received == []
        assert result.state_terminal_integration == "not_implemented"
        assert result.history.current_state == parse_incident_state(value.state)
        assert recorder.results == [result]
        flow.executor.trace.seal()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "kind", ["step", "call", "provider", "invalid", "deriver", "stale", "missing_candidate"]
)
async def test_bounds_and_failures_are_retained(kind: str) -> None:
    value = fixture()
    derive = lambda state: facts(state, new_evidence="true")
    replies = [FakeReply(completion_text=json.dumps(response(0, value)))] * 3
    limits = {}
    if kind == "step":
        limits["max_steps"] = 1
    elif kind == "call":
        limits["max_agent_calls"] = 1
    elif kind == "provider":
        replies = [FakeReply(error=ProviderError())]
    elif kind == "invalid":
        replies = [FakeReply(completion_text="not-json")]
    elif kind == "deriver":

        def broken(state: IncidentState) -> RoutingFacts:
            raise RuntimeError("DO-NOT-RETAIN-sensitive-policy")

        derive = broken
    elif kind == "stale":
        other = deepcopy(value.state)
        other["state_version"] += 1
        derive = lambda state: facts(parse_incident_state(other))
    else:
        derive = lambda state: facts(state, verification_pending="true")
    flow, adapter, recorder = trial(value, replies, derive, **limits)
    result = await flow.run()
    assert recorder.results == [result] and result.acceptance is None
    assert "DO-NOT-RETAIN" not in repr(result)
    if kind in ("step", "call"):
        assert result.status == "handoff_proposal" and result.reason == (
            "step_limit" if kind == "step" else "agent_call_limit"
        )
        assert len(adapter.received) == 1
    else:
        assert result.status == "failed"
    flow.executor.trace.seal()


@pytest.mark.asyncio
async def test_call_bound_is_enforced_inside_a_multi_round_role() -> None:
    value = fixture()
    flow, adapter, _ = trial(
        value,
        [FakeReply(completion_text=json.dumps(response(3, value)))],
        lambda state: facts(state, plan_current="false"),
        max_agent_calls=1,
    )
    result = await flow.run()
    assert result.status == "failed" and result.reason == "AGENT_CALL_LIMIT"
    assert len(adapter.received) == 1 and flow.executor.actual_agent_calls == 1
    flow.executor.trace.seal()


@pytest.mark.asyncio
@pytest.mark.parametrize("counter", ["retrieval", "replan"])
async def test_attempt_counter_is_real_delta_and_replays_even_when_role_fails(counter: str) -> None:
    value = fixture()
    value.context_update(sop_evaluations=[])
    field = "retrieval_needed" if counter == "retrieval" else "replan_needed"
    flow, _, recorder = trial(
        value, [FakeReply(error=ProviderError())], lambda state: facts(state, **{field: "true"})
    )
    result = await flow.run()
    assert result.status == "failed" and recorder.results == [result]
    assert len(result.history.accepted_deltas) == 1
    delta = result.history.accepted_deltas[0]
    assert delta.actor == ROUTER_ACTOR and delta.changes[0].counter == counter
    assert getattr(result.history.current_state.routing_metadata, counter + "_count") == 1
    replayed = replay_state_deltas(
        result.history.initial_state,
        result.history.accepted_deltas,
        expected_state_hash=result.history.final_binding.state_hash.value,
    )
    assert replayed.state == result.history.current_state
    trace = flow.executor.trace.seal()
    assert any(
        isinstance(event, FinishedEvent) and isinstance(event.details.result, RoutingResult)
        for event in trace.events
    )
    assert any(event.details.operation.kind == "state_transition" for event in trace.events)


@pytest.mark.asyncio
async def test_cancellation_retains_dispatch_and_counter_then_reraises() -> None:
    value = fixture()
    value.context_update(sop_evaluations=[])
    flow, adapter, recorder = trial(
        value, [FakeReply(hang=True)], lambda state: facts(state, retrieval_needed="true")
    )
    task = asyncio.create_task(flow.run())
    await asyncio.wait_for(adapter.call_started(0).wait(), timeout=5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    result = recorder.results[0]
    assert result.status == "cancelled" and result.stages[0].status == "cancelled"
    assert result.history.current_state.routing_metadata.retrieval_count == 1
    flow.executor.trace.seal()


@pytest.mark.asyncio
@pytest.mark.parametrize("verdict", ["supported", "uncertain", "invalid_output"])
async def test_planning_to_actual_common_gates_uses_same_roles_and_keeps_terminal_state_open(
    verdict: str,
) -> None:
    value = fixture()
    before = deepcopy(value.state)
    change = proposal(
        value,
        {
            "op": "replace_current_plan",
            "current_plan": [
                {
                    "plan_step_id": "synthetic-plan",
                    "description": "Non-operational plan.",
                    "evidence_refs": [],
                    "sop_refs": [],
                    "digital_twin_refs": [],
                }
            ],
        },
        actor_index=3,
    )
    after = apply_state_delta(parse_incident_state(before), change.delta)
    handoff(value)
    value.state = dump_incident_state(after)
    value.output["basis"]["state"] = bind_incident_state(after).model_dump(mode="json")
    value.context_update(basis=value.output["basis"], sop_evaluations=[])
    validated = value.validate()
    assert validated.is_valid
    if verdict == "invalid_output":
        value.output["assessment"]["claims"][0]["evidence_refs"][0]["evidence_id"] = "unseen"
    replies = [
        FakeReply(
            completion_text=json.dumps(
                response(
                    3,
                    value,
                    basis=bind_incident_state(before).model_dump(mode="json"),
                    proposals=[change.model_dump(mode="json")],
                )
            )
        ),
        FakeReply(completion_text=json.dumps(response(3, value, output=value.output))),
        FakeReply(
            completion_text=json.dumps(
                response(
                    4,
                    value,
                    judgments=judgments(
                        validated.claims, "uncertain" if verdict == "uncertain" else "supported"
                    ),
                ),
                default=lambda obj: obj.model_dump(mode="json"),
            )
        ),
    ]
    value.state = before
    flow, adapter, recorder = trial(
        value,
        replies,
        lambda state: facts(
            state,
            plan_current="true" if state.current_plan else "false",
            verification_pending="true" if state.current_plan else "false",
        ),
    )
    result = await flow.run()
    assert result.status == "application_outcome" and result.acceptance is not None
    assert result.acceptance.outcome == (
        "rejected" if verdict == "invalid_output" else "human_handoff"
    )
    assert (result.acceptance.output is not None) == (verdict == "supported")
    assert [request.context.role for request in adapter.received] == ["planning", "planning"] + (
        [] if verdict == "invalid_output" else ["verification"]
    )
    assert result.roles is ROLE_SET and result.history.accepted_deltas == (change.delta,)
    assert result.state_terminal_integration == "not_implemented" and recorder.results == [result]
    trace = flow.executor.trace.seal()
    assert [
        event.details.operation.kind for event in trace.events if isinstance(event, StartedEvent)
    ].count("routing") == 2
    if verdict == "invalid_output":
        assert all(event.details.operation.kind != "terminal_decision" for event in trace.events)


@pytest.mark.asyncio
async def test_fixed_and_trial_role_inputs_are_exactly_equal_for_same_state() -> None:
    value = fixture()
    fixed, fixed_adapter, _, _ = workflow(value, script(value))
    await fixed.run()
    flow, adapter, _ = trial(
        value, [script(value)[0]], lambda state: facts(state, new_evidence="true"), max_steps=1
    )
    await flow.run()
    assert adapter.received[0] == fixed_adapter.received[0]
    assert (
        flow.executor.state_session.source_factory.policy
        == fixed.state_session.source_factory.policy
    )
    assert flow.executor.execution_policy == RoleExecutionPolicy.model_validate(
        fixed.execution_policy.model_dump(
            include={"max_rounds_per_role", "max_tool_rounds", "max_proposals_per_response"}
        )
    )


def test_router_service_cannot_change_knowledge_or_impersonate_role() -> None:
    value = fixture()
    flow, _, _ = trial(value, [], facts)
    session = flow.executor.state_session
    bad = proposal(
        value,
        {
            "op": "add_hypothesis",
            "hypothesis": {
                "hypothesis_id": "forged",
                "statement": "Non-operational.",
                "assessment": "unknown",
                "evidence_refs": [],
            },
        },
    ).delta
    with pytest.raises(StateTransitionError):
        session.record_routing_attempt(bad)
    session.begin(ROLE_SET[0])
    with pytest.raises(StateTransitionError):
        session.record_routing_attempt(bad)
    assert session.history.accepted_deltas == ()


@pytest.mark.asyncio
async def test_actual_conflict_role_and_duplicate_decision_identity() -> None:
    value = fixture()
    flow, adapter, recorder = trial(
        value,
        [FakeReply(completion_text=json.dumps(response(1, value)))],
        lambda state: facts(state, unchecked_conflict="true"),
    )
    flow.new_decision_id = lambda: "one-decision"
    result = await flow.run()
    assert result.status == "failed" and result.reason == "ADAPTIVE_DEPENDENCY_FAILURE"
    assert [request.context.role for request in adapter.received] == ["evidence_checking"]
    assert len(result.decisions) == 1 and recorder.results == [result]
    flow.executor.trace.seal()


@pytest.mark.asyncio
async def test_installed_derivation_cancellation_is_traced_and_retained() -> None:
    def cancelled(state: IncidentState) -> RoutingFacts:
        raise asyncio.CancelledError()

    flow, adapter, recorder = trial(fixture(), [], cancelled)
    with pytest.raises(asyncio.CancelledError):
        await flow.run()
    assert recorder.results[0].status == "cancelled" and adapter.received == []
    flow.executor.trace.seal()


def test_trial_rejects_bounds_above_common_policy() -> None:
    with pytest.raises(ValueError, match="bounds"):
        trial(fixture(), [], facts, max_agent_calls=11)


@pytest.mark.asyncio
@pytest.mark.parametrize("counter,role_index", [("retrieval", 2), ("replan", 3)])
async def test_real_loop_stops_at_its_independent_limit(counter: str, role_index: int) -> None:
    value = fixture()
    handoff(value)
    value.context_update(sop_evaluations=[])
    state = parse_incident_state(value.state)
    replies = []
    for index in (1, 2):
        doc = state.model_dump(mode="json")
        doc["state_version"] = index
        doc["routing_metadata"][counter + "_count"] = index
        bound = bind_incident_state(parse_incident_state(doc)).model_dump(mode="json")
        output = deepcopy(value.output)
        output["basis"]["state"] = bound
        replies.append(
            FakeReply(
                completion_text=json.dumps(
                    response(
                        role_index,
                        value,
                        basis=bound,
                        output=output if role_index == 3 else None,
                    )
                )
            )
        )
    flow, adapter, _ = trial(
        value,
        replies,
        lambda current: facts(current, **{counter + "_needed": "true"}),
        max_retrievals=2 if counter == "retrieval" else 0,
        max_replans=2 if counter == "replan" else 0,
    )
    result = await flow.run()
    assert result.status == "handoff_proposal" and result.reason == counter + "_limit"
    assert len(adapter.received) == 2 and len(result.history.accepted_deltas) == 2
    counts = result.history.current_state.routing_metadata
    assert getattr(counts, counter + "_count") == 2
    assert getattr(counts, ("replan" if counter == "retrieval" else "retrieval") + "_count") == 0
    assert all(stage.status == "succeeded" for stage in result.stages)
    flow.executor.trace.seal()
