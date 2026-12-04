"""Synthetic P7 dispatch, unchanged gates, cancellation, replay and B3 parity."""

import asyncio
import json
from collections.abc import Callable
from copy import deepcopy
from datetime import UTC, datetime
from itertools import count
from typing import Any  # Deliberately malformed source/result test data.

import pytest
from output_test_data import OutputTestData, handoff, make_test_output
from test_adaptive_router import facts, policy
from test_fixed_workflow import proposal, response, script, workflow
from test_full_output_acceptance import claim_checks

from incident_platform.agents.adaptive import (
    ADAPTIVE_RUN_CANCELLED,
    ADAPTIVE_RUN_FAILED,
    AdaptiveResult,
    AdaptiveWorkflow,
)
from incident_platform.agents.role_ids import ROLE_EVIDENCE_CHECKING
from incident_platform.agents.roles import ROLE_SET
from incident_platform.agents.router import (
    ROUTE_FACT_FALSE,
    ROUTE_FACT_TRUE,
    STATE_FACT_RULES,
    FindRoutingFactsInState,
    RoutingFacts,
)
from incident_platform.agents.state_session import ROUTER_ACTOR
from incident_platform.agents.workflow import (
    ROLE_STEP_CANCELLED,
    ROLE_STEP_SUCCEEDED,
    RoleExecutor,
)
from incident_platform.contracts.claim_verdicts import CLAIM_SUPPORTED, CLAIM_UNCERTAIN
from incident_platform.contracts.incident_reply import HUMAN_HANDOFF
from incident_platform.inference import FakeReply, ProviderError
from incident_platform.output.acceptance import ACCEPTANCE_REJECTED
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


class RoutingRules:
    def __init__(self, facts_from_state: Callable[[IncidentState], RoutingFacts]) -> None:
        self._read_facts = facts_from_state

    def facts_from_state(self, state: IncidentState) -> RoutingFacts:
        return self._read_facts(state)


def trial(
    value: OutputTestData,
    replies: list[FakeReply],
    facts_from_state: Callable[[IncidentState], RoutingFacts],
    **limits: Any,
) -> tuple[AdaptiveWorkflow, Any, Recorder]:
    base, adapter, _, _ = workflow(value, replies)
    limits.setdefault("max_agent_calls", 10)
    ids = count()
    recorder = Recorder()
    selected = policy(**limits)
    executor = RoleExecutor(
        base.executor.state_session, inference=base.executor.inference, policy=selected,
        port=base.executor.port, trace=base.executor.trace, tools=base.executor.tools,
        output_context=base.executor.output_context, new_call_id=base.executor.new_call_id,
        max_agent_calls=selected.max_agent_calls,
    )
    flow = AdaptiveWorkflow(
        executor, policy=selected,
        new_decision_id=lambda: "decision-" + str(next(ids)),
        new_delta_id=lambda: "routing-delta-" + str(next(ids)),
        clock=lambda: datetime(2026, 10, 24, tzinfo=UTC),
        routing_rules=RoutingRules(facts_from_state),
        recorder=recorder,
    )
    return flow, adapter, recorder


@pytest.mark.asyncio
async def test_uncertain_route_hands_off_without_verified_acceptance() -> None:
    value = make_test_output()
    for facts_from_state, reason in [
        (facts, "COMMON_ACCEPTANCE_REQUIRED"),
        (FindRoutingFactsInState().facts_from_state, "unknown"),
    ]:
        options = (
            {}
            if facts_from_state is facts
            else {
                "fact_rules": STATE_FACT_RULES,
            }
        )
        flow, adapter, recorder = trial(value, [], facts_from_state, **options)
        result = await flow.run()
        assert result.status == "handoff_proposal" and result.reason == reason
        assert result.acceptance is None and adapter.received == []
        assert result.finish_state_integration == "not_implemented"
        assert result.history.current_state == parse_incident_state(value.state)
        assert recorder.results == [result]
        flow.executor.trace.seal()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "kind", ["step", "call", "provider", "invalid", "routing_check", "stale", "missing_candidate"]
)
async def test_limits_and_failures_are_saved(kind: str) -> None:
    value = make_test_output()
    facts_from_state = lambda state: facts(state, new_evidence=ROUTE_FACT_TRUE)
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
    elif kind == "routing_check":

        def broken(state: IncidentState) -> RoutingFacts:
            raise RuntimeError("DO-NOT-RETAIN-sensitive-policy")

        facts_from_state = broken
    elif kind == "stale":
        other = deepcopy(value.state)
        other["state_version"] += 1
        facts_from_state = lambda state: facts(parse_incident_state(other))
    else:
        facts_from_state = lambda state: facts(state, waiting_for_verification=ROUTE_FACT_TRUE)
    flow, adapter, recorder = trial(value, replies, facts_from_state, **limits)
    result = await flow.run()
    assert recorder.results == [result] and result.acceptance is None
    assert "DO-NOT-RETAIN" not in repr(result)
    if kind in ("step", "call"):
        assert result.status == "handoff_proposal" and result.reason == (
            "step_limit" if kind == "step" else "agent_call_limit"
        )
        assert len(adapter.received) == 1
    else:
        assert result.status == ADAPTIVE_RUN_FAILED
    flow.executor.trace.seal()


@pytest.mark.asyncio
async def test_role_with_multiple_rounds_respects_the_call_limit() -> None:
    value = make_test_output()
    flow, adapter, _ = trial(
        value,
        [FakeReply(completion_text=json.dumps(response(3, value)))],
        lambda state: facts(state, plan_current=ROUTE_FACT_FALSE),
        max_agent_calls=1,
    )
    result = await flow.run()
    assert result.status == ADAPTIVE_RUN_FAILED and result.reason == "AGENT_CALL_LIMIT"
    assert len(adapter.received) == 1 and flow.executor.actual_agent_calls == 1
    flow.executor.trace.seal()


@pytest.mark.asyncio
@pytest.mark.parametrize("counter", ["retrieval", "replan"])
async def test_attempt_counter_is_real_delta_and_replays_even_when_role_fails(counter: str) -> None:
    value = make_test_output()
    value.context_update(sop_evaluations=[])
    field = "retrieval_needed" if counter == "retrieval" else "replan_needed"
    flow, _, recorder = trial(
        value, [FakeReply(error=ProviderError())], lambda state: facts(state, **{field: "true"})
    )
    result = await flow.run()
    assert result.status == ADAPTIVE_RUN_FAILED and recorder.results == [result]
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
async def test_cancellation_keeps_dispatch_and_counter_then_reraises() -> None:
    value = make_test_output()
    value.context_update(sop_evaluations=[])
    flow, adapter, recorder = trial(
        value, [FakeReply(hang=True)], lambda state: facts(state, retrieval_needed=ROUTE_FACT_TRUE)
    )
    task = asyncio.create_task(flow.run())
    await asyncio.wait_for(adapter.call_started(0).wait(), timeout=5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    result = recorder.results[0]
    assert result.status == ADAPTIVE_RUN_CANCELLED and result.stages[0].status == ROLE_STEP_CANCELLED
    assert result.history.current_state.routing_metadata.retrieval_count == 1
    flow.executor.trace.seal()


@pytest.mark.asyncio
@pytest.mark.parametrize("verdict", [CLAIM_SUPPORTED, CLAIM_UNCERTAIN, "invalid_output"])
async def test_adaptive_plan_uses_acceptance_checks_before_decision_commit(
    verdict: str,
) -> None:
    value = make_test_output()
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
                    claim_checks=claim_checks(
                        validated.claims, CLAIM_UNCERTAIN if verdict == CLAIM_UNCERTAIN else CLAIM_SUPPORTED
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
            plan_current=ROUTE_FACT_TRUE if state.current_plan else ROUTE_FACT_FALSE,
            waiting_for_verification=ROUTE_FACT_TRUE if state.current_plan else ROUTE_FACT_FALSE,
        ),
    )
    result = await flow.run()
    assert result.status == "application_outcome" and result.acceptance is not None
    assert result.acceptance.outcome == (
        ACCEPTANCE_REJECTED if verdict == "invalid_output" else HUMAN_HANDOFF
    )
    assert (result.acceptance.output is not None) == (verdict == "supported")
    assert [request.context.role for request in adapter.received] == ["planning", "planning"] + (
        [] if verdict == "invalid_output" else ["verification"]
    )
    assert result.roles is ROLE_SET and result.history.accepted_deltas == (change.delta,)
    assert result.finish_state_integration == "not_implemented" and recorder.results == [result]
    trace = flow.executor.trace.seal()
    assert [
        event.details.operation.kind for event in trace.events if isinstance(event, StartedEvent)
    ].count("routing") == 2
    if verdict == "invalid_output":
        assert all(event.details.operation.kind != "output_decision" for event in trace.events)


@pytest.mark.asyncio
async def test_fixed_and_trial_role_inputs_are_exactly_equal_for_same_state() -> None:
    value = make_test_output()
    fixed, fixed_adapter, _, _ = workflow(value, script(value))
    await fixed.run()
    flow, adapter, _ = trial(
        value, [script(value)[0]], lambda state: facts(state, new_evidence=ROUTE_FACT_TRUE), max_steps=1
    )
    await flow.run()
    assert adapter.received[0] == fixed_adapter.received[0]
    assert (
        flow.executor.state_session.source_factory.policy
        == fixed.executor.state_session.source_factory.policy
    )
    assert flow.executor.execution_policy == fixed.executor.execution_policy


def test_router_service_cannot_change_knowledge_or_impersonate_role() -> None:
    value = make_test_output()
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
    value = make_test_output()
    flow, adapter, recorder = trial(
        value,
        [FakeReply(completion_text=json.dumps(response(1, value)))],
        lambda state: facts(state, unchecked_conflict=ROUTE_FACT_TRUE),
    )
    flow.new_decision_id = lambda: "one-decision"
    result = await flow.run()
    assert result.status == ADAPTIVE_RUN_FAILED and result.reason == "ADAPTIVE_DEPENDENCY_FAILURE"
    assert [request.context.role for request in adapter.received] == [ROLE_EVIDENCE_CHECKING]
    assert len(result.decisions) == 1 and recorder.results == [result]
    flow.executor.trace.seal()


@pytest.mark.asyncio
async def test_cancelled_fact_check_is_traced_and_saved() -> None:
    def cancelled(state: IncidentState) -> RoutingFacts:
        raise asyncio.CancelledError()

    flow, adapter, recorder = trial(make_test_output(), [], cancelled)
    with pytest.raises(asyncio.CancelledError):
        await flow.run()
    assert recorder.results[0].status == ADAPTIVE_RUN_CANCELLED and adapter.received == []
    flow.executor.trace.seal()


def test_trial_rejects_limits_above_common_policy() -> None:
    with pytest.raises(ValueError, match="limits"):
        trial(make_test_output(), [], facts, max_agent_calls=11)


@pytest.mark.asyncio
@pytest.mark.parametrize("counter,role_index", [("retrieval", 2), ("replan", 3)])
async def test_real_loop_stops_at_its_independent_limit(counter: str, role_index: int) -> None:
    value = make_test_output()
    handoff(value)
    value.context_update(sop_evaluations=[])
    state = parse_incident_state(value.state)
    replies = []
    for index in (1, 2):
        doc = state.model_dump(mode="json")
        doc["state_version"] = index
        doc["routing_metadata"][counter + "_count"] = index
        state_link = bind_incident_state(parse_incident_state(doc)).model_dump(mode="json")
        output = deepcopy(value.output)
        output["basis"]["state"] = state_link
        replies.append(
            FakeReply(
                completion_text=json.dumps(
                    response(
                        role_index,
                        value,
                        basis=state_link,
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
    assert all(stage.status == ROLE_STEP_SUCCEEDED for stage in result.stages)
    flow.executor.trace.seal()
