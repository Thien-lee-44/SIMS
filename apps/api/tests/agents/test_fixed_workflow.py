"""Synthetic B3 integration proofs; no provider, domain corpus or experiment claims."""

import asyncio
import json
from copy import deepcopy
from itertools import count
from typing import (
    Any,  # Adversarial JSON make_test_output builders include deliberately invalid values.
)

import pytest
from incident_state_test_data import delta_doc
from output_test_data import OutputTestData, make_test_output
from pydantic import BaseModel
from sop_evaluation_test_setup import History, evidence, prior_ref
from test_action_trace_runtime import new_session
from test_full_output_acceptance import claim_checks
from test_inference_port import LIMITS, make_port
from trace_test_data import trace_doc

from incident_platform.agents.responses import RoleProposal, RoleResponseError, load_role_response
from incident_platform.agents.role_ids import (
    ROLE_EVIDENCE_CHECKING,
    ROLE_PLANNING,
    ROLE_SITUATION_ASSESSMENT,
    ROLE_SOP_CONTEXT_RETRIEVAL,
    ROLE_VERIFICATION,
)
from incident_platform.agents.role_input import build_role_input
from incident_platform.agents.roles import ROLE_SET, RoleProfile, role_definition
from incident_platform.agents.state_session import (
    SOURCE_SCOPE_MISMATCH,
    RoleStateSession,
    role_actor,
)
from incident_platform.agents.workflow import (
    ROLE_STEP_CANCELLED,
    ROLE_STEP_ERROR,
    ROLE_STEP_NOT_STARTED,
    ROLE_STEP_REJECTED,
    ROLE_STEP_SUCCEEDED,
    ROLE_STEP_TIMED_OUT,
    RUN_ROLES_IN_FIXED_ORDER,
    WORKFLOW_CANCELLED,
    WORKFLOW_COMPLETED,
    WORKFLOW_FAILED,
    FixedWorkflow,
    FixedWorkflowPolicy,
    FixedWorkflowResult,
    RoleExecutor,
    WorkflowInference,
    WorkflowTools,
)
from incident_platform.contracts.claim_verdicts import CLAIM_UNCERTAIN
from incident_platform.contracts.incident_reply import HUMAN_HANDOFF, INFORMATION_REQUIRED
from incident_platform.contracts.procedure_applicability import SOP_APPLIES
from incident_platform.contracts.procedure_check_codes import SOP_RESULT_MISMATCH
from incident_platform.contracts.strict_json import InvalidJsonError
from incident_platform.digital_twin.query_model import GraphQuery
from incident_platform.evidence.loader import load_evidence_json
from incident_platform.evidence.model import EvidenceKind
from incident_platform.inference import FakeInferenceAdapter, FakeReply, ProviderError, RunContext
from incident_platform.inference.model import ROLE_INPUT_FIELD, ToolDeclaration, ToolRequest
from incident_platform.output.acceptance import (
    ACCEPTANCE_CANCELLED,
    ACCEPTANCE_FAILED,
    ACCEPTANCE_REJECTED,
)
from incident_platform.output.full_validator import FullOutputContext
from incident_platform.output.policy import ExecutionCounts
from incident_platform.sop.evaluation import load_sop_evaluation_json
from incident_platform.state import parse_incident_state
from incident_platform.state.binding import bind_incident_state
from incident_platform.state.model import PLAN_SUPPORTED
from incident_platform.state.transition import StateTransitionError
from incident_platform.tools.builtins import read_only_registry
from incident_platform.tools.checked_state_sources import SourceMaterialPolicy, SourceSelection
from incident_platform.tools.model import ToolLimits
from incident_platform.tracing.errors import INVALID_RESULT
from incident_platform.tracing.model import FinishedEvent, ToolPolicy
from incident_platform.tracing.session import TraceSession


def response(role_index: int, value: OutputTestData, **changes: Any) -> dict[str, Any]:
    role = ROLE_SET[role_index]
    return {
        "schema_id": "state_role_reply",
        "role_id": role.role_id, "role_profile": RoleProfile.FIXED_ORDER,
        "basis": bind_incident_state(value.state).model_dump(mode="json"),
        "reason": "Non-operational synthetic role result.",
        "proposals": [], "output": None, "claim_checks": [],
        **changes,
    }


def script(value: OutputTestData) -> list[FakeReply]:
    verified = value.validate()
    assert verified.is_valid
    replies = [
        response(i, value, output=value.output if i == 3 else None) for i in range(4)
    ]
    replies.append(response(4, value, claim_checks=claim_checks(verified.claims)))
    return [FakeReply(completion_text=json.dumps(reply, default=lambda obj: obj.model_dump(mode='json'))) for reply in replies]


class RecordingEvaluationReader:
    def __init__(self, value: OutputTestData) -> None:
        self.documents = dict(value.sources.history.evaluations)
        self.reads: list[object] = []

    def load(self, reference: object) -> bytes | None:
        self.reads.append(reference)
        return self.documents.get(getattr(reference, "evaluation_id", ""))


class Recorder:
    def __init__(self) -> None:
        self.results: list[FixedWorkflowResult] = []

    def record(self, result: FixedWorkflowResult) -> None:
        self.results.append(result)


class Permissions:
    def __init__(self, allowed: bool = True) -> None:
        self.allowed = allowed

    def authorize(self, context: RunContext, tool: ToolDeclaration, arguments: BaseModel) -> bool:
        return self.allowed


class ReadSources:
    def __init__(self, value: OutputTestData) -> None:
        self.value = value

    async def sop_json(self, context: RunContext, reference: object) -> bytes | None:
        return self.value.sources.sops.get(
            (getattr(reference, "sop_id", ""), getattr(reference, "step_set", ""))
        )

    async def map_json(self, context: RunContext, identity: object) -> bytes | None:
        return None

    async def scope_for(self, context: RunContext, query: GraphQuery) -> None:
        return None


def state_session(value: OutputTestData) -> RoleStateSession:
    assert value.state is not None
    records = {
        key: load_evidence_json(raw) for key, raw in value.sources.records.items()
        if key in {(r.run_id, r.evidence_id) for r in value.context.evidence_sources}
    }
    return RoleStateSession(
        parse_incident_state(value.state), records, source_reader=value.sources,
        evaluation_reader=RecordingEvaluationReader(value), context_service=value.dt_service,
        source_material_policy=SourceMaterialPolicy(
            max_evaluations=4, max_contexts=4,
        ),
    )


def selected_scope(value: OutputTestData) -> SourceSelection:
    """Trusted make_test_output application selection; it does not grant source authority."""
    return SourceSelection(
        schema_id="state_source_selection",
        state=bind_incident_state(value.state), evaluations=value.context.sop_evaluations,
        contexts=value.context.dt_contexts,
    )


def workflow(
    value: OutputTestData, replies: list[FakeReply] | None = None, *,
    permissions: bool = True, policy: FixedWorkflowPolicy | None = None,
) -> tuple[FixedWorkflow, FakeInferenceAdapter, Recorder, TraceSession]:
    value.context_update(policy={
        **value.context.policy.model_dump(), "max_agent_calls": 10,
    })
    adapter = FakeInferenceAdapter(replies if replies is not None else script(value))
    port = make_port(adapter, limits=LIMITS.model_copy(update={"max_input_chars": 300000}))
    document = trace_doc(sealed=False)
    document.update(run_id=value.context.run_id, incident_id=value.context.incident_id)
    trace = new_session(document)
    sources = ReadSources(value)
    counter = count()

    def output_context(state: object, counts: ExecutionCounts) -> FullOutputContext:
        return FullOutputContext.model_validate({
            **value.context.model_dump(mode="json"), "counts": counts.model_dump(mode="json"),
            "basis": {"kind": "state", "state": bind_incident_state(state).model_dump(mode="json")},
        })

    policy = policy or FixedWorkflowPolicy(
        policy_id=RUN_ROLES_IN_FIXED_ORDER,
        failure_policy="stop_on_failure", max_rounds_per_role=3,
        max_tool_rounds=1, max_proposals_per_response=4,
    )
    executor = RoleExecutor(
        state_session(value),
        inference=WorkflowInference(
            model={"provider": "fake", "model_id": "synthetic", "revision": None,
                   "revision_status": "unavailable"},
            settings={"settings_id": "test_model_settings", "temperature": None,
                      "top_p": None, "max_output_tokens": None, "seed": None},
            timeout_ms=5000,
        ),
        policy=policy,
        port=port, trace=trace,
        tools=WorkflowTools(
            read_only_registry(sources=sources, graph_policy=sources),
            Permissions(permissions),
            ToolLimits(max_input_chars=100000, max_output_bytes=100000,
                       max_timeout_ms=5000, max_attempts=4),
            ToolPolicy(allowlist_id="synthetic-tools", allowlist_version="listed_tools",
                       permission_policy_id="synthetic-policy", permission_policy_version="check_tool_access"),
            5000,
        ),
        output_context=output_context, new_call_id=lambda: "call-" + str(next(counter)),
    )
    recorder = Recorder()
    return FixedWorkflow(executor, policy=policy, recorder=recorder), adapter, recorder, trace


def test_five_roles_get_separate_inputs_without_losing_evidence_details() -> None:
    value = make_test_output(records=[evidence(
        {"samples": [{"flag": True}], "unknown": {"status": "unknown"}},
        kind=EvidenceKind.WITH_SOURCE,
    )])
    session = state_session(value)
    original = session.current_state.model_dump(mode="json")
    assert [role.role_id for role in ROLE_SET] == [
        ROLE_SITUATION_ASSESSMENT, ROLE_EVIDENCE_CHECKING, ROLE_SOP_CONTEXT_RETRIEVAL,
        "planning", "verification",
    ]
    for role in ROLE_SET:
        role_input = build_role_input(role, session.current_state, session.stored_evidence)
        body = json.loads(role_input.json_text)
        record = body["stored_evidence_records"][0]
        assert record["observed_at"] != record["received_at"]
        assert record["processing_steps"] and record["payload"]["unknown"] == {"status": "unknown"}
        assert set(body["state"]) == set(role.state_fields)
        assert not set(body) & {"scenario", "variant", "expected_answer", "condition", "history"}
        body["state"].clear()
        assert session.current_state.model_dump(mode="json") == original
    missing = dict(session.stored_evidence)
    missing.clear()
    with pytest.raises(ValueError, match="unavailable"):
        build_role_input(ROLE_SET[0], session.current_state, missing)
    assert role_definition("planning") is ROLE_SET[3]


@pytest.mark.asyncio
async def test_fixed_flow_uses_real_port_and_independent_fifth_role_once() -> None:
    flow, adapter, recorder, trace = workflow(make_test_output())
    result = await flow.run()
    assert result.status == WORKFLOW_COMPLETED
    assert result.acceptance is not None and result.acceptance.is_accepted
    assert len(adapter.received) == 5 == flow.executor.actual_agent_calls
    assert [request.context.role for request in adapter.received] == [
        role.role_id for role in ROLE_SET
    ]
    assert all(stage.status == ROLE_STEP_SUCCEEDED for stage in result.stages)
    assert recorder.results == [result]
    assert "material_claims" in json.loads(adapter.received[-1].messages[1].content)
    assert all([message.role for message in r.messages] == ["system", "user"] for r in adapter.received)
    sealed = trace.seal()
    assert {
        event.details.operation.kind for event in sealed.events
    } >= {"role_action", "llm_call", "validation", "verification", "output_decision"}
    decision_state = sealed.events[-1]
    assert isinstance(decision_state, FinishedEvent)
    assert decision_state.details.result.disposition == "accepted"
    with pytest.raises(StateTransitionError, match="violation"):
        await flow.run()


@pytest.mark.asyncio
async def test_fixed_workflow_accepts_current_sop_without_saving_it_as_history() -> None:
    value = make_test_output()
    flow, adapter, recorder, _ = workflow(value)
    # The factory supplies current candidates before the empty initial State
    # history is installed at the position used in the saved decision.
    value.sources.history = History()
    result = await flow.run()
    assert result.status == WORKFLOW_COMPLETED
    assert result.acceptance is not None and result.acceptance.is_accepted
    assert len(adapter.received) == 5 and recorder.results == [result]
    assert not value.sources.history.evaluations


@pytest.mark.asyncio
async def test_real_tool_feedback_returns_only_to_its_role_with_actual_call_link() -> None:
    value = make_test_output()
    replies = script(value)
    evaluation = load_sop_evaluation_json(next(iter(value.sources.history.evaluations.values())))
    request = ToolRequest(
        name="sop.read",
        arguments_json=evaluation.input.sop_sources[0].model_dump_json(),
    )
    replies.insert(2, FakeReply(tool_requests=(request,)))
    flow, adapter, _, trace = workflow(value, replies)
    result = await flow.run()
    assert result.status == WORKFLOW_COMPLETED and result.acceptance is not None
    assert result.acceptance.is_accepted and len(adapter.received) == 6
    retrieval = result.stages[2]
    assert len(retrieval.tool_executions) == 3
    body = json.loads(adapter.received[3].messages[1].content)
    assert body["tool_results"][0]["result"]["schema_id"] == "sop_definition"
    assert body["tool_results"][0]["requesting_call_id"] == adapter.received[2].call_id
    assert json.loads(adapter.received[4].messages[1].content)["tool_results"] == []
    trace.seal()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure_kind", ["provider", "invalid", "role", "future", "tools"])
async def test_fixed_workflow_failure_keeps_unstarted_steps(failure_kind: str) -> None:
    value = make_test_output()
    candidate = response(0, value)
    reply = FakeReply(error=ProviderError())
    if failure_kind == "invalid":
        reply = FakeReply(completion_text="not-json")
    elif failure_kind == "role":
        candidate["role_id"] = "planning"
        reply = FakeReply(completion_text=json.dumps(candidate))
    elif failure_kind == "future":
        candidate["basis"]["state_version"] += 1
        reply = FakeReply(completion_text=json.dumps(candidate))
    elif failure_kind == "tools":
        reply = FakeReply(tool_requests=(ToolRequest(
            name="not-installed", arguments_json="{}",
        ),))
    flow, adapter, recorder, trace = workflow(value, [reply])
    result = await flow.run()
    assert result.status == WORKFLOW_FAILED and len(adapter.received) == 1
    assert result.stages[0].status in {ROLE_STEP_ERROR, ROLE_STEP_REJECTED}
    assert all(stage.status == ROLE_STEP_NOT_STARTED for stage in result.stages[1:])
    assert result.acceptance is None and recorder.results == [result]
    trace.seal()


@pytest.mark.asyncio
async def test_invalid_output_is_rejected_before_verifier_inference() -> None:
    value = make_test_output()
    replies = script(value)
    value.output["assessment"]["claims"][0]["evidence_refs"][0]["evidence_id"] = "unseen"
    replies[3] = FakeReply(completion_text=json.dumps(response(3, value, output=value.output)))
    flow, adapter, _, trace = workflow(value, replies)
    result = await flow.run()
    assert result.acceptance is not None and result.acceptance.outcome == ACCEPTANCE_REJECTED
    assert len(adapter.received) == 4 and result.stages[4].requests == ()
    trace.seal()


@pytest.mark.asyncio
async def test_uncertain_independent_claim_check_hands_off() -> None:
    value = make_test_output()
    replies = script(value)
    replies[-1] = FakeReply(completion_text=json.dumps(response(
        4, value, claim_checks=claim_checks(value.validate().claims, CLAIM_UNCERTAIN),
    ), default=lambda obj: obj.model_dump(mode="json")))
    flow, _, _, trace = workflow(value, replies)
    result = await flow.run()
    assert result.acceptance is not None and result.acceptance.outcome == HUMAN_HANDOFF
    assert result.acceptance.output is None
    trace.seal()


@pytest.mark.asyncio
async def test_cancelled_run_saves_its_state_and_stops_calls() -> None:
    flow, adapter, recorder, trace = workflow(make_test_output(), [FakeReply(hang=True)])
    task = asyncio.create_task(flow.run())
    await asyncio.wait_for(adapter.call_started(0).wait(), timeout=5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    result = recorder.results[0]
    assert result.status == WORKFLOW_CANCELLED and result.stages[0].status == ROLE_STEP_CANCELLED
    assert all(stage.status == ROLE_STEP_NOT_STARTED for stage in result.stages[1:])
    trace.seal()


def test_role_reply_rejects_old_format_field_and_duplicate_keys() -> None:
    value = response(0, make_test_output())
    value["schema_version"] = "unexpected_format"
    with pytest.raises(RoleResponseError):
        load_role_response(json.dumps(value))
    with pytest.raises(InvalidJsonError):
        load_role_response('{"schema_id":"role_response","schema_id":"role_response"}')


def proposal(value: OutputTestData, change: dict[str, Any], *, actor_index: int = 0) -> RoleProposal:
    assert value.state is not None
    return RoleProposal.model_validate({
        "delta": delta_doc(
            value.state["state_version"], [change], run_id=value.context.run_id,
            incident_id=value.context.incident_id,
            actor=role_actor(ROLE_SET[actor_index]).model_dump(mode="json"),
        ),
        "gate": {"kind": "domain"},
    })


def test_only_engine_acceptance_changes_state_and_replays() -> None:
    value = make_test_output()
    session = state_session(value)
    selected = proposal(value, {
        "op": "add_hypothesis", "hypothesis": {
            "hypothesis_id": "new-hypothesis", "statement": "Synthetic unresolved interpretation.",
            "assessment": "unknown", "evidence_refs": [],
        },
    })
    before = session.current_state
    session.accept(selected, ROLE_SET[0])
    assert session.current_state.state_version == before.state_version + 1
    assert session.history.accepted_deltas == (selected.delta,)
    with pytest.raises(StateTransitionError):
        session.accept(selected, ROLE_SET[0])
    assert session.history.current_state.state_version == before.state_version + 1


@pytest.mark.parametrize("mutation", ["actor", "role_operation", "source", "stale"])
def test_candidate_cannot_authorize_actor_operation_source_or_rebase(mutation: str) -> None:
    value = make_test_output()
    selected = proposal(value, {
        "op": "add_hypothesis", "hypothesis": {
            "hypothesis_id": "new-hypothesis", "statement": "Synthetic interpretation.",
            "assessment": "unknown", "evidence_refs": [],
        },
    })
    doc = selected.model_dump(mode="json")
    if mutation == "actor":
        doc["delta"]["actor"]["actor_id"] = "operator-impersonation"
    elif mutation == "role_operation":
        doc["delta"]["changes"] = [{"op": "replace_current_plan", "current_plan": []}]
    elif mutation == "source":
        doc["delta"]["actor"] = role_actor(ROLE_SET[2]).model_dump(mode="json")
        doc["delta"]["changes"] = [{
            "op": "set_sop_applicability", "sop_applicability": {
                "sop_id": "invented", "step_set": "example_steps", "step_id": "invented",
                "applicability": SOP_APPLIES, "reason": "Model claims authority.",
            },
        }]
    else:
        doc["delta"]["from_state_version"] += 1
        doc["delta"]["to_state_version"] += 1
    session = state_session(value)
    initial = session.current_state
    with pytest.raises(StateTransitionError):
        session.accept(
            RoleProposal.model_validate(doc), ROLE_SET[2] if mutation == "source" else ROLE_SET[0],
        )
    assert session.current_state == initial and session.history.accepted_deltas == ()


def test_current_unaccepted_sop_candidate_is_recomputed_not_promoted_from_history() -> None:
    value = make_test_output()
    raw = next(iter(value.sources.history.evaluations.values()))
    evaluation = load_sop_evaluation_json(raw)
    step = evaluation.step_results[0]
    session = state_session(value)
    value.sources.history.evaluations.clear()
    selected = proposal(value, {
        "op": "set_sop_applicability", "sop_applicability": {
            **step.step_ref.model_dump(mode="json"),
            "applicability": step.applicability, "reason": step.reason,
        },
    }, actor_index=2)
    doc = selected.model_dump(mode="json")
    doc["gate"] = {"kind": "sop_applicability", "evaluation": prior_ref(evaluation)}
    session.accept(
        RoleProposal.model_validate(doc), ROLE_SET[2], source_scope=selected_scope(value),
    )
    assert session.current_state.sop_applicability[0].applicability == step.applicability
    assert not value.sources.history.evaluations
    tampered = deepcopy(doc)
    tampered["delta"]["changes"][0]["sop_applicability"]["reason"] = "Model-authored authority"
    from incident_platform.sop.evaluation import SopEvaluationValidationError
    second_session = state_session(value)
    second_session.source_factory.evaluation_reader = session.source_factory.evaluation_reader
    with pytest.raises(SopEvaluationValidationError) as rejected:
        second_session.accept(
            RoleProposal.model_validate(tampered), ROLE_SET[2], source_scope=selected_scope(value),
        )
    assert rejected.value.violations[0].code == SOP_RESULT_MISMATCH


@pytest.mark.asyncio
async def test_accepted_delta_updates_the_next_role_input_and_survives_replay() -> None:
    from output_test_data import handoff

    from incident_platform.state import dump_incident_state
    from incident_platform.state.transition import apply_state_delta

    value = make_test_output()
    before = deepcopy(value.state)
    change = proposal(value, {
        "op": "add_hypothesis", "hypothesis": {
            "hypothesis_id": "current-run-proposal", "statement": "Synthetic unknown interpretation.",
            "assessment": "unknown", "evidence_refs": [],
        },
    })
    after = apply_state_delta(parse_incident_state(before), change.delta)
    handoff(value)
    value.state = dump_incident_state(after)
    value.output["basis"]["state"] = bind_incident_state(after).model_dump(mode="json")
    value.context_update(basis=value.output["basis"], sop_evaluations=[])
    replies = script(value)
    replies[0] = FakeReply(completion_text=json.dumps(response(
        0, value, basis=bind_incident_state(before).model_dump(mode="json"),
        proposals=[change.model_dump(mode="json")],
    )))
    value.state = before
    flow, adapter, _, trace = workflow(value, replies)
    result = await flow.run()
    assert result.status == WORKFLOW_COMPLETED and result.acceptance is not None
    assert result.acceptance.outcome == HUMAN_HANDOFF
    assert result.history.accepted_deltas == (change.delta,)
    assert result.history.current_state == after
    assert adapter.received[1].context.state_version == after.state_version
    assert "current-run-proposal" in adapter.received[1].messages[1].content
    trace.seal()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure_kind", ["empty", "limit", "duplicate_call", "dependency"])
async def test_stage_reports_which_check_failed(failure_kind: str) -> None:
    value = make_test_output()
    replies = script(value)
    if failure_kind == "empty":
        replies[0] = FakeReply()
    elif failure_kind == "limit":
        replies[0] = FakeReply(completion_text=json.dumps(response(0, value, proposals=[
            proposal(value, {
                "op": "add_hypothesis", "hypothesis": {
                    "hypothesis_id": "new", "statement": "Synthetic.",
                    "assessment": "unknown", "evidence_refs": [],
                },
            }).model_dump(mode="json")
        ])))
    flow, _, _, trace = workflow(value, replies)
    if failure_kind == "limit":
        policy = flow.policy.model_copy(update={"max_proposals_per_response": 0})
        flow.executor.execution_policy = flow.executor.execution_policy.model_copy(
            update={"max_proposals_per_response": 0},
        )
        flow = FixedWorkflow(flow.executor, policy=policy, recorder=flow.recorder)
    elif failure_kind == "duplicate_call":
        flow.executor.new_call_id = lambda: "fixed-call"
    elif failure_kind == "dependency":
        async def broken(request: object) -> object:
            raise RuntimeError("DO-NOT-RETAIN-sensitive-input")
        flow.executor.port.invoke = broken
    result = await flow.run()
    assert result.status == WORKFLOW_FAILED and result.acceptance is None
    assert any(stage.error_code for stage in result.stages)
    assert "DO-NOT-RETAIN" not in repr(result.action_trace)
    trace.seal()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure_kind", ["planning_call_limit", "tool_round", "permission"])
async def test_fixed_run_enforces_call_tool_and_permission_limits(failure_kind: str) -> None:
    value = make_test_output()
    replies = script(value)
    if failure_kind == "planning_call_limit":
        replies[3] = FakeReply(completion_text=json.dumps(response(3, value)))
        replies[4:] = [replies[3], replies[3]]
    elif failure_kind == "tool_round":
        evaluation = load_sop_evaluation_json(next(iter(value.sources.history.evaluations.values())))
        request = ToolRequest(
            name="sop.read",
            arguments_json=evaluation.input.sop_sources[0].model_dump_json(),
        )
        replies[2:3] = [FakeReply(tool_requests=(request,)), FakeReply(tool_requests=(request,))]
    flow, _, _, trace = workflow(value, replies, permissions=failure_kind != "permission")
    result = await flow.run()
    assert result.status == WORKFLOW_FAILED and result.acceptance is None
    assert result.stages[2 if failure_kind != "planning_call_limit" else 3].error_code is not None
    trace.seal()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure_kind", ["provider", "malformed", "budget", "context"])
async def test_verification_failures_cannot_accept(failure_kind: str) -> None:
    value = make_test_output()
    replies = script(value)
    if failure_kind == "provider":
        replies[-1] = FakeReply(error=ProviderError())
    elif failure_kind == "malformed":
        replies[-1] = FakeReply(completion_text=json.dumps(response(4, value, claim_checks=[])))
    flow, adapter, _, trace = workflow(value, replies)
    original_context = flow.executor.output_context
    if failure_kind in {"budget", "context"}:
        def context(state: object, counts: ExecutionCounts) -> FullOutputContext:
            if failure_kind == "context" and counts.agent_call_count == 4:
                raise RuntimeError("DO-NOT-RETAIN-secret")
            result = original_context(state, counts)
            if failure_kind == "budget":
                result = result.model_copy(update={
                    "policy": result.policy.model_copy(update={"max_agent_calls": 4})
                })
            return result
        flow.executor.output_context = context
    result = await flow.run()
    assert result.acceptance is None or not result.acceptance.is_accepted
    if failure_kind == "malformed":
        assert result.acceptance.outcome == HUMAN_HANDOFF
    elif failure_kind == "budget":
        assert len(adapter.received) == 4
    else:
        assert result.status == WORKFLOW_FAILED
    trace.seal()


@pytest.mark.asyncio
@pytest.mark.parametrize("role_index", [0, 4])
async def test_hung_call_has_a_saved_timeout(role_index: int) -> None:
    value = make_test_output()
    replies = script(value)
    replies[role_index] = FakeReply(hang=True)
    flow, _, _, trace = workflow(value, replies)
    flow.executor.inference = flow.executor.inference.model_copy(update={"timeout_ms": 250})
    result = await flow.run()
    assert result.status == WORKFLOW_FAILED
    assert result.stages[role_index].inference_results[-1].status == ROLE_STEP_TIMED_OUT
    assert result.acceptance is None or not result.acceptance.is_accepted
    trace.seal()


@pytest.mark.asyncio
async def test_verification_cancellation_keeps_original_when_recorder_fails() -> None:
    value = make_test_output()
    replies = script(value)
    replies[-1] = FakeReply(hang=True)
    flow, adapter, _, trace = workflow(value, replies)

    class BrokenRecorder:
        def record(self, result: object) -> None:
            raise RuntimeError("DO-NOT-RETAIN-secret")

    flow = FixedWorkflow(flow.executor, policy=flow.policy, recorder=BrokenRecorder())
    task = asyncio.create_task(flow.run())
    await asyncio.wait_for(adapter.call_started(4).wait(), timeout=5)
    cancellation = asyncio.CancelledError("original")
    task.cancel(cancellation)
    with pytest.raises(asyncio.CancelledError) as caught:
        await task
    assert "DO-NOT-RETAIN" not in repr(getattr(caught.value, "__notes__", ()))
    assert flow.result is not None and flow.result.status == WORKFLOW_CANCELLED
    assert flow.result.acceptance is not None
    assert flow.result.acceptance.outcome == ACCEPTANCE_CANCELLED
    trace.seal()


def test_role_response_rejects_wrong_payload_shape_and_exposes_structured_errors() -> None:
    from incident_platform.agents.responses import RoleResponseError

    value = make_test_output()
    with pytest.raises(RoleResponseError) as non_object:
        load_role_response("[]")
    assert non_object.value.to_dict()["violations"]
    with pytest.raises(RoleResponseError):
        load_role_response(json.dumps(response(0, value, output=value.output)))
    with pytest.raises(RoleResponseError):
        load_role_response(json.dumps(response(0, value, unknown_field="forbidden")))


def test_workflow_rejects_an_unknown_role_or_replaced_stored_evidence() -> None:
    from dataclasses import replace

    value = make_test_output()
    session = state_session(value)
    forged = replace(ROLE_SET[0], allowed_operations=("replace_current_plan",))
    with pytest.raises(ValueError, match="role is not in the run settings"):
        build_role_input(forged, session.current_state, session.stored_evidence)
    selected = proposal(value, {
        "op": "add_hypothesis", "hypothesis": {
            "hypothesis_id": "new", "statement": "Synthetic.",
            "assessment": "unknown", "evidence_refs": [],
        },
    })
    with pytest.raises(StateTransitionError):
        session.accept(selected, forged)
    copied = dict(session.stored_evidence)
    key = next(iter(copied))
    copied[key] = copied[key].model_copy(update={"evidence_id": "swapped"})
    with pytest.raises(ValueError, match="stored evidence ID does not match the incident state"):
        build_role_input(ROLE_SET[0], session.current_state, copied)


def test_missing_information_uses_real_sop_gate_and_cannot_use_generic_path() -> None:
    value = make_test_output(records=[evidence({})])
    raw = next(iter(value.sources.history.evaluations.values()))
    evaluation = load_sop_evaluation_json(raw)
    item = evaluation.missing_item_proposals[0]
    selected = proposal(value, {
        "op": "add_missing_information",
        "missing_information": {
            "missing_information_id": item.missing_information_id,
            "question": item.question, "required_by": item.required_by,
            "candidate_source_or_tool_ids": item.candidate_source_or_tool_ids,
        },
    }, actor_index=2)
    session = state_session(value)
    with pytest.raises(StateTransitionError):
        session.accept(selected, ROLE_SET[2])
    doc = selected.model_dump(mode="json")
    doc["gate"] = {"kind": "sop_missing_information", "evaluation": prior_ref(evaluation)}
    session.accept(
        RoleProposal.model_validate(doc), ROLE_SET[2], source_scope=selected_scope(value),
    )
    assert session.current_state.mandatory_missing_information
    assert session.history.accepted_deltas


def test_planning_requires_an_independent_verifier() -> None:
    value = make_test_output()
    reference = value.context.evidence_sources[0]
    selected = proposal(value, {
        "op": "set_recommendation", "recommendation_verification": {
            "recommendation_id": "self-approval", "summary": "Synthetic self-approval.",
            "verification_status": PLAN_SUPPORTED,
            "evidence_refs": [{"run_id": reference.run_id, "evidence_id": reference.evidence_id}],
        },
    }, actor_index=3)
    with pytest.raises(StateTransitionError):
        state_session(value).accept(selected, ROLE_SET[3])


@pytest.mark.asyncio
async def test_source_factory_failure_is_actual_recorded_tool_failure() -> None:
    value = make_test_output()
    flow, adapter, _, trace = workflow(value)

    class EmptyEvaluationReader:
        def load(self, reference: object) -> None:
            return None

    flow.executor.state_session.source_factory.evaluation_reader = EmptyEvaluationReader()
    result = await flow.run()
    assert result.status == WORKFLOW_FAILED and len(adapter.received) == 2
    assert result.stages[2].tool_executions[0].status == ROLE_STEP_ERROR
    selected = json.loads(result.stages[2].tool_requests[0].arguments_json)
    assert selected["state"]["run_id"] == value.context.run_id
    assert selected["evaluations"][0]["evaluation_id"]
    assert result.stages[3].status == ROLE_STEP_NOT_STARTED
    trace.seal()


@pytest.mark.asyncio
async def test_dt_context_is_reverified_for_source_material_and_state_acceptance() -> None:
    from output_test_data import with_dt

    from incident_platform.tools.checked_state_sources import SourceSelection

    value = with_dt()
    session = state_session(value)
    selected = SourceSelection(
        schema_id="state_source_selection",
        state=bind_incident_state(session.current_state),
        evaluations=value.context.sop_evaluations, contexts=value.context.dt_contexts,
    )
    definition = session.source_factory.definition(session.current_state, selected)
    material = await definition.handler(RunContext(
        run_id=value.context.run_id, trace_id="trace-dt",
        incident_id=value.context.incident_id, state_version=session.current_state.state_version,
        role=ROLE_SET[2].role_id,
    ), selected)
    context = material.contexts[0]
    update = proposal(value, {
        "op": "set_digital_twin_context", "digital_twin_context": {
            "map_id": context.query.map_ref.map_id,
            "map_revision": context.query.map_ref.map_revision,
            "entity_ids": [entity.entity_id for entity in context.entities],
            "relation_ids": [relation.relation_id for relation in context.relations],
            "resolution_status": context.resolution_status,
        },
    }, actor_index=2).model_dump(mode="json")
    update["gate"] = {
        "kind": "dt_context", "context": value.context.dt_contexts[0].model_dump(mode="json"),
    }
    session.accept(
        RoleProposal.model_validate(update), ROLE_SET[2], source_scope=selected_scope(value),
    )
    assert session.history.current_state.digital_twin_context_refs


@pytest.mark.asyncio
@pytest.mark.parametrize("failure_kind", ["selection", "run_limits", "hash", "context_service"])
async def test_source_loader_rejects_missing_or_unapproved_resources(
    failure_kind: str,
) -> None:
    from output_test_data import with_dt

    from incident_platform.tools.checked_state_sources import SourceSelection

    value = with_dt() if failure_kind == "context_service" else make_test_output()
    session = state_session(value)
    selected = SourceSelection(
        schema_id="state_source_selection",
        state=bind_incident_state(session.current_state),
        evaluations=value.context.sop_evaluations, contexts=value.context.dt_contexts,
    )
    if failure_kind == "run_limits":
        session.source_factory.policy = session.source_factory.policy.model_copy(
            update={"max_evaluations": 0}
        )
    elif failure_kind == "hash":
        selected = selected.model_copy(update={"evaluations": (
            selected.evaluations[0].model_copy(update={"artifact_hash": (
                selected.evaluations[0].artifact_hash.model_copy(update={"value": "0" * 64})
            )}),
        )})
    elif failure_kind == "context_service":
        session.source_factory.context_service = None
    definition = session.source_factory.definition(session.current_state, selected)
    arguments = selected
    if failure_kind == "selection":
        arguments = selected.model_copy(update={"evaluations": ()})
    with pytest.raises(ValueError):
        await definition.handler(RunContext(
            run_id=value.context.run_id, trace_id="source-trace",
            incident_id=value.context.incident_id, state_version=session.current_state.state_version,
            role=ROLE_SET[2].role_id,
        ), arguments)


@pytest.mark.asyncio
async def test_real_read_tool_timeout_does_not_corrupt_stage_trace(monkeypatch: pytest.MonkeyPatch) -> None:
    value = make_test_output()
    replies = script(value)
    evaluation = load_sop_evaluation_json(next(iter(value.sources.history.evaluations.values())))
    request = ToolRequest(
        name="sop.read",
        arguments_json=evaluation.input.sop_sources[0].model_dump_json(),
    )
    replies.insert(2, FakeReply(tool_requests=(request,)))

    async def hang(*args: object) -> None:
        await asyncio.Event().wait()

    monkeypatch.setattr(ReadSources, "sop_json", hang)
    flow, _, _, trace = workflow(value, replies)
    from dataclasses import replace
    flow.executor.tools = replace(flow.executor.tools, timeout_ms=250)
    result = await flow.run()
    assert result.stages[2].status == ROLE_STEP_TIMED_OUT
    assert result.stages[2].tool_executions[-1].status == ROLE_STEP_TIMED_OUT
    assert result.stages[3].status == ROLE_STEP_NOT_STARTED
    trace.seal()


@pytest.mark.asyncio
async def test_tool_attempt_budget_includes_automatic_source_material() -> None:
    value = make_test_output()
    replies = script(value)
    evaluation = load_sop_evaluation_json(next(iter(value.sources.history.evaluations.values())))
    replies.insert(2, FakeReply(tool_requests=(ToolRequest(
        name="sop.read",
        arguments_json=evaluation.input.sop_sources[0].model_dump_json(),
    ),)))
    flow, _, _, trace = workflow(value, replies)
    from dataclasses import replace
    flow.executor.tools = replace(flow.executor.tools, limits=flow.executor.tools.limits.model_copy(update={"max_attempts": 1}))
    result = await flow.run()
    assert result.stages[2].error_code == "TOOL_ATTEMPT_LIMIT"
    assert len(result.stages[2].tool_executions) == 1
    trace.seal()


def test_scope_and_timeout_configuration_cannot_be_silently_changed() -> None:
    from dataclasses import replace

    flow, _, _, _ = workflow(make_test_output())
    arguments = {
        "inference": flow.executor.inference, "policy": flow.policy, "port": flow.executor.port,
        "trace": new_session(), "tools": flow.executor.tools, "output_context": flow.executor.output_context,
        "new_call_id": flow.executor.new_call_id,
    }
    with pytest.raises(ValueError, match="trace scope"):
        RoleExecutor(flow.executor.state_session, **arguments)
    arguments["trace"] = flow.executor.trace
    arguments["tools"] = replace(flow.executor.tools, timeout_ms=100000)
    with pytest.raises(ValueError, match="timeout"):
        RoleExecutor(flow.executor.state_session, **arguments)


def source_proposal(value: OutputTestData) -> RoleProposal:
    evaluation = load_sop_evaluation_json(next(iter(value.sources.history.evaluations.values())))
    step = evaluation.step_results[0]
    document = proposal(value, {
        "op": "set_sop_applicability", "sop_applicability": {
            **step.step_ref.model_dump(mode="json"),
            "applicability": step.applicability, "reason": step.reason,
        },
    }, actor_index=2).model_dump(mode="json")
    document["gate"] = {"kind": "sop_applicability", "evaluation": prior_ref(evaluation)}
    return RoleProposal.model_validate(document)


@pytest.mark.asyncio
async def test_review_planning_uses_only_selected_native_sop_procedure_body() -> None:
    from incident_platform.inference import AdapterResponse, InferenceRequest

    value = make_test_output()
    native = json.loads(next(iter(value.sources.sops.values())))
    value.sources.sops[("unselected", "outside_selected_steps")] = b"UNSELECTED-SOP-MUST-NOT-ENTER-PROMPT"
    flow, _, _, trace = workflow(value)

    class ProcedurePlanner(FakeInferenceAdapter):
        async def generate(self, request: InferenceRequest) -> AdapterResponse:
            result = await super().generate(request)
            if request.context.role == ROLE_PLANNING:
                material = json.loads(request.messages[1].content)["source_material"]
                assert material["sops"] == [native]
                template = material["sops"][0]["steps"][0]["action_templates"][0]
                candidate = deepcopy(value.output)
                candidate["proposed_actions"][0]["description"] = template["description"]
                result = result.model_copy(update={
                    "completion_text": json.dumps(response(3, value, output=candidate))
                })
            return result

    adapter = ProcedurePlanner(script(value))
    flow.executor.port = make_port(adapter, limits=LIMITS.model_copy(update={"max_input_chars": 300000}))
    result = await flow.run()
    assert result.acceptance is not None and result.acceptance.is_accepted
    assert "UNSELECTED-SOP" not in adapter.received[3].messages[1].content
    trace.seal()


@pytest.mark.asyncio
async def test_procedure_replies_remove_duplicates_and_apply_size_limits() -> None:
    from dataclasses import replace

    from incident_platform.sop.evaluation_model import SopEvaluation

    value = make_test_output()
    session = state_session(value)
    first = load_sop_evaluation_json(next(iter(value.sources.history.evaluations.values())))
    duplicate = SopEvaluation.model_validate({
        **first.model_dump(mode="json"), "evaluation_id": "second-selected-evaluation",
    })
    evaluation_reader = RecordingEvaluationReader(value)
    evaluation_reader.documents[duplicate.evaluation_id] = duplicate.model_dump_json().encode()
    session.source_factory.evaluation_reader = evaluation_reader
    selection = SourceSelection(
        **{**selected_scope(value).model_dump(mode="json"),
           "evaluations": [prior_ref(first), prior_ref(duplicate)]}
    )
    material = await session.source_factory.definition(session.current_state, selection).handler(
        RunContext(
            run_id=value.context.run_id, incident_id=value.context.incident_id,
            trace_id="dedup-source", role=ROLE_SET[2].role_id,
            state_version=session.current_state.state_version,
        ), selection,
    )
    assert len(material.evaluations) == 2 and len(material.sops) == 1

    flow, adapter, _, trace = workflow(value)
    flow.executor.tools = replace(flow.executor.tools, limits=flow.executor.tools.limits.model_copy(update={
        "max_output_bytes": len(material.sops[0].model_dump_json().encode()) - 1,
    }))
    result = await flow.run()
    assert result.status == WORKFLOW_FAILED and len(adapter.received) == 2
    assert result.stages[2].tool_executions[0].error_code == INVALID_RESULT
    trace.seal()


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["sop_id", "step_set", "title"])
async def test_review_native_sop_reload_rechecks_identity_and_full_hash(
    change: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import incident_platform.tools.checked_state_sources as source_module

    value = make_test_output()
    flow, adapter, _, trace = workflow(value)
    original = source_module.recompute_sop_evaluation

    def recompute_then_replace(*args: Any, **kwargs: Any) -> Any:
        result = original(*args, **kwargs)
        key = next(iter(value.sources.sops))
        body = json.loads(value.sources.sops[key])
        body[change] = "changed-after-recomputation"
        value.sources.sops[key] = json.dumps(body).encode()
        return result

    monkeypatch.setattr(source_module, "recompute_sop_evaluation", recompute_then_replace)
    result = await flow.run()
    assert result.status == WORKFLOW_FAILED and len(adapter.received) == 2
    assert result.stages[2].tool_executions[0].status == ROLE_STEP_ERROR
    trace.seal()


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["information", "rejected", "failed"])
async def test_review_waiting_for_information_records_no_decision(outcome: str) -> None:
    if outcome == "information":
        value = make_test_output(records=[evidence({})])
        value.output["assessment"]["claims"][0]["statement"] = "The synthetic flag is unknown."
    else:
        value = make_test_output()
    replies = script(value)
    if outcome == ACCEPTANCE_REJECTED:
        candidate = deepcopy(value.output)
        candidate["assessment"]["claims"][0]["evidence_refs"][0]["evidence_id"] = "unseen"
        replies[3] = FakeReply(completion_text=json.dumps(response(3, value, output=candidate)))
    elif outcome == ACCEPTANCE_FAILED:
        replies[-1] = FakeReply(error=ProviderError())
    flow, _, _, trace = workflow(value, replies)
    result = await flow.run()
    assert result.acceptance is not None
    assert result.acceptance.outcome == {
        "information": INFORMATION_REQUIRED, "rejected": ACCEPTANCE_REJECTED, "failed": ACCEPTANCE_FAILED,
    }[outcome]
    assert not any(
        event.details.operation.kind == "output_decision" for event in result.action_trace.events
    )
    trace.seal()


@pytest.mark.asyncio
@pytest.mark.parametrize("limit,mode", [(0, "fixed"), (1, "fixed"), (3, "fixed"),
                                         (3, "tool_round"), (4, "planning_round")])
async def test_review_every_inference_respects_actual_call_budget(limit: int, mode: str) -> None:
    value = make_test_output()
    replies = script(value)
    if mode == "tool_round":
        evaluation = load_sop_evaluation_json(next(iter(value.sources.history.evaluations.values())))
        replies.insert(2, FakeReply(tool_requests=(ToolRequest(
            name="sop.read",
            arguments_json=evaluation.input.sop_sources[0].model_dump_json(),
        ),)))
    elif mode == "planning_round":
        replies[3:4] = [FakeReply(completion_text=json.dumps(response(3, value))), replies[3]]
    flow, adapter, _, trace = workflow(value, replies)
    original = flow.executor.output_context

    def context_with_call_limit(state: object, counts: ExecutionCounts) -> FullOutputContext:
        context = original(state, counts)
        return context.model_copy(update={
            "policy": context.policy.model_copy(update={"max_agent_calls": limit})
        })

    flow.executor.output_context = context_with_call_limit
    result = await flow.run()
    assert result.status == WORKFLOW_FAILED
    assert len(adapter.received) == flow.executor.actual_agent_calls == limit
    assert sum(len(stage.requests) for stage in result.stages) == limit
    if mode == "fixed" and limit:
        assert result.stages[limit - 1].status == ROLE_STEP_SUCCEEDED
        assert result.stages[limit].error_code == "AGENT_CALL_LIMIT"
    assert any(stage.error_code == "AGENT_CALL_LIMIT" for stage in result.stages)
    assert result.acceptance is None or not result.acceptance.is_accepted
    trace.seal()


@pytest.mark.parametrize("scope_kind", ["none", "unselected", "stale", "over_limit"])
def test_review_rejects_invalid_scope_before_reading_sources(scope_kind: str) -> None:
    value = make_test_output()
    session = state_session(value)
    evaluation_reader = RecordingEvaluationReader(value)
    session.source_factory.evaluation_reader = evaluation_reader
    selected = source_proposal(value)
    scope: SourceSelection | None = selected_scope(value)
    if scope_kind == "none":
        scope = None
    elif scope_kind == "unselected":
        scope = scope.model_copy(update={"evaluations": ()})
    elif scope_kind == "over_limit":
        session.source_factory.policy = session.source_factory.policy.model_copy(
            update={"max_evaluations": 0}
        )
    else:
        session.accept(proposal(value, {
            "op": "add_hypothesis", "hypothesis": {
                "hypothesis_id": "new-state", "statement": "Synthetic unknown.",
                "assessment": "unknown", "evidence_refs": [],
            },
        }), ROLE_SET[0])
        document = selected.model_dump(mode="json")
        document["delta"].update(from_state_version=1, to_state_version=2, delta_id="new-sop-delta")
        selected = RoleProposal.model_validate(document)
    before = session.current_state
    with pytest.raises(StateTransitionError) as rejected:
        session.accept(selected, ROLE_SET[2], source_scope=scope)
    assert rejected.value.violations[0].code in {
        "SOURCE_SCOPE_REQUIRED", SOURCE_SCOPE_MISMATCH, "SOURCE_NOT_DELIVERED",
    }
    assert evaluation_reader.reads == [] and session.current_state == before


@pytest.mark.asyncio
@pytest.mark.parametrize("delivery", ["empty_selection", "denied"])
async def test_review_workflow_cannot_guess_an_undelivered_saved_evaluation(delivery: str) -> None:
    value = make_test_output()
    selected = source_proposal(value)
    replies = script(value)
    replies[2] = FakeReply(completion_text=json.dumps(response(
        2, value, proposals=[selected.model_dump(mode="json")],
    )))
    flow, adapter, _, trace = workflow(value, replies, permissions=delivery != "denied")
    evaluation_reader = RecordingEvaluationReader(value)
    flow.executor.state_session.source_factory.evaluation_reader = evaluation_reader
    if delivery == "empty_selection":
        original = flow.executor.output_context
        flow.executor.output_context = lambda state, counts: original(state, counts).model_copy(
            update={"sop_evaluations": ()}
        )
        flow.executor.state_session.source_factory.policy = flow.executor.state_session.source_factory.policy.model_copy(
            update={"max_evaluations": 0}
        )
    result = await flow.run()
    assert result.status == WORKFLOW_FAILED and result.history.accepted_deltas == ()
    assert evaluation_reader.reads == []
    assert len(adapter.received) == (3 if delivery == "empty_selection" else 2)
    trace.seal()


@pytest.mark.asyncio
async def test_new_check_drops_previous_sources_after_permission_denial() -> None:
    value = make_test_output()
    replies = script(value)
    evaluation = load_sop_evaluation_json(next(iter(value.sources.history.evaluations.values())))
    replies.insert(2, FakeReply(tool_requests=(ToolRequest(
        name="sop.read",
        arguments_json=evaluation.input.sop_sources[0].model_dump_json(),
    ),)))
    flow, adapter, _, trace = workflow(value, replies)
    evaluation_reader = RecordingEvaluationReader(value)
    flow.executor.state_session.source_factory.evaluation_reader = evaluation_reader

    class DenySecondSourceRead(Permissions):
        def __init__(self) -> None:
            super().__init__()
            self.source_calls = 0

        def authorize(self, context: RunContext, tool: ToolDeclaration, arguments: BaseModel) -> bool:
            if tool.name == "source.material.read":
                self.source_calls += 1
                return self.source_calls == 1
            return True

    from dataclasses import replace
    flow.executor.tools = replace(flow.executor.tools, permissions=DenySecondSourceRead())
    result = await flow.run()
    assert result.status == WORKFLOW_FAILED and len(adapter.received) == 3
    assert len(evaluation_reader.reads) == 1
    assert flow._stages[ROLE_SOP_CONTEXT_RETRIEVAL].source_scope is None
    assert result.history.accepted_deltas == ()
    trace.seal()


def test_review_undelivered_dt_scope_blocks_context_access(monkeypatch: pytest.MonkeyPatch) -> None:
    from output_test_data import with_dt

    value = with_dt()
    assert value.dt_service is not None
    context = value.dt_service.check_saved_context(value.context.dt_contexts[0])
    session = state_session(value)
    update = proposal(value, {
        "op": "set_digital_twin_context", "digital_twin_context": {
            "map_id": context.query.map_ref.map_id,
            "map_revision": context.query.map_ref.map_revision,
            "entity_ids": [entity.entity_id for entity in context.entities],
            "relation_ids": [relation.relation_id for relation in context.relations],
            "resolution_status": context.resolution_status,
        },
    }, actor_index=2).model_dump(mode="json")
    update["gate"] = {
        "kind": "dt_context", "context": value.context.dt_contexts[0].model_dump(mode="json"),
    }
    calls = []

    def forbidden(reference: object) -> object:
        calls.append(reference)
        raise AssertionError("undelivered context must not be loaded")

    monkeypatch.setattr(session.context_service, "check_saved_context", forbidden)
    with pytest.raises(StateTransitionError):
        session.accept(
            RoleProposal.model_validate(update), ROLE_SET[2],
            source_scope=selected_scope(value).model_copy(update={"contexts": ()}),
        )
    assert calls == []


@pytest.mark.asyncio
async def test_review_delivered_sop_proposal_is_accepted_before_full_workflow_handoff() -> None:
    from output_test_data import handoff

    from incident_platform.inference import AdapterResponse, InferenceRequest

    value = make_test_output()
    handoff(value)
    selected = source_proposal(value)
    replies = script(value)
    replies[2] = FakeReply(completion_text=json.dumps(response(
        2, value, proposals=[selected.model_dump(mode="json")],
    )))
    flow, _, _, trace = workflow(value, replies)
    original = flow.executor.output_context

    def current_context(state: object, counts: ExecutionCounts) -> FullOutputContext:
        context = original(state, counts)
        if context.basis.state.state_version:
            # The handoff cites evidence only; no old evaluation is rebound or promoted.
            return context.model_copy(update={"sop_evaluations": ()})
        return context

    class RepliesUsingCurrentState(FakeInferenceAdapter):
        async def generate(self, request: InferenceRequest) -> AdapterResponse:
            result = await super().generate(request)
            if request.context.role in (ROLE_PLANNING, ROLE_VERIFICATION):
                document = json.loads(result.completion_text)
                basis = json.loads(request.messages[1].content)[ROLE_INPUT_FIELD]["basis"]
                document["basis"] = basis
                if document["output"] is not None:
                    document["output"]["basis"] = {"kind": "state", "state": basis}
                return result.model_copy(update={"completion_text": json.dumps(document)})
            return result

    adapter = RepliesUsingCurrentState(replies)
    flow.executor.port = make_port(adapter, limits=LIMITS.model_copy(update={"max_input_chars": 300000}))
    flow.executor.output_context = current_context
    result = await flow.run()
    assert result.status == WORKFLOW_COMPLETED
    assert result.acceptance is not None and result.acceptance.outcome == HUMAN_HANDOFF
    assert result.history.accepted_deltas == (selected.delta,)
    assert [request.context.state_version for request in adapter.received] == [0, 0, 0, 1, 1]
    assert result.stages[2].tool_executions[0].result.sops
    trace.seal()


def changing_final_sop_read(monkeypatch, value, *, substitute):
    """Recomputation sees the original selection before the reader changes it."""
    from dataclasses import asdict

    from incident_platform.contracts.artifact_references import ArtifactHash
    from incident_platform.sop.definition_hash import hash_sop_definition
    from incident_platform.sop.definition_io import load_sop_definition_json

    original = value.sources.sop_json
    calls = []

    def read(reference):
        raw = original(reference)
        calls.append(reference)
        if len(calls) % 2 == 0:
            changed = json.loads(raw)
            changed["title"] += " altered synthetic title"
            alternate = json.dumps(changed).encode()
            digest = ArtifactHash(**asdict(hash_sop_definition(load_sop_definition_json(alternate))))
            object.__setattr__(reference, "artifact_hash", digest)
            return alternate if substitute else raw
        return raw

    monkeypatch.setattr(value.sources, "sop_json", read)
    return calls


@pytest.mark.parametrize("entry", ["load_checked_sources", "handler"])
@pytest.mark.parametrize("substitute", [False, True])
async def test_source_material_final_sop_selector_isolated(monkeypatch, entry, substitute):
    from incident_platform.sop.evaluation import hash_sop_evaluation

    value = make_test_output()
    session = state_session(value)
    selected = selected_scope(value)
    original = selected.model_dump(mode="json")
    calls = changing_final_sop_read(monkeypatch, value, substitute=substitute)
    context = RunContext(
        run_id=value.context.run_id, trace_id="trace-material-isolation",
        incident_id=value.context.incident_id, state_version=session.current_state.state_version,
        role=ROLE_SET[2].role_id,
    )
    if entry == "handler":
        source_read = session.source_factory.definition(session.current_state, selected).handler(context, selected)
    else:
        source_read = session.source_factory.load_checked_sources(session.current_state, selected, context, selected)
    if substitute:
        with pytest.raises(ValueError, match="saved SOP identity mismatch"):
            await source_read
    else:
        material = await source_read
        assert hash_sop_evaluation(material.evaluations[0]) == selected.evaluations[0].artifact_hash
        assert material.evaluations[0].input.sop_sources[0] != calls[-1]
    assert len(calls) == 2
    assert selected.model_dump(mode="json") == original


@pytest.mark.parametrize("substitute", [False, True])
async def test_source_material_evaluation_reader_selector_isolated(monkeypatch, substitute):
    from incident_platform.sop.evaluation import hash_sop_evaluation

    value = make_test_output()
    session = state_session(value)
    reference = selected_scope(value).evaluations[0]
    original = session.source_factory.evaluation(reference)
    altered = original.model_copy(update={"evaluation_id": "another-procedure-result"})

    def load(selector):
        object.__setattr__(selector, "evaluation_id", altered.evaluation_id)
        object.__setattr__(selector, "artifact_hash", hash_sop_evaluation(altered))
        return (altered if substitute else original).model_dump_json().encode()

    monkeypatch.setattr(session.evaluation_reader, "load", load)
    if substitute:
        with pytest.raises(ValueError, match="saved evaluation identity mismatch"):
            session.source_factory.evaluation(reference)
    else:
        assert session.source_factory.evaluation(reference) == original
    assert reference.evaluation_id == original.evaluation_id


@pytest.mark.parametrize("substitute", [False, True])
async def test_source_material_context_selector_isolated(monkeypatch, substitute):
    from output_test_data import with_dt

    from incident_platform.digital_twin.context import hash_dt_context

    value = with_dt()
    session = state_session(value)
    selected = selected_scope(value).model_copy(update={"evaluations": ()})
    reference = selected.contexts[0]
    service = session.source_factory.context_service
    original = service.check_saved_context(reference)
    altered = original.model_copy(update={"context_id": "another-map-context"})

    def verify(selector):
        object.__setattr__(selector, "context_id", altered.context_id)
        object.__setattr__(selector, "artifact_hash", hash_dt_context(altered))
        return altered if substitute else original

    monkeypatch.setattr(service, "check_saved_context", verify)
    context = RunContext(
        run_id=value.context.run_id, trace_id="trace-context-isolation",
        incident_id=value.context.incident_id, state_version=session.current_state.state_version,
        role=ROLE_SET[2].role_id,
    )
    source_read = session.source_factory.load_checked_sources(session.current_state, selected, context, selected)
    if substitute:
        with pytest.raises(ValueError, match="saved context identity mismatch"):
            await source_read
    else:
        assert (await source_read).contexts == (original,)
    assert reference.context_id == original.context_id
