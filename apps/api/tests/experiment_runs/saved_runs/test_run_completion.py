"""Check how the run saves a final result and keeps its source state."""

from types import SimpleNamespace
from typing import cast

import pytest
from incident_state_test_data import initial_state
from pydantic import BaseModel, ValidationError
from test_adaptive_router import facts

from incident_platform.agents.role_ids import (
    ROLE_EVIDENCE_CHECKING,
    ROLE_SITUATION_ASSESSMENT,
    ROLE_SOP_CONTEXT_RETRIEVAL,
)
from incident_platform.agents.router import ROUTE_FACT_UNKNOWN
from incident_platform.contracts.baselines import B4
from incident_platform.contracts.envelope import EnvelopeError
from incident_platform.contracts.incident_reply import ACCEPTED_RECOMMENDATION
from incident_platform.experiments.storage.check_original_run import _original_bytes
from incident_platform.inference.model import SourceToolKind
from incident_platform.persistence.decisions.final_decision_records import DECISION_NOT_FINISHED
from incident_platform.persistence.roles.role_record_kinds import RoleRecordKind
from incident_platform.persistence.roles.source_role_history_store import (
    ObservedRoleHistory,
    SourceRoleHistoryStore,
)
from incident_platform.persistence.roles.source_role_records import (
    ObservedRouting,
    load_observed_role_response,
    observed_roles,
)
from incident_platform.persistence.roles.source_run_completion import SourceRunCompletionStore
from incident_platform.state.binding import bind_incident_state
from incident_platform.state.final_state import load_incident_decision_state
from incident_platform.state.policy_handoff_state import load_policy_handoff_state
from incident_platform.state.run_completion import (
    RUN_COMPLETION_ASSESSMENT,
    RUN_COMPLETION_RULE,
    RunCompletionChange,
    RunCompletionDecision,
    apply_run_completion,
    bind_run_completion_state,
    load_run_completion_change,
    load_run_completion_state,
    run_completion_json_bytes,
)


def completion_change(state, outcome="human_handoff"):
    basis = bind_incident_state(state)
    decision = RunCompletionDecision(
        decision_id="synthetic-final", basis=basis, outcome=outcome,
        reason="Ask an operator to review the open items.",
        assessment={"schema_id": RUN_COMPLETION_ASSESSMENT,
                    "assessment_id": "synthetic-assessment", "artifact_hash": basis.state_hash},
        unresolved_conflict_ids=tuple(item.conflict_id for item in state.conflicts if item.status == "unresolved"),
        mandatory_missing_information_ids=tuple(item.missing_information_id for item in state.mandatory_missing_information),
        unverified_claim_ids=(),
    )
    return RunCompletionChange(
        schema_id="run_completion_change", delta_id="synthetic-final",
        run_id=state.run_id, incident_id=state.incident_id,
        from_state_version=state.state_version, to_state_version=state.state_version + 1,
        before=basis, actor={"kind": "service", "actor_id": "sample-run-store", "role": None},
        cause=decision.reason, created_at="2026-11-18T07:00:00.000Z",
        change_rule=RUN_COMPLETION_RULE,
        operation="finalize_incident", decision=decision,
    )


def test_completion_keeps_the_link_to_the_source_state():
    state = initial_state()
    delta = completion_change(state)
    decision_state = apply_run_completion(state, delta)
    raw = run_completion_json_bytes(decision_state)
    assert load_run_completion_state(raw) == decision_state
    assert load_run_completion_change(run_completion_json_bytes(delta)) == delta
    assert decision_state.active_basis == bind_incident_state(state)
    assert bind_run_completion_state(decision_state).schema_id == "run_completion_state"
    assert decision_state.final_decision.assessment.schema_id == RUN_COMPLETION_ASSESSMENT
    assert b'"schema_version"' not in raw
    with pytest.raises(ValidationError, match=RUN_COMPLETION_ASSESSMENT):
        load_run_completion_state(raw.replace(
            b'"schema_id":"run_completion_assessment"',
            b'"schema_id":"decision_assessment","schema_version":"unexpected_format"',
        ))
    with pytest.raises(ValidationError, match="incident_decision_state"):
        load_incident_decision_state(raw)
    with pytest.raises(ValidationError, match="policy_handoff_state"):
        load_policy_handoff_state(raw)


def test_completion_rejects_an_added_open_item():
    state = initial_state()
    delta = completion_change(state)
    invented = delta.decision.model_copy(update={"mandatory_missing_information_ids": ("invented-item",)})
    with pytest.raises(ValueError, match="must keep the open items"):
        apply_run_completion(state, delta.model_copy(update={"decision": invented}))


def test_accepted_recommendation_cannot_hide_uncertain_claim():
    delta = completion_change(initial_state())
    with pytest.raises(ValidationError, match="unresolved or unverified"):
        RunCompletionDecision.model_validate(delta.decision.model_dump() | {
            "outcome": ACCEPTED_RECOMMENDATION, "unverified_claim_ids": ["claim-uncertain"]})


def test_source_reads_do_not_authorize_state_writes_or_model_counters():
    roles = observed_roles()
    assert tuple(role.role_id for role in roles) == (
        ROLE_SITUATION_ASSESSMENT, ROLE_EVIDENCE_CHECKING, ROLE_SOP_CONTEXT_RETRIEVAL, "planning", "verification")
    forbidden = {"set_sop_applicability", "set_digital_twin_context", "add_missing_information",
                 "resolve_missing_information", "increment_routing_counter"}
    assert all(not forbidden.intersection(role.allowed_operations) for role in roles)
    assert all(tool.source_kind is SourceToolKind.CASE for role in roles for tool in role.allowed_tools)
    assert not roles[-1].allowed_tools and not roles[-1].allowed_operations


def test_role_response_rejects_a_different_format():
    with pytest.raises((EnvelopeError, ValidationError)):
        load_observed_role_response('{"schema_id":"role_response","schema_version":"unexpected_format"}')


def history_with_final_route(action, reason):
    state = initial_state()
    route = ObservedRouting(kind="routing_observed", facts=facts(state, completion_candidate=ROUTE_FACT_UNKNOWN),
                            action=action, reason=reason, agent_calls=0, steps=0)
    history = cast(ObservedRoleHistory, SimpleNamespace(
        acceptance=None, routing=route, reserved_role=None,
        execution=SimpleNamespace(execution_id="synthetic-execution"),
        events=(SimpleNamespace(observation=route),)))
    role_store = cast(SourceRoleHistoryStore, SimpleNamespace(profile=SimpleNamespace(configuration=B4)))
    return SourceRunCompletionStore(role_store, sources=None, clock=lambda: "never"), history


def test_policy_handoff_keeps_unknown_facts_and_has_no_accepted_candidate():
    decision_state, history = history_with_final_route("a7", "unknown")
    basis, assessment = decision_state._completion(history)
    assert basis == history.routing.facts.basis
    assert assessment.policy_stop.facts.completion_candidate == ROUTE_FACT_UNKNOWN
    assert assessment.candidate is None and assessment.acceptance is None


def test_router_completion_cannot_replace_independent_verification():
    decision_state, history = history_with_final_route("a6", "completion_candidate")
    with pytest.raises(ValueError, match="original verified completion"):
        decision_state._completion(history)


async def test_readonly_finish_inspector_cannot_submit_even_with_same_id():
    decision_state, _ = history_with_final_route("a7", "unknown")
    with pytest.raises(ValueError, match="read-only final inspector"):
        await decision_state.submit("synthetic-execution")


def test_failed_run_history_stays_unfinished_and_rejects_forged_completion():
    original = {"role/execution.json": b"original", "role/events/00000000.json": b"event"}
    prefix = {"role/execution.json": b"original"}
    _original_bytes(prefix, original, complete=False)
    with pytest.raises(ValueError, match="original files returned by the installed store"):
        _original_bytes(prefix, original, complete=True)
    with pytest.raises(ValueError, match="original files returned by the installed store"):
        _original_bytes({"role/execution.json": b"rewritten"}, original, complete=False)


async def test_completion_reads_history_once_and_rejects_changes(monkeypatch):
    from collections import Counter
    from contextlib import asynccontextmanager

    from workflow_plan_setup import observed_template

    from incident_platform.agents.role_settings import get_role_settings
    from incident_platform.common.content_hash import hash_bytes
    from incident_platform.common.json_bytes import write_model_json
    from incident_platform.persistence.errors import PersistenceError
    from incident_platform.persistence.roles import source_role_history_store as history_tables
    from incident_platform.persistence.roles import source_run_completion as completions
    from incident_platform.persistence.roles.role_execution_records import digest
    from incident_platform.persistence.roles.source_role_records import (
        ObservedRoleEvent,
        ObservedRoleExecution,
        ObservedRoleProfile,
    )

    _, decision_history = history_with_final_route("a7", "unknown")
    basis = decision_history.routing.facts.basis
    template = observed_template()
    profile = ObservedRoleProfile(
        schema_id=RoleRecordKind.COMPARISON_PROFILE,
        config_id="synthetic-config", config_hash="0" * 64, configuration=B4,
        roles=tuple(get_role_settings(role) for role in observed_roles()),
        orchestration=template.adaptive_policy,
        max_agent_calls=template.common_factors.acceptance.policy.max_agent_calls,
        run_limits=template.common_factors.acceptance.policy,
    )
    execution_id = "synthetic-execution"
    execution = ObservedRoleExecution(
        schema_id=RoleRecordKind.COMPARISON_RUN,
        execution_id=execution_id, service_id="sample-run-store", trace_id="synthetic-trace",
        initial_basis=basis, profile=profile, profile_hash=digest(write_model_json(profile)),
    )
    event = ObservedRoleEvent(
        schema_id=RoleRecordKind.COMPARISON_STEP, execution_id=execution_id,
        sequence=0, previous_hash=digest(write_model_json(execution)), observation=decision_history.routing,
    )
    history = ObservedRoleHistory(execution, (event,))
    role_store = SourceRoleHistoryStore(SimpleNamespace(engine=object()), service_id="sample-run-store",
                                  profile=profile, calls=None, clock=lambda: "never")
    decision_state = SourceRunCompletionStore(role_store, sources=None, clock=lambda: "never")
    _, assessment = decision_state._completion(history)
    request = completions.SourceRunCompletionRequest(
        schema_id="run_completion_request",
        command_id=execution_id, execution_id=execution_id, service_id=role_store.service_id,
        completion_hash=digest(write_model_json(event)), before=basis,
        created_at="2026-11-18T07:00:00.000Z",
    )
    raw_assessment = write_model_json(assessment)
    assert completions.RunCompletionAssessment.model_validate_json(raw_assessment) == assessment
    assert b'"schema_version"' not in raw_assessment
    change = completions.build_run_completion_change(initial_state(), request, assessment)
    assert change is not None
    assert change.decision.assessment.schema_id == RUN_COMPLETION_ASSESSMENT
    assert change.decision.assessment.artifact_hash == digest(raw_assessment)
    request_hash = digest(write_model_json(request))
    preparation = completions.SourceRunCompletionPreparation(
        schema_id="prepared_run_completion",
        command_id=execution_id, request_hash=request_hash, assessment=assessment, delta=None,
    )
    outcome = completions.SourceRunCompletionResult(
        schema_id="run_completion_result",
        command_id=execution_id, request_hash=request_hash, disposition=DECISION_NOT_FINISHED, state=None,
    )

    def row(value: BaseModel, **columns: object) -> dict[str, object]:
        raw = write_model_json(value)
        return dict(document=raw, storage_sha256=hash_bytes(raw), **columns)

    rows = {
        history_tables.role_runs.name: row(execution, execution_id=execution_id,
            run_id=basis.run_id, incident_id=basis.incident_id, state_version=basis.state_version),
        history_tables.role_run_events.name: row(event, execution_id=execution_id, sequence=0),
        completions.decision_commands.name: row(request),
        completions.decision_preparations.name: row(preparation),
        completions.decision_outcomes.name: row(outcome, disposition=DECISION_NOT_FINISHED, receipt_id=None),
    }
    queries = Counter()
    transactions = 0

    class Connection:
        async def execute(self, query):
            name = query.get_final_froms()[0].name
            queries[name] += 1
            item = rows[name]
            return SimpleNamespace(mappings=lambda: SimpleNamespace(
                one=lambda: item, all=lambda: [item], one_or_none=lambda: item,
            ))

    @asynccontextmanager
    async def transaction(_engine):
        nonlocal transactions
        transactions += 1
        yield Connection()

    monkeypatch.setattr(history_tables, "read_transaction", transaction)
    monkeypatch.setattr(completions, "read_transaction", transaction)
    before = (await role_store.inspect(execution_id), await role_store.artifacts(execution_id),
              await decision_state.artifacts(execution_id), await decision_state.outcome(execution_id))
    assert transactions == 4
    assert queries[history_tables.role_runs.name] == queries[history_tables.role_run_events.name] == 4
    queries.clear()
    transactions = 0
    assert await decision_state.read_recorded_execution(execution_id, include_completion=True) == before
    assert transactions == 1
    assert queries[history_tables.role_runs.name] == queries[history_tables.role_run_events.name] == 1

    role = rows[history_tables.role_run_events.name]
    original_role_bytes = role["document"]
    role["document"] += b"\n"
    with pytest.raises(PersistenceError):
        await decision_state.read_recorded_execution(execution_id, include_completion=True)
    role["document"] = original_role_bytes

    rows[completions.decision_preparations.name] = row(preparation.model_copy(update={
        "assessment": assessment.model_copy(update={"assessment_id": "substituted-assessment"}),
    }))
    with pytest.raises(ValueError, match="the saved result differs from the verified final decision"):
        await decision_state.read_recorded_execution(execution_id, include_completion=True)
