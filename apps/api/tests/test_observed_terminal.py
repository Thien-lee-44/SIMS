"""Synthetic successor invariants, not live State receipts or campaign results."""

from types import SimpleNamespace
from typing import cast

import pytest
from pydantic import ValidationError
from state_fixtures import initial_state
from test_adaptive_router import facts

from incident_platform.contracts.envelope import EnvelopeError
from incident_platform.persistence.observed_role_records import ObservedRouting, observed_roles, load_observed_role_response
from incident_platform.persistence.observed_role_journal import ObservedRoleHistory, ObservedRoleJournal
from incident_platform.persistence.observed_terminal_commands import ObservedTerminalStore
from incident_platform.experiments.observed_owned_verification import _original_bytes
from incident_platform.state.binding import bind_incident_state
from incident_platform.state.observed_terminal import (
    ObservedTerminalDecision, ObservedTerminalDelta, apply_observed_terminal,
    bind_observed_terminal, canonical_observed_terminal, load_observed_terminal_delta,
    load_observed_terminal_state,
)
from incident_platform.state.terminal import load_terminal_state


def transition(state, outcome="human_handoff"):
    basis = bind_incident_state(state)
    decision = ObservedTerminalDecision(
        decision_id="synthetic-terminal", basis=basis, outcome=outcome,
        reason="Synthetic observation-only terminal proposal.",
        assessment={"schema_id": "terminal_assessment", "schema_version": "2.0.0",
                    "assessment_id": "synthetic-assessment", "artifact_hash": basis.state_hash},
        unresolved_conflict_ids=tuple(item.conflict_id for item in state.conflicts if item.status == "unresolved"),
        mandatory_missing_information_ids=tuple(item.missing_information_id for item in state.mandatory_missing_information),
        unverified_claim_ids=(),
    )
    return ObservedTerminalDelta(
        schema_id="state_delta", schema_version="3.0.0", delta_id="synthetic-terminal",
        run_id=state.run_id, incident_id=state.incident_id,
        from_state_version=state.state_version, to_state_version=state.state_version + 1,
        before=basis, actor={"kind": "service", "actor_id": "synthetic-owner", "role": None},
        cause=decision.reason, created_at="2026-11-18T07:00:00.000Z",
        transition_rules_version="observed-terminal-state-transition-r1",
        operation="finalize_incident", decision=decision,
    )


def test_successor_retains_exact_active_basis_and_old_reader_rejects():
    state = initial_state()
    delta = transition(state)
    terminal = apply_observed_terminal(state, delta)
    raw = canonical_observed_terminal(terminal)
    assert load_observed_terminal_state(raw) == terminal
    assert load_observed_terminal_delta(canonical_observed_terminal(delta)) == delta
    assert terminal.active_basis == bind_incident_state(state)
    assert bind_observed_terminal(terminal).schema_version == "3.0.0"
    with pytest.raises((EnvelopeError, ValidationError)):
        load_terminal_state(raw)


def test_terminal_cannot_drop_or_invent_canonical_missing_items():
    state = initial_state()
    delta = transition(state)
    invented = delta.decision.model_copy(update={"mandatory_missing_information_ids": ("invented-item",)})
    with pytest.raises(ValueError, match="drop or invent"):
        apply_observed_terminal(state, delta.model_copy(update={"decision": invented}))


def test_accepted_recommendation_cannot_hide_uncertain_claim():
    delta = transition(initial_state())
    with pytest.raises(ValidationError, match="unresolved or unverified"):
        ObservedTerminalDecision.model_validate(delta.decision.model_dump() | {
            "outcome": "accepted_recommendation", "unverified_claim_ids": ["claim-uncertain"]})


def test_source_reads_do_not_authorize_state_writes_or_model_counters():
    roles = observed_roles()
    assert tuple(role.role_id for role in roles) == (
        "situation_assessment", "evidence_checking", "sop_context_retrieval", "planning", "verification")
    forbidden = {"set_sop_applicability", "set_digital_twin_context", "add_missing_information",
                 "resolve_missing_information", "increment_routing_counter"}
    assert all(not forbidden.intersection(role.allowed_operations) for role in roles)
    assert all(tool.version == "2.0.0" for role in roles for tool in role.allowed_tools)
    assert not roles[-1].allowed_tools and not roles[-1].allowed_operations


def test_role_response_old_envelope_is_not_relabelled():
    with pytest.raises((EnvelopeError, ValidationError)):
        load_observed_role_response('{"schema_id":"role_response","schema_version":"1.0.0"}')


def synthetic_terminal_history(action, reason):
    state = initial_state()
    route = ObservedRouting(kind="routing_observed", facts=facts(state, completion_candidate="unknown"),
                            action=action, reason=reason, agent_calls=0, steps=0)
    history = cast(ObservedRoleHistory, SimpleNamespace(
        acceptance=None, routing=route, pending_role=None,
        execution=SimpleNamespace(execution_id="synthetic-execution"),
        events=(SimpleNamespace(observation=route),)))
    journal = cast(ObservedRoleJournal, SimpleNamespace(profile=SimpleNamespace(configuration="B4")))
    return ObservedTerminalStore(journal, sources=None, clock=lambda: "never"), history


def test_policy_handoff_keeps_unknown_facts_and_has_no_accepted_candidate():
    terminal, history = synthetic_terminal_history("a7", "unknown")
    basis, assessment = terminal._completion(history)
    assert basis == history.routing.facts.basis
    assert assessment.policy_stop.facts.completion_candidate == "unknown"
    assert assessment.candidate is None and assessment.acceptance is None


def test_router_completion_cannot_replace_independent_verification():
    terminal, history = synthetic_terminal_history("a6", "completion_candidate")
    with pytest.raises(ValueError, match="original verified completion"):
        terminal._completion(history)


async def test_readonly_terminal_inspector_cannot_submit_even_with_same_id():
    terminal, _ = synthetic_terminal_history("a7", "unknown")
    with pytest.raises(ValueError, match="read-only terminal inspector"):
        await terminal.submit("synthetic-execution")


def test_failed_original_prefix_is_not_a_complete_or_forged_journal():
    original = {"role/execution.json": b"original", "role/events/00000000.json": b"event"}
    prefix = {"role/execution.json": b"original"}
    _original_bytes(prefix, original, complete=False)
    with pytest.raises(ValueError, match="original installed owner"):
        _original_bytes(prefix, original, complete=True)
    with pytest.raises(ValueError, match="original installed owner"):
        _original_bytes({"role/execution.json": b"rewritten"}, original, complete=False)


async def test_owned_execution_uses_one_verified_snapshot_and_rejects_tamper(monkeypatch):
    from collections import Counter
    from contextlib import asynccontextmanager

    from observed_native_fixtures import observed_template
    from incident_platform.experiments.role_configuration import freeze_role
    from incident_platform.persistence import observed_role_journal as journals
    from incident_platform.persistence import observed_terminal_commands as terminals
    from incident_platform.persistence.errors import PersistenceError
    from incident_platform.persistence.observed_role_records import (
        ObservedRoleEvent, ObservedRoleExecution, ObservedRoleProfile,
    )
    from incident_platform.persistence.records import storage_digest
    from incident_platform.persistence.role_execution_records import digest, exact_bytes

    _, fixture = synthetic_terminal_history("a7", "unknown")
    basis = fixture.routing.facts.basis
    template = observed_template()
    profile = ObservedRoleProfile(
        schema_id="owned_role_episode_profile", schema_version="5.0.0",
        config_id="synthetic-config", config_hash="0" * 64, configuration="B4",
        roles=tuple(freeze_role(role) for role in observed_roles()),
        orchestration=template.adaptive_policy,
        max_agent_calls=template.common_factors.acceptance.policy.max_agent_calls,
        bounds=template.common_factors.acceptance.policy,
    )
    execution_id = "synthetic-execution"
    execution = ObservedRoleExecution(
        schema_id="owned_role_episode_execution", schema_version="5.0.0",
        execution_id=execution_id, owner_id="synthetic-owner", trace_id="synthetic-trace",
        initial_basis=basis, profile=profile, profile_hash=digest(exact_bytes(profile)),
    )
    event = ObservedRoleEvent(
        schema_id="owned_role_episode_event", schema_version="5.0.0", execution_id=execution_id,
        sequence=0, previous_hash=digest(exact_bytes(execution)), observation=fixture.routing,
    )
    history = ObservedRoleHistory(execution, (event,))
    journal = ObservedRoleJournal(SimpleNamespace(engine=object()), owner_id="synthetic-owner",
                                  profile=profile, calls=None, clock=lambda: "never")
    terminal = ObservedTerminalStore(journal, sources=None, clock=lambda: "never")
    _, assessment = terminal._completion(history)
    request = terminals.ObservedTerminalRequest(
        schema_id="terminal_command_request", schema_version="2.0.0",
        command_id=execution_id, execution_id=execution_id, owner_id=journal.owner_id,
        completion_hash=digest(exact_bytes(event)), before=basis,
        created_at="2026-11-18T07:00:00.000Z",
    )
    request_hash = digest(exact_bytes(request))
    preparation = terminals.ObservedTerminalPreparation(
        schema_id="terminal_command_preparation", schema_version="2.0.0",
        command_id=execution_id, request_hash=request_hash, assessment=assessment, delta=None,
    )
    outcome = terminals.ObservedTerminalOutcome(
        schema_id="terminal_command_outcome", schema_version="2.0.0",
        command_id=execution_id, request_hash=request_hash, disposition="not_terminal", state=None,
    )

    def row(value, **columns):
        raw = exact_bytes(value)
        return dict(document=raw, storage_sha256=storage_digest(raw), **columns)

    rows = {
        journals.owned_role_executions.name: row(execution, execution_id=execution_id,
            run_id=basis.run_id, incident_id=basis.incident_id, state_version=basis.state_version),
        journals.owned_role_events.name: row(event, execution_id=execution_id, sequence=0),
        terminals.terminal_commands.name: row(request),
        terminals.terminal_preparations.name: row(preparation),
        terminals.terminal_outcomes.name: row(outcome, disposition="not_terminal", receipt_id=None),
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

    monkeypatch.setattr(journals, "read_transaction", transaction)
    monkeypatch.setattr(terminals, "read_transaction", transaction)
    before = (await journal.inspect(execution_id), await journal.artifacts(execution_id),
              await terminal.artifacts(execution_id), await terminal.outcome(execution_id))
    assert transactions == 4
    assert queries[journals.owned_role_executions.name] == queries[journals.owned_role_events.name] == 4
    queries.clear()
    transactions = 0
    assert await terminal.inspect_owned_execution(execution_id, include_terminal=True) == before
    assert transactions == 1
    assert queries[journals.owned_role_executions.name] == queries[journals.owned_role_events.name] == 1

    role = rows[journals.owned_role_events.name]
    original_role_bytes = role["document"]
    role["document"] += b"\n"
    with pytest.raises(PersistenceError):
        await terminal.inspect_owned_execution(execution_id, include_terminal=True)
    role["document"] = original_role_bytes

    rows[terminals.terminal_preparations.name] = row(preparation.model_copy(update={
        "assessment": assessment.model_copy(update={"assessment_id": "substituted-assessment"}),
    }))
    with pytest.raises(ValueError, match="preparation differs from owned assessment"):
        await terminal.inspect_owned_execution(execution_id, include_terminal=True)
