"""#128 opt-in B4 bridge reuses the owned workflow, not another runner."""

from dataclasses import replace

import pytest
from test_owned_adaptive_workflow import sourceful

from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.experiments.adaptive_bridge import B4OwnedWorkflowBridge
from incident_platform.experiments.b4_common_usage import inspect_b4_common_usage
from incident_platform.experiments.b4_native_archive import (
    _original_terminal_documents,
    _require_assessed_completion_decision,
)
from incident_platform.inference.model import Measurement
from incident_platform.persistence.adaptive_measurement import inspect_adaptive_observed_usage
from incident_platform.persistence.errors import CommitOutcomeUnknown
from incident_platform.persistence.policy_handoff_records import PolicyHandoffOutcome
from incident_platform.persistence.terminal_records import TerminalCommandOutcome


@pytest.mark.asyncio
async def test_original_owned_state2_run_and_restart_are_not_redispatched(
    monkeypatch,
) -> None:
    workflow, created, _storage, adapter = await sourceful(monkeypatch)
    bridge = B4OwnedWorkflowBridge(workflow, workflow.profile.adaptive.episode)

    assert bridge.preflight().status == "shared_resources_equal"
    original = await bridge.inspect("workflow")
    assert original == created
    assert await bridge.create(
        "workflow",
        created.execution.initial_basis.run_id,
        created.execution.initial_basis.incident_id,
        created.execution.trace_id,
    ) == created
    assert not adapter.received

    result = await bridge.run("workflow")
    assert result.disposition == "assessed_terminal"
    assert result.assessed is not None
    assert result.assessed.disposition == "committed"
    count = len(adapter.received)
    assert count == result.snapshot.history.provider_calls and count > 0
    assert await bridge.recover("workflow") == result
    assert len(adapter.received) == count

    observed = await bridge.recover_observed("workflow")
    assert observed.parity.status == "shared_resources_equal"
    assert observed.result == result
    assert observed.audit.workflow_id == "workflow"
    assert observed.audit.routing.execution_id == created.execution.adaptive_execution_id
    assert observed.audit.workflow_disposition == "assessed_terminal"
    original_outcomes = _original_terminal_documents(observed)
    assert tuple(original_outcomes) == ("assessed-outcome.json",)
    assert TerminalCommandOutcome.model_validate(
        strict_json_loads(original_outcomes["assessed-outcome.json"])
    ) == result.assessed
    _require_assessed_completion_decision(result.snapshot.history, result.assessed)
    assert result.assessed.state is not None
    original_decision = result.assessed.state.terminal
    changed = (
        "human_handoff"
        if original_decision.outcome == "accepted_recommendation"
        else "accepted_recommendation"
    )
    changed_decision = original_decision.model_copy(
        update={"outcome": changed, "unverified_claim_ids": ()}
    )
    changed_state = result.assessed.state.model_copy(
        update={"terminal": changed_decision}
    )
    corrupted = result.assessed.model_copy(update={"state": changed_state})
    with pytest.raises(ValueError, match="differs from original parent completion"):
        _require_assessed_completion_decision(result.snapshot.history, corrupted)
    with pytest.raises(ValueError, match="differs from original parent completion"):
        _original_terminal_documents(
            replace(observed, result=replace(result, assessed=corrupted))
        )
    with pytest.raises(ValueError, match="requires its original owner result"):
        _original_terminal_documents(
            replace(observed, result=replace(result, assessed=None))
        )
    terminal = observed.terminal_lineage
    assert terminal is not None and terminal.lane == "assessed"
    assert terminal.route_action == "a6"
    assert terminal.terminal_command_id == observed.audit.terminal.command_id
    assert terminal.terminal_state.state_version == terminal.active_basis.state_version + 1
    assert terminal.evidence_ids == observed.audit.terminal.evidence_ids
    assert terminal.sop_evaluation_ids == observed.audit.terminal.sop_evaluation_ids
    assert terminal.dt_context_ids == observed.audit.terminal.dt_context_ids
    original_actions = observed.action_inventory
    assert original_actions.parent_trace_id == created.execution.trace_id
    assert original_actions.decision_ids == tuple(
        decision.decision_id for decision in observed.audit.routing.decisions
    )
    assert original_actions.terminal_trace_status == "owner_result_only"
    assert original_actions.routing_trace_status == "journal_only"
    assert not original_actions.missing_child_histories
    assert original_actions.captured_event_count > 0
    assert any(capture.origin == "verifier" for capture in original_actions.captures)
    assert original_actions.source_tool_reservations == (
        original_actions.source_tool_observations
    )
    common = inspect_b4_common_usage(observed)
    assert common.publication_status == "engineering_only"
    assert common.usage.llm_calls.value == result.snapshot.history.provider_calls
    assert common.usage.tool_calls.value == original_actions.source_tool_observations
    assert common.usage.retrieval_calls.value == result.snapshot.history.handler_calls
    assert common.routing_retrieval_admissions == observed.audit.routing.retrieval_admissions
    assert all(
        event.trace_id == capture.trace_id
        for capture in original_actions.captures
        for event in capture.events
    )
    assert observed.audit.routing.episodes
    assert all(episode.child_history_available for episode in observed.audit.routing.episodes)
    verifier = result.snapshot.history.verification_result
    assert verifier is not None
    assert sum(
        episode.provider_calls for episode in observed.audit.routing.episodes
        if episode.provider_calls is not None
    ) + int(verifier.result.adapter_invoked) == result.snapshot.history.provider_calls
    assert sum(
        episode.handler_calls for episode in observed.audit.routing.episodes
        if episode.handler_calls is not None
    ) == result.snapshot.history.handler_calls
    totals = observed.child_usage
    assert totals.child_count == totals.available_child_histories == len(
        observed.audit.routing.episodes
    )
    assert totals.provider_calls.value == (
        result.snapshot.history.provider_calls - int(verifier.result.adapter_invoked)
    )
    assert observed.observed_usage.verifier_calls.value == int(verifier.result.adapter_invoked)
    assert observed.observed_usage.provider_calls.value == result.snapshot.history.provider_calls
    with pytest.raises(ValueError, match="original owner totals"):
        inspect_adaptive_observed_usage(
            result.snapshot.history,
            replace(totals, provider_calls=Measurement.reported(999)),
        )
    assert totals.handler_calls.value == result.snapshot.history.handler_calls
    assert totals.provider_cost.availability == "unavailable"
    assert (await bridge.recover_observed("workflow")).child_usage == totals
    assert (await bridge.run_observed("workflow")).audit == observed.audit
    assert len(adapter.received) == count


@pytest.mark.asyncio
async def test_observed_policy_stop_has_no_child_calls_and_recovery_is_read_only(
    monkeypatch,
) -> None:
    from test_owned_adaptive_workflow import profile, transactions
    from test_policy_handoff import setup

    from incident_platform.persistence.adaptive_workflow import OwnedAdaptiveWorkflow

    _command, _selector, owner, adapter, _db, storage, _transaction = await setup(
        monkeypatch
    )
    transactions(monkeypatch)
    workflow = OwnedAdaptiveWorkflow(owner.adaptive, profile(owner.adaptive))
    await workflow.create(
        "workflow", storage.state.run_id, storage.state.incident_id, "parent-trace"
    )
    bridge = B4OwnedWorkflowBridge(workflow, workflow.profile.adaptive.episode)

    observed = await bridge.run_observed("workflow")
    assert observed.audit.workflow_disposition == "policy_terminal"
    original_outcomes = _original_terminal_documents(observed)
    assert tuple(original_outcomes) == ("policy-outcome.json",)
    assert PolicyHandoffOutcome.model_validate(
        strict_json_loads(original_outcomes["policy-outcome.json"])
    ) == observed.result.policy
    with pytest.raises(ValueError, match="requires its original owner result"):
        _original_terminal_documents(
            replace(observed, result=replace(observed.result, policy=None))
        )
    terminal = observed.terminal_lineage
    assert terminal is not None and terminal.lane == "policy"
    assert terminal.route_action == "a7" and terminal.route_reason == "unknown"
    assert terminal.terminal_state.state_version == terminal.active_basis.state_version + 1
    assert terminal.terminal_command_id == observed.audit.terminal.command_id
    assert terminal.unresolved_conflict_ids == observed.audit.terminal.unresolved_conflict_ids
    assert observed.audit.terminal.state is not None
    assert observed.audit.routing.episodes == ()
    assert observed.child_usage.child_count == 0
    assert observed.child_usage.provider_calls.value == 0
    assert observed.child_usage.input_tokens.value == 0
    assert observed.child_usage.provider_cost.availability == "unavailable"
    assert observed.action_inventory.captures == ()
    assert observed.action_inventory.terminal_trace_status == "owner_result_only"
    assert observed.action_inventory.routing_trace_status == "journal_only"
    assert observed.action_inventory.captured_event_count == 0
    common = inspect_b4_common_usage(observed)
    assert common.usage.agent_calls.value == 0
    assert common.usage.llm_calls.value == 0
    assert common.usage.tool_calls.value == 0
    assert common.usage.retrieval_calls.value == 0
    assert common.usage.provider_cost.availability == "unavailable"
    assert observed.observed_usage.verifier_calls.value == 0
    assert observed.observed_usage.provider_calls.value == 0
    assert observed.observed_usage.input_tokens.value == 0
    assert await bridge.recover_observed("workflow") == observed
    assert not adapter.received


@pytest.mark.asyncio
async def test_bridge_installation_cannot_be_rebound_after_preflight(monkeypatch) -> None:
    workflow, _created, _storage, adapter = await sourceful(monkeypatch)
    bridge = B4OwnedWorkflowBridge(workflow, workflow.profile.adaptive.episode)

    with pytest.raises(ValueError, match="dependencies are immutable"):
        bridge._workflow = workflow
    with pytest.raises(ValueError, match="dependencies are immutable"):
        bridge._b3_roles = workflow.profile.adaptive.episode
    assert bridge.preflight().status == "shared_resources_equal"
    assert not adapter.received


@pytest.mark.asyncio
async def test_mismatched_tool_policy_is_rejected_before_routing(monkeypatch) -> None:
    workflow, created, _storage, adapter = await sourceful(monkeypatch)
    reference = workflow.profile.adaptive.episode
    changed_tool = reference.tool_policy.model_copy(
        update={"allowlist_version": "unmatched-policy"}
    )
    unmatched_b3 = reference.model_copy(update={"tool_policy": changed_tool})
    bridge = B4OwnedWorkflowBridge(workflow, unmatched_b3)

    assert bridge.preflight().status == "not_comparable"
    assert "tool_policy" in bridge.preflight().mismatched_fields
    with pytest.raises(ValueError, match="not comparable"):
        await bridge.run("workflow")
    assert (await workflow.inspect("workflow")) == created
    assert not adapter.received


@pytest.mark.asyncio
async def test_pending_owner_reservation_is_not_claimed_or_retried(
    monkeypatch,
) -> None:
    workflow, created, _storage, adapter = await sourceful(monkeypatch)
    bridge = B4OwnedWorkflowBridge(workflow, workflow.profile.adaptive.episode)
    await workflow.adaptive.route(created.execution.adaptive_execution_id)

    with pytest.raises(CommitOutcomeUnknown):
        await bridge.run("workflow")
    with pytest.raises(CommitOutcomeUnknown):
        await bridge.recover("workflow")
    assert not adapter.received
