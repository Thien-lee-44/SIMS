"""Check how a Modal run rejects an unsupported verifier.

This test deliberately bypasses the production B4 installation rejection to prove
the run checker rejects unknown effective settings. Scripted
routing facts are test controls, never an approved policy or source of authority.
"""

import pytest
import test_adaptive_run_admission
import test_role_tool_commands
from adaptive_workflow_test_setup import build_adaptive_workflow
from modal_model_run_test_setup import MOCK_MODEL, ModalTestAdapter, rebind_neutral_profile
from test_adaptive_router import facts
from test_adaptive_workflow_recovery import profile, transactions
from test_role_archive_import import neutral_reply

from incident_platform.agents.role_ids import ROLE_PLANNING, ROLE_VERIFICATION
from incident_platform.agents.router import ROUTE_FACT_FALSE, ROUTE_FACT_TRUE
from incident_platform.experiments.runs.call_limits import (
    BudgetedInferenceAdapter,
    DispatchReservations,
    SharedDispatchBudget,
)
from incident_platform.inference.model import CALL_COMPLETED
from incident_platform.output.shared_verifier import parse_verifier_result
from incident_platform.persistence.adaptive import adaptive_run_acceptance as adaptive_acceptance
from incident_platform.persistence.adaptive import adaptive_run_store as adaptive_store
from incident_platform.persistence.adaptive.adaptive_run_acceptance import read_saved_claims
from incident_platform.persistence.adaptive.adaptive_workflow_records import B4_RESULT_FAILED
from incident_platform.persistence.decisions import final_decision_sources
from incident_platform.persistence.roles import (
    role_episode_store,
    role_tool_store,
)


async def test_actual_modal_b4_sourceful_verifier_is_rejected_without_finish_acceptance(monkeypatch):
    probe = ModalTestAdapter(reply_factory=neutral_reply, model=MOCK_MODEL)
    budget = SharedDispatchBudget(
        max_calls=4, max_requested_output_tokens=4096, monotonic_deadline=1.0,
        restored=DispatchReservations(0, 0), monotonic=lambda: 0.0,
    )
    shared_adapter = BudgetedInferenceAdapter(probe, budget)
    original_profile = test_adaptive_run_admission.neutral_profile()
    # Intentionally unsupported profile1 discriminator in a negative test data.
    # Production b4_bridge_factory refuses this before any source/model access.
    candidate = rebind_neutral_profile(original_profile, probe)
    monkeypatch.setattr(test_adaptive_run_admission, "neutral_profile", lambda: candidate)
    monkeypatch.setattr(test_role_tool_commands, "FakeInferenceAdapter", lambda *args, **kwargs: shared_adapter)

    def facts_from_state(state):
        planned = any(request.context.role == ROLE_PLANNING for request in probe.requests)
        verified = any(request.context.role == ROLE_VERIFICATION for request in probe.requests)
        return facts(state,
            retrieval_needed=ROUTE_FACT_TRUE if state.routing_metadata.retrieval_count == 0 else ROUTE_FACT_FALSE,
            plan_current=ROUTE_FACT_TRUE if planned else ROUTE_FACT_FALSE,
            waiting_for_verification=ROUTE_FACT_TRUE if planned and not verified else ROUTE_FACT_FALSE)

    adaptive, storage, _value, _adapter, _children = await test_adaptive_run_admission.installed(
        monkeypatch, facts_from_state=facts_from_state,
    )
    for name in ("read_state_row", "state_from_row", "read_observation"):
        monkeypatch.setattr(final_decision_sources, name, getattr(role_tool_store, name))
    monkeypatch.setattr(final_decision_sources, "state_source_reader", role_episode_store.state_source_reader)
    monkeypatch.setattr(adaptive_acceptance, "write_transaction", adaptive_store.write_transaction)
    transactions(monkeypatch)
    workflow = build_adaptive_workflow(adaptive, profile(adaptive))
    await workflow.create("unsupported-modal", storage.state.run_id, storage.state.incident_id, "parent-trace")
    result = await workflow.run("unsupported-modal")
    history = result.run_status.history
    assert result.disposition == B4_RESULT_FAILED
    assert result.assessed is result.policy is None
    assert len(probe.requests) == len(probe.wire_requests) == 4
    assert budget.reservations == DispatchReservations(4, 4096)
    assert history.provider_calls == 4 and history.handler_calls == 1
    assert "decision_commands" not in storage.rows and "decision_outbox" not in storage.rows
    assert history.verification_request is not None and history.verification_result is not None
    verifier = history.verification_result.result
    assert verifier.status == CALL_COMPLETED
    assert verifier.resolved_model == verifier.requested_model == MOCK_MODEL
    assert verifier.usage.input_tokens.value is verifier.usage.output_tokens.value is None
    assert any(setting.status == "provider_managed" for setting in verifier.effective_settings)
    with pytest.raises(ValueError, match="verifier settings do not match"):
        parse_verifier_result(history.verification_request.request, verifier, read_saved_claims(history))
    assert await workflow.recover("unsupported-modal") == result
    assert len(probe.wire_requests) == 4
    assert budget.reservations == DispatchReservations(4, 4096)
