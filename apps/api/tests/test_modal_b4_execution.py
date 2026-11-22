"""Unsupported Modal/legacy-verifier composition: failure-path evidence only.

This test deliberately bypasses the production B4 installation rejection to prove
the unchanged owner/parser does not accept unknown effective settings. Scripted
routing facts are test controls, never an approved policy or source of authority.
"""

import pytest
import test_owned_adaptive_admission
import test_owned_role_tools
from modal_benchmark_probe import MOCK_MODEL, ModalProbe, rebind_neutral_profile
from test_adaptive_router import facts
from test_neutral_role_adoption import neutral_reply
from test_owned_adaptive_workflow import profile, transactions

from incident_platform.experiments.shared_dispatch_budget import (
    BudgetedInferenceAdapter,
    DispatchReservations,
    SharedDispatchBudget,
)
from incident_platform.output.neutral_verifier import parse_verifier_result
from incident_platform.persistence import (
    adaptive_acceptance,
    adaptive_store,
    role_episode_store,
    role_tool_store,
    terminal_sources,
)
from incident_platform.persistence.adaptive_acceptance import retained_claims
from incident_platform.persistence.adaptive_workflow import OwnedAdaptiveWorkflow


async def test_actual_modal_b4_sourceful_verifier_is_rejected_without_terminal_acceptance(monkeypatch):
    probe = ModalProbe(reply_factory=neutral_reply, model=MOCK_MODEL)
    budget = SharedDispatchBudget(
        max_calls=4, max_requested_output_tokens=4096, monotonic_deadline=1.0,
        restored=DispatchReservations(0, 0), monotonic=lambda: 0.0,
    )
    shared_adapter = BudgetedInferenceAdapter(probe, budget)
    original_profile = test_owned_adaptive_admission.neutral_profile()
    # Intentionally unsupported profile1 discriminator in a negative fixture.
    # Production b4_bridge_factory refuses this before any source/model access.
    candidate = rebind_neutral_profile(original_profile, probe)
    monkeypatch.setattr(test_owned_adaptive_admission, "neutral_profile", lambda: candidate)
    monkeypatch.setattr(test_owned_role_tools, "FakeInferenceAdapter", lambda *args, **kwargs: shared_adapter)

    def derive(state):
        planned = any(request.context.role == "planning" for request in probe.requests)
        verified = any(request.context.role == "verification" for request in probe.requests)
        return facts(state,
            retrieval_needed="true" if state.routing_metadata.retrieval_count == 0 else "false",
            plan_current="true" if planned else "false",
            verification_pending="true" if planned and not verified else "false")

    adaptive, storage, _value, _adapter, _children = await test_owned_adaptive_admission.installed(
        monkeypatch, derive=derive,
    )
    for name in ("_version", "_state", "_known"):
        monkeypatch.setattr(terminal_sources, name, getattr(role_tool_store, name))
    monkeypatch.setattr(terminal_sources, "state_source_reader", role_episode_store.state_source_reader)
    monkeypatch.setattr(adaptive_acceptance, "write_transaction", adaptive_store.write_transaction)
    transactions(monkeypatch)
    workflow = OwnedAdaptiveWorkflow(adaptive, profile(adaptive))
    await workflow.create("unsupported-modal", storage.state.run_id, storage.state.incident_id, "parent-trace")
    result = await workflow.run("unsupported-modal")
    history = result.snapshot.history
    assert result.disposition == "failed"
    assert result.assessed is result.policy is None
    assert len(probe.requests) == len(probe.wire_requests) == 4
    assert budget.reservations == DispatchReservations(4, 4096)
    assert history.provider_calls == 4 and history.handler_calls == 1
    assert "terminal_commands" not in storage.rows and "terminal_outbox" not in storage.rows
    assert history.verification_request is not None and history.verification_result is not None
    verifier = history.verification_result.result
    assert verifier.status == "completed"
    assert verifier.resolved_model == verifier.requested_model == MOCK_MODEL
    assert verifier.usage.input_tokens.value is verifier.usage.output_tokens.value is None
    assert any(setting.status == "provider_managed" for setting in verifier.effective_settings)
    with pytest.raises(ValueError, match="actual verifier settings differ"):
        parse_verifier_result(history.verification_request.request, verifier, retained_claims(history))
    assert await workflow.recover("unsupported-modal") == result
    assert len(probe.wire_requests) == 4
    assert budget.reservations == DispatchReservations(4, 4096)
