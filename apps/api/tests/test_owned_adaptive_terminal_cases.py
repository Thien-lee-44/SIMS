"""Composed B4 acceptance cases with owned transaction doubles, never model/PG evidence."""

import json

import pytest
from pydantic import ValidationError
from test_neutral_role_adoption import neutral_reply
from test_owned_adaptive_workflow import sourceful

from incident_platform.contracts.errors import violations_from_pydantic
from incident_platform.inference.fake import FakeReply
from incident_platform.inference.model import InferenceRequest, ToolRequest
from incident_platform.output.common_context import CommonOutputContext
from incident_platform.output.common_validator import CommonSources, CommonValidation
from incident_platform.persistence import terminal_sources
from incident_platform.persistence.adaptive_records import RouteAdmitted
from incident_platform.persistence.errors import PersistenceError
from incident_platform.state.model import IncidentState
from incident_platform.state.terminal import TerminalState


@pytest.mark.parametrize("case", ["accepted", "information", "mandatory_missing", "invalid", "unsupported"])
async def test_composed_original_candidate_controls_terminal_outcome(monkeypatch, case):
    missing_source = case in {"information", "mandatory_missing"}
    if missing_source:
        import test_owned_role_tools as source_fixture
        from sop_engine_fixtures import evidence, prior_ref

        from incident_platform.sop.evaluation_sources import EvaluationInput

        original_setup = source_fixture.setup
        retained = {}

        def unknown_sources(*args, **kwargs):
            reader, state, selection = original_setup([evidence({})], **kwargs)
            document = selection.model_dump(mode="json")
            for binding in document["item_bindings"]:
                if any(item["missing_information_id"] == binding["missing_information_id"]
                       for item in state["mandatory_missing_information"]):
                    # Continue the genuine source evaluation retained by the
                    # missing-information tool, never reconstruct its authority.
                    prior = next(value for value in retained["storage"].audits.values()
                                 if any(item.missing_information_id == binding["missing_information_id"]
                                        for item in value.missing_item_proposals))
                    binding.update(kind="existing", prior_evaluation=prior_ref(prior))
            return reader, state, EvaluationInput.model_validate(document)

        monkeypatch.setattr(source_fixture, "setup", unknown_sources)

    def scripted(request: InferenceRequest) -> FakeReply:
        original = neutral_reply(request)
        document = json.loads(original.completion_text)
        if request.context.role == "verification":
            for judgment in document["judgments"]:
                judgment["status"] = "unsupported" if case == "unsupported" else "supported"
                judgment["reason"] = "Scripted contract fixture, not a model quality judgment."
        else:
            delivered = json.loads(request.messages[1].content)
            scope = delivered["payload_scope"]
            if missing_source and original.tool_requests:
                original = FakeReply(completion_text=original.completion_text,
                    tool_requests=(ToolRequest(name="source.sop.missing", version="1.0.0",
                        arguments_json='{"resource_id":"synthetic-sop"}'),))
            if request.context.role == "planning":
                payload = document["payload"]
                payload["recommended_decision"] = "request_information" if case == "information" else "recommend_action"
                payload["terminal"] = {"status": "information_required" if case == "information" else "final_recommendation",
                    "reason": "Synthetic acceptance boundary fixture.", "operator_decision_requested": None}
                if case == "information":
                    payload["mandatory_missing_information"] = [{key: item[key] for key in (
                        "missing_information_id", "question", "required_by")} | {"evidence_ids": []}
                        for item in delivered["projection"]["state"]["mandatory_missing_information"]]
                elif case != "invalid":
                    citation = scope["sop_steps"][0]
                    payload["proposed_actions"] = [{"action_id": "synthetic-action", "claim_id": "synthetic-action-claim",
                        "description": "Synthetic action only; no operational authorization.",
                        "evidence_ids": payload["assessment"]["claims"][0]["evidence_ids"],
                        "sop_refs": [{"evaluation_id": citation["evaluation"]["evaluation_id"],
                            "step_id": citation["step_ref"]["step_id"]}], "digital_twin_refs": []}]
                # Invalid deliberately omits the required action. Mandatory-
                # missing deliberately omits a genuinely retained prerequisite.
        return FakeReply(completion_text=json.dumps(document), tool_requests=original.tool_requests)

    workflow, _created, storage, adapter = await sourceful(monkeypatch, reply_factory=scripted)
    if missing_source:
        retained["storage"] = storage
    mandatory_violations: list[set[str]] = []
    if case == "mandatory_missing":
        original_validation = terminal_sources.validate_common_output

        def observe_validation(candidate: object, context: CommonOutputContext, *,
            sources: CommonSources, retained_state: object | None = None,
        ) -> CommonValidation:
            # Observe the real live source gate without changing its result.
            # The independent SOP applicability refusal must not mask a lost
            # mandatory-information check behind TERMINAL_SOURCE_REJECTED.
            result = original_validation(candidate, context, sources=sources, retained_state=retained_state)
            mandatory_violations.append({violation.code for violation in result.violations})
            return result

        monkeypatch.setattr(terminal_sources, "validate_common_output", observe_validation)
    if case in {"mandatory_missing", "invalid"}:
        error_type = PersistenceError if case == "mandatory_missing" else ValidationError
        with pytest.raises(error_type) as rejected:
            await workflow.run("workflow")
        if case == "mandatory_missing":
            assert rejected.value.code == "TERMINAL_SOURCE_REJECTED"
            assert [item.missing_information_id for item in storage.state.mandatory_missing_information] == ["missing-req-boolean"]
        else:
            assert "MISSING_PROPOSED_ACTION" in {error.code for error in violations_from_pydantic(rejected.value)}
        snapshot = await workflow.inspect("workflow")
        assert snapshot.history.pending is snapshot.history.completion is None
        assert isinstance(storage.state, IncidentState)
        assert not storage.rows.get("terminal_commands") and not storage.rows.get("terminal_outbox")
        assert all(request.context.role != "verification" for request in adapter.received)
        assert not any(isinstance(event.observation, RouteAdmitted) and event.observation.action in {"a5", "a6", "a7"}
                       for event in snapshot.history.events)
        count = len(adapter.received)
        assert count == snapshot.history.provider_calls == 3
        recovered = await workflow.recover("workflow")
        assert recovered.disposition == "ready" and recovered.snapshot == snapshot
        with pytest.raises(error_type):
            await workflow.run("workflow")
        assert await workflow.inspect("workflow") == snapshot
        assert len(adapter.received) == count
        if case == "mandatory_missing":
            required = {"MANDATORY_INFORMATION_SCOPE_MISMATCH", "FINAL_WITH_RETAINED_UNRESOLVED"}
            assert mandatory_violations and all(required <= codes for codes in mandatory_violations)
        return
    result = await workflow.run("workflow")
    history = result.snapshot.history
    assert result.policy is None
    verifier_calls = [request for request in adapter.received if request.context.role == "verification"]
    assert len(verifier_calls) == int(case in {"accepted", "information", "unsupported"})
    assert history.provider_calls == len(adapter.received)
    if case in {"accepted", "unsupported"}:
        assert result.disposition == "assessed_terminal"
        assert result.assessed.disposition == "committed"
        assert isinstance(storage.state, TerminalState)
        assert storage.state.terminal.outcome == ("accepted_recommendation" if case == "accepted" else "human_handoff")
        assert storage.state.active_basis == history.basis
        assert storage.state.state_version == history.basis.state_version + 1
        assert len(storage.rows["terminal_outbox"]) == 1
    else:
        assert isinstance(storage.state, IncidentState)
        assert not storage.rows.get("terminal_outbox")
        assert result.disposition == "nonterminal"
        assert [item.missing_information_id for item in storage.state.mandatory_missing_information] == ["missing-req-boolean"]
        assert any(receipt.delta.changes[0].op == "add_missing_information"
                   for receipt in storage.receipts.values())
        assert history.completion.completed.acceptance.outcome == "information_required"
    terminal_routes = [event.observation for event in history.events
                       if isinstance(event.observation, RouteAdmitted) and event.observation.action in {"a6", "a7"}]
    assert [route.action for route in terminal_routes] == (["a6"] if case in {"accepted", "unsupported"} else [])
    count = len(adapter.received)
    assert await workflow.recover("workflow") == result
    assert await workflow.run("workflow") == result
    assert len(adapter.received) == count
