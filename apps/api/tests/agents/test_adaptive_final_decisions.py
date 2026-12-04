"""Check how B4 verifies results and saves a final decision or handoff."""

import json

import pytest
from pydantic import ValidationError
from test_adaptive_workflow_recovery import sourceful
from test_role_archive_import import neutral_reply

from incident_platform.agents.role_ids import ROLE_PLANNING, ROLE_VERIFICATION
from incident_platform.contracts.claim_verdicts import CLAIM_SUPPORTED, CLAIM_UNSUPPORTED
from incident_platform.contracts.errors import violations_from_pydantic
from incident_platform.contracts.incident_reply import (
    ACCEPTED_RECOMMENDATION,
    FINAL_RECOMMENDATION,
    HUMAN_HANDOFF,
    INFORMATION_REQUIRED,
)
from incident_platform.contracts.reply_check_codes import (
    MANDATORY_INFORMATION_SCOPE_MISMATCH,
    MISSING_PROPOSED_ACTION,
)
from incident_platform.contracts.source_operations import SOP_MISSING_FACTS_TOOL
from incident_platform.inference.fake import FakeReply
from incident_platform.inference.model import (
    ROLE_INPUT_FIELD,
    InferenceRequest,
    SourceToolKind,
    ToolRequest,
)
from incident_platform.output.check_output_references import CommonSources, CommonValidation
from incident_platform.output.reference_output_context import CommonOutputContext
from incident_platform.persistence.adaptive.adaptive_run_records import RouteAdmitted
from incident_platform.persistence.decisions import final_decision_sources
from incident_platform.persistence.decisions.final_decision_records import DECISION_COMMITTED
from incident_platform.persistence.errors import DECISION_SOURCE_REJECTED, PersistenceError
from incident_platform.state.final_state import IncidentDecisionState
from incident_platform.state.model import IncidentState


@pytest.mark.parametrize("case", ["accepted", "information", "mandatory_missing", "invalid", CLAIM_UNSUPPORTED])
async def test_composed_original_candidate_controls_final_outcome(monkeypatch, case):
    missing_source = case in {"information", "mandatory_missing"}
    if missing_source:
        import test_role_tool_commands as source_setup
        from sop_evaluation_test_setup import evidence, prior_ref

        from incident_platform.sop.evaluation_sources import EvaluationInput

        original_setup = source_setup.setup
        saved = {}

        def unknown_sources(*args, **kwargs):
            reader, state, selection = original_setup([evidence({})], **kwargs)
            document = selection.model_dump(mode="json")
            for binding in document["item_bindings"]:
                if any(item["missing_information_id"] == binding["missing_information_id"]
                       for item in state["mandatory_missing_information"]):
                    # Continue the genuine source evaluation saved by the
                    # missing-information tool, never reconstruct its authority.
                    prior = next(value for value in saved["storage"].audits.values()
                                 if any(item.missing_information_id == binding["missing_information_id"]
                                        for item in value.missing_item_proposals))
                    binding.update(kind="existing", prior_evaluation=prior_ref(prior))
            return reader, state, EvaluationInput.model_validate(document)

        monkeypatch.setattr(source_setup, "setup", unknown_sources)

    def scripted(request: InferenceRequest) -> FakeReply:
        original = neutral_reply(request)
        document = json.loads(original.completion_text)
        if request.context.role == ROLE_VERIFICATION:
            for claim_check in document["claim_checks"]:
                claim_check["status"] = CLAIM_UNSUPPORTED if case == CLAIM_UNSUPPORTED else CLAIM_SUPPORTED
                claim_check["reason"] = "Scripted contract fixture, not a model quality claim check."
        else:
            delivered = json.loads(request.messages[1].content)
            scope = delivered["payload_scope"]
            if missing_source and original.tool_requests:
                original = FakeReply(completion_text=original.completion_text,
                    tool_requests=(ToolRequest(name=SOP_MISSING_FACTS_TOOL, source_kind=SourceToolKind.INCIDENT,
                        arguments_json='{"resource_id":"synthetic-sop"}'),))
            if request.context.role == ROLE_PLANNING:
                payload = document["payload"]
                payload["recommended_decision"] = "request_information" if case == "information" else "recommend_action"
                payload["outcome"] = {"status": INFORMATION_REQUIRED if case == "information" else FINAL_RECOMMENDATION,
                    "reason": "Test reason for the output check.", "operator_decision_requested": None}
                if case == "information":
                    payload["mandatory_missing_information"] = [{key: item[key] for key in (
                        "missing_information_id", "question", "required_by")} | {"evidence_ids": []}
                        for item in delivered[ROLE_INPUT_FIELD]["state"]["mandatory_missing_information"]]
                elif case != "invalid":
                    citation = scope["sop_steps"][0]
                    payload["proposed_actions"] = [{"action_id": "synthetic-action", "claim_id": "synthetic-action-claim",
                        "description": "Synthetic action only; no operational authorization.",
                        "evidence_ids": payload["assessment"]["claims"][0]["evidence_ids"],
                        "sop_refs": [{"evaluation_id": citation["evaluation"]["evaluation_id"],
                            "step_id": citation["step_ref"]["step_id"]}], "digital_twin_refs": []}]
                # The invalid reply leaves out the required action. The other reply
                # leaves out a prerequisite that the app saved.
        return FakeReply(completion_text=json.dumps(document), tool_requests=original.tool_requests)

    workflow, _created, storage, adapter = await sourceful(monkeypatch, reply_factory=scripted)
    if missing_source:
        saved["storage"] = storage
    mandatory_violations: list[set[str]] = []
    if case == "mandatory_missing":
        original_validation = final_decision_sources.validate_common_output

        def observe_validation(candidate: object, context: CommonOutputContext, *,
            sources: CommonSources, saved_state: object | None = None,
        ) -> CommonValidation:
            # Record the source check and keep its result.
            # The independent SOP applicability refusal must not mask a lost
            # mandatory-information check behind DECISION_SOURCE_REJECTED.
            result = original_validation(candidate, context, sources=sources, saved_state=saved_state)
            mandatory_violations.append({violation.code for violation in result.violations})
            return result

        monkeypatch.setattr(final_decision_sources, "validate_common_output", observe_validation)
    if case in {"mandatory_missing", "invalid"}:
        error_type = PersistenceError if case == "mandatory_missing" else ValidationError
        with pytest.raises(error_type) as rejected:
            await workflow.run("workflow")
        if case == "mandatory_missing":
            assert rejected.value.code == DECISION_SOURCE_REJECTED
            assert [item.missing_information_id for item in storage.state.mandatory_missing_information] == ["missing-req-boolean"]
        else:
            assert MISSING_PROPOSED_ACTION in {error.code for error in violations_from_pydantic(rejected.value)}
        run_status = await workflow.inspect("workflow")
        assert run_status.history.step_to_finish is run_status.history.completion is None
        assert isinstance(storage.state, IncidentState)
        assert not storage.rows.get("decision_commands") and not storage.rows.get("decision_outbox")
        assert all(request.context.role != ROLE_VERIFICATION for request in adapter.received)
        assert not any(isinstance(event.observation, RouteAdmitted) and event.observation.action in {"a5", "a6", "a7"}
                       for event in run_status.history.events)
        count = len(adapter.received)
        assert count == run_status.history.provider_calls == 3
        recovered = await workflow.recover("workflow")
        assert recovered.disposition == "ready" and recovered.run_status == run_status
        with pytest.raises(error_type):
            await workflow.run("workflow")
        assert await workflow.inspect("workflow") == run_status
        assert len(adapter.received) == count
        if case == "mandatory_missing":
            required = {MANDATORY_INFORMATION_SCOPE_MISMATCH, "FINAL_WITH_OPEN_STATE_ITEMS"}
            assert mandatory_violations and all(required <= codes for codes in mandatory_violations)
        return
    result = await workflow.run("workflow")
    history = result.run_status.history
    assert result.policy is None
    verifier_calls = [request for request in adapter.received if request.context.role == ROLE_VERIFICATION]
    assert len(verifier_calls) == int(case in {"accepted", "information", "unsupported"})
    assert history.provider_calls == len(adapter.received)
    if case in {"accepted", "unsupported"}:
        assert result.disposition == "finished_after_review"
        assert result.assessed.disposition == DECISION_COMMITTED
        assert isinstance(storage.state, IncidentDecisionState)
        assert storage.state.final_decision.outcome == (ACCEPTED_RECOMMENDATION if case == "accepted" else HUMAN_HANDOFF)
        assert storage.state.active_basis == history.basis
        assert storage.state.state_version == history.basis.state_version + 1
        assert len(storage.rows["decision_outbox"]) == 1
    else:
        assert isinstance(storage.state, IncidentState)
        assert not storage.rows.get("decision_outbox")
        assert result.disposition == "unfinished"
        assert [item.missing_information_id for item in storage.state.mandatory_missing_information] == ["missing-req-boolean"]
        assert any(receipt.delta.changes[0].op == "add_missing_information"
                   for receipt in storage.receipts.values())
        assert history.completion.completed.acceptance.outcome == INFORMATION_REQUIRED
    finish_routes = [event.observation for event in history.events
                       if isinstance(event.observation, RouteAdmitted) and event.observation.action in {"a6", "a7"}]
    assert [route.action for route in finish_routes] == (["a6"] if case in {"accepted", "unsupported"} else [])
    count = len(adapter.received)
    assert await workflow.recover("workflow") == result
    assert await workflow.run("workflow") == result
    assert len(adapter.received) == count
