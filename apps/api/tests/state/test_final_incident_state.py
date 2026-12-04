"""Check how final decisions and operator reviews fit the incident history."""

import json
from dataclasses import replace
from hashlib import sha256

import pytest
from incident_state_test_data import fire_history, initial_state
from output_test_data import CurrentEvaluations, make_test_output
from pydantic import ValidationError
from test_full_output_acceptance import SyntheticAssessor
from test_shared_output_acceptance import Assessor, policy

from incident_platform.contracts.envelope import EnvelopeError
from incident_platform.contracts.incident_reply import (
    ACCEPTED_RECOMMENDATION,
    HUMAN_HANDOFF,
    INFORMATION_REQUIRED,
)
from incident_platform.output.acceptance import ACCEPTANCE_FAILED, ACCEPTANCE_REJECTED
from incident_platform.output.check_output_references import CommonSources
from incident_platform.output.final_decision import (
    DecisionAssessment,
    DecisionReviewSetup,
    decision_assessment_json_bytes,
    prepare_decision_with_state_review,
    prepare_final_decision_with_review,
)
from incident_platform.output.policy import AcceptancePolicyBundle
from incident_platform.output.reference_acceptance import CommonAcceptanceBinding
from incident_platform.output.reference_output_context import CommonOutputContext
from incident_platform.state.binding import (
    StateBindingValidationError,
    bind_incident_state,
    parse_state_binding,
)
from incident_platform.state.final_state import (
    DECISION_ASSESSMENT,
    IncidentDecisionChange,
    OperatorAudit,
    bind_incident_decision_state,
    decision_hash,
    decision_record_json_bytes,
    load_incident_decision_change,
    load_incident_decision_state,
)
from incident_platform.state.finish_incident import apply_incident_decision_change, replay_lifecycle
from incident_platform.state.loader import (
    IncidentStateValidationError,
    load_incident_state_json,
    parse_incident_state,
)


def full_binding(value, assessor=None):
    bundle = AcceptancePolicyBundle(
        schema_id="state_output_policy",
        policy=value.context.policy,
        assessor=policy().assessor,
        assessor_timeout_ms=1000,
        handoff_decision_requested=value.context.handoff_decision_requested,
    )
    return DecisionReviewSetup(
        bundle,
        bundle.assessor,
        assessor or SyntheticAssessor(),
        value.sources,
        evaluations=CurrentEvaluations(value),
    )


def decision_change(state, decision):
    return IncidentDecisionChange(
        schema_id="incident_decision_change",
        delta_id="finalize-1",
        run_id=state.run_id,
        incident_id=state.incident_id,
        from_state_version=state.state_version,
        to_state_version=state.state_version + 1,
        before=bind_incident_state(state),
        actor={"kind": "service", "actor_id": "synthetic-final-controller", "role": None},
        cause="Synthetic final proposal only.",
        created_at="2026-10-25T07:00:00.000Z",
        change_rule="record_incident_decision",
        change={"operation": "finalize_incident", "decision": decision},
    )


async def prepared(version=2, status="supported", mutation=None):
    value = make_test_output()
    if mutation is not None:
        mutation(value)
    state = parse_incident_state(value.state)
    if version == 2:
        assessor = SyntheticAssessor() if status == "supported" else Assessor(status)
        result = await prepare_decision_with_state_review(
            value.output,
            state,
            value.context,
            binding=full_binding(value, assessor),
            assessment_id="assessment-1",
            decision_id="decision-1",
            reason="Synthetic final proposal only.",
        )
    else:
        value.output.update(schema_id="output_with_context", raw_source_findings=[])
        bundle = policy()
        context = CommonOutputContext(
            schema_id="output_context",
            **value.context.model_dump(exclude={"policy", "handoff_decision_requested"}),
            bundle=bundle,
        )
        binding = CommonAcceptanceBinding(
            bundle,
            bundle.assessor,
            Assessor(status),
            CommonSources(
                state_sources=value.sources, state_evaluation_reader=CurrentEvaluations(value)
            ),
        )
        result = await prepare_final_decision_with_review(
            value.output,
            state,
            context,
            binding=binding,
            assessment_id="assessment-1",
            decision_id="decision-1",
            reason="Synthetic final proposal only.",
        )
    return value, state, result


@pytest.mark.asyncio
@pytest.mark.parametrize("version", [2, 3])
@pytest.mark.parametrize("status", ["supported", "unsupported", "uncertain"])
async def test_real_shared_acceptance_prepares_exact_historical_finish(version, status):
    _, state, result = await prepared(version, status)
    assert result.decision is not None and result.assessment is not None
    expected = ACCEPTED_RECOMMENDATION if status == "supported" else HUMAN_HANDOFF
    assert result.decision.outcome == expected
    assert result.assessment.observation.context.basis.state == bind_incident_state(state)
    if status != "supported":
        assert result.assessment.observation.output is None and result.decision.unverified_claim_ids
    delta = decision_change(state, result.decision)
    decision_state = apply_incident_decision_change(state, delta)
    assert decision_state.state_version == state.state_version + 1
    assert decision_state.active_basis == result.decision.basis == bind_incident_state(state)
    assert load_incident_decision_state(decision_record_json_bytes(decision_state)) == decision_state
    assert load_incident_decision_change(decision_record_json_bytes(delta)) == delta
    assert (
        DecisionAssessment.model_validate_json(decision_assessment_json_bytes(result.assessment))
        == result.assessment
    )
    with pytest.raises(IncidentStateValidationError):
        load_incident_state_json(decision_record_json_bytes(decision_state))
    with pytest.raises(StateBindingValidationError):
        parse_state_binding(bind_incident_decision_state(decision_state))


@pytest.mark.asyncio
@pytest.mark.parametrize("version", [2, 3])
@pytest.mark.parametrize("decision", ["request_information", "invalid"])
async def test_unfinished_and_invalid_candidates_never_finalize(version, decision):
    def mutation(value):
        if decision == "invalid":
            value.output["proposed_actions"][0]["sop_refs"] = []
        else:
            from test_full_output_validation import valid_case

            replacement = valid_case("saved_missing_items")
            value.output, value.context, value.state, value.sources = (
                replacement.output,
                replacement.context,
                replacement.state,
                replacement.sources,
            )

    _, _, result = await prepared(version, mutation=mutation)
    assert result.result.outcome == (
        "rejected" if decision == "invalid" else INFORMATION_REQUIRED
    )
    assert result.assessment is result.decision is None


@pytest.mark.asyncio
@pytest.mark.parametrize("decision", ["accept", "reject", "revise"])
async def test_operator_audit_never_overwrites_original_acceptance(decision):
    _, state, result = await prepared()
    original = apply_incident_decision_change(state, decision_change(state, result.decision))
    audit = OperatorAudit(
        schema_id="operator_decision_audit",
        audit_id="audit-1",
        before=bind_incident_decision_state(original),
        decision_id=original.final_decision.decision_id,
        actor_id="synthetic-operator",
        authorization_id="synthetic-installed-authorization",
        authorization_source="sample-grant-source",
        authorization_policy_version="allow_operator_review",
        decision=decision,
        reason="Synthetic historical audit only.",
        created_at="2026-10-25T07:01:00.000Z",
        proposed_revision=None
        if decision != "revise"
        else {
            "schema_id": "state_output",
            "artifact_hash": decision_hash(original),
        },
    )
    delta = IncidentDecisionChange(
        schema_id="incident_decision_change",
        delta_id="operator-1",
        run_id=state.run_id,
        incident_id=state.incident_id,
        from_state_version=original.state_version,
        to_state_version=original.state_version + 1,
        before=bind_incident_decision_state(original),
        actor={"kind": "operator", "actor_id": audit.actor_id, "role": None},
        cause=audit.reason,
        created_at=audit.created_at,
        change_rule="record_incident_decision",
        change={"operation": "record_operator_decision", "audit": audit},
    )
    after = apply_incident_decision_change(original, delta)
    assert after.final_decision == original.final_decision and after.active_basis == original.active_basis
    assert after.operator_audits[0].artifact_hash == decision_hash(audit)
    assert after.state_version == original.state_version + 1
    with pytest.raises(ValueError):
        apply_incident_decision_change(after, delta)
    wrong_audit = audit.model_copy(update={"decision_id": "different-original-decision"})
    wrong_delta = delta.model_copy(
        update={"change": delta.change.model_copy(update={"audit": wrong_audit})}
    )
    with pytest.raises(ValueError, match="different original final decision"):
        apply_incident_decision_change(original, wrong_delta)
    for bad in (
        audit.model_copy(update={"proposed_revision": None})
        if decision == "revise"
        else audit.model_copy(update={"decision": "revise"}),
        audit.model_copy(update={"authorization_source": ""}),
    ):
        with pytest.raises(ValidationError):
            OperatorAudit.model_validate(bad)


@pytest.mark.asyncio
async def test_final_decision_keeps_all_earlier_state_changes():
    from incident_platform.state import replay_state_deltas
    from incident_platform.state.final_state import DecisionAssessmentRef, FinalDecision

    root, prefix = initial_state(), fire_history()
    active = replay_state_deltas(root, prefix).state
    # Pure replay uses an explicitly synthetic historical decision reference; it
    # treats this claim as an inspection of the saved decision.
    reference = DecisionAssessmentRef(
        schema_id=DECISION_ASSESSMENT,
        assessment_id="historical-synthetic-assessment",
        artifact_hash={
            "value": "a" * 64,
            "hash_algorithm": "sha-256",
            "json_format": "rfc8785",
        },
    )
    decision = FinalDecision(
        decision_id="historical-decision",
        basis=bind_incident_state(active),
        outcome="human_handoff",
        reason="Historical reconstruction only.",
        assessment=reference,
        unresolved_conflict_ids=tuple(
            c.conflict_id for c in active.conflicts if c.status == "unresolved"
        ),
        mandatory_missing_information_ids=tuple(
            m.missing_information_id for m in active.mandatory_missing_information
        ),
        unverified_claim_ids=(),
    )
    delta = decision_change(active, decision)
    expected = apply_incident_decision_change(active, delta)
    assert replay_lifecycle(root, [*prefix, delta]) == expected
    assert replay_lifecycle(root, prefix) == active
    assert replay_lifecycle(active, [delta]) == expected  # The caller supplies the saved starting state.
    for bad in (
        [*prefix, delta, delta],
        [*prefix[:-1], delta],
        [*reversed(prefix), delta],
        [
            *prefix,
            delta,
            prefix[-1].model_copy(
                update={
                    "delta_id": "after-final",
                    "from_state_version": expected.state_version,
                    "to_state_version": expected.state_version + 1,
                }
            ),
        ],
    ):
        with pytest.raises(ValueError):
            replay_lifecycle(root, bad)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mutation",
    [
        "scope",
        "basis",
        "version",
        "audit_count",
        "decision_basis",
        "unsupported",
        "missing",
        "extra",
    ],
)
async def test_decision_records_reject_rebinding_or_unchecked_mutation(mutation):
    _, active, result = await prepared()
    delta = decision_change(active, result.decision)
    decision_state = apply_incident_decision_change(active, delta)
    document = decision_state.model_dump(mode="json")
    if mutation == "scope":
        document["run_id"] = "other-run"
    elif mutation == "basis":
        document["active_basis"]["schema_version"] = "unexpected_format"
    elif mutation == "version":
        document["schema_version"] = "unexpected_format"
    elif mutation == "audit_count":
        document["state_version"] += 1
    elif mutation == "decision_basis":
        document["final_decision"]["basis"]["state_version"] += 1
    elif mutation == "unsupported":
        document["final_decision"]["unverified_claim_ids"] = ["unsupported-claim"]
    elif mutation == "missing":
        del document["final_decision"]["assessment"]
    else:
        document["active"] = True
    with pytest.raises((EnvelopeError, ValidationError)):
        load_incident_decision_state(json.dumps(document))
    with pytest.raises(ValueError):
        apply_incident_decision_change(decision_state, delta)


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["scope", "actor", "revision", "basis", "rules", "adjacent"])
async def test_final_state_change_rejects_forged_or_old_format_data(operation):
    _, active, result = await prepared()
    delta = decision_change(active, result.decision)
    doc = delta.model_dump(mode="json")
    if operation == "scope":
        doc["incident_id"] = "other"
    elif operation == "actor":
        doc["actor"]["kind"] = "agent"
    elif operation == "revision":
        doc["change"]["decision"]["outcome"] = "failed"
    elif operation == "basis":
        doc["change"]["decision"]["basis"]["state_hash"]["value"] = "b" * 64
    elif operation == "rules":
        doc["change_rule"] = "unknown_finish_rule"
    else:
        doc["to_state_version"] += 1
    with pytest.raises((EnvelopeError, ValidationError)):
        IncidentDecisionChange.model_validate(doc)


@pytest.mark.asyncio
async def test_original_and_decision_hashes_remain_distinct_and_exact():
    from incident_platform.state import hash_incident_state, incident_state_json_bytes

    _, active, result = await prepared(status="uncertain")
    original = incident_state_json_bytes(active)
    decision_state = apply_incident_decision_change(active, decision_change(active, result.decision))
    assert bind_incident_decision_state(decision_state).state_hash.value != hash_incident_state(active).value
    reversed_ids = decision_state.model_copy(
        update={
            "final_decision": decision_state.final_decision.model_copy(
                update={
                    "unverified_claim_ids": tuple(reversed(decision_state.final_decision.unverified_claim_ids))
                }
            )
        }
    )
    assert decision_hash(reversed_ids) == decision_hash(decision_state)
    assert incident_state_json_bytes(active) == original
    assert decision_state.active_basis.state_hash.value == hash_incident_state(active).value


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode", ["failure", "cancel", "timeout", "source_drift", "caller_mutation", "empty_claim_checks"]
)
async def test_state_review_keeps_its_original_input_and_reports_failed_checks(mode):
    import asyncio

    value = make_test_output()
    active = parse_incident_state(value.state)

    class ChangedAssessor(Assessor):
        async def assess(self, claims):
            if mode == "failure":
                raise RuntimeError("PRIVATE injected dependency error")
            if mode == "cancel":
                raise asyncio.CancelledError()
            if mode == "timeout":
                await asyncio.Event().wait()
            if mode == "source_drift":
                value.sources.sops.clear()
            if mode == "caller_mutation":
                value.output["run_id"] = "another-run"
                object.__setattr__(value.context.policy, "max_agent_calls", 999)
            if mode == "empty_claim_checks":
                return []
            return await super().assess(claims)

    installed = full_binding(value, ChangedAssessor())
    if mode == "timeout":
        installed = replace(
            installed, bundle=installed.bundle.model_copy(update={"assessor_timeout_ms": 10})
        )

    async def invoke():
        return await prepare_decision_with_state_review(
            value.output,
            active,
            value.context,
            binding=installed,
            assessment_id="assessment-1",
            decision_id="decision-1",
            reason="Synthetic supervision.",
        )

    if mode == "cancel":
        with pytest.raises(asyncio.CancelledError):
            await invoke()
    else:
        result = await invoke()
        if mode == "caller_mutation":
            assert result.decision.outcome == ACCEPTED_RECOMMENDATION
            assert result.decision.basis == bind_incident_state(active)
        elif mode == "empty_claim_checks":
            assert result.decision.outcome == HUMAN_HANDOFF
            assert set(result.decision.unverified_claim_ids) == {
                "assessment-summary",
                "claim-assessment",
                "claim-action",
            }
        else:
            assert (
                result.result.outcome == ACCEPTANCE_FAILED and result.decision is result.assessment is None
            )


@pytest.mark.asyncio
async def test_cancelled_supervisor_never_publishes_late_assessor_result():
    import asyncio

    value = make_test_output()
    entered, cancelled, release, finished = (asyncio.Event() for _ in range(4))

    class LateAssessor(Assessor):
        async def assess(self, claims):
            entered.set()
            try:
                await release.wait()
            except asyncio.CancelledError:
                cancelled.set()
                await release.wait()
            try:
                return await super().assess(claims)
            finally:
                finished.set()

    task = asyncio.create_task(
        prepare_decision_with_state_review(
            value.output,
            parse_incident_state(value.state),
            value.context,
            binding=full_binding(value, LateAssessor()),
            assessment_id="cancelled-assessment",
            decision_id="cancelled-decision",
            reason="Synthetic cancellation.",
        )
    )
    await entered.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await cancelled.wait()
    release.set()
    await finished.wait()
    assert task.cancelled()


@pytest.mark.asyncio
@pytest.mark.parametrize("version", [2, 3])
async def test_source_callback_selector_mutation_cannot_rebind_decision_basis(version):
    value = make_test_output()
    original_context = value.context.model_dump(mode="json")
    evaluation_reader = CurrentEvaluations(value)
    original_load = evaluation_reader.load

    def changing(reference):
        raw = original_load(reference)
        object.__setattr__(reference.artifact_hash, "value", "f" * 64)
        return raw

    evaluation_reader.load = changing
    active = parse_incident_state(value.state)
    if version == 2:
        result = await prepare_decision_with_state_review(
            value.output,
            active,
            value.context,
            binding=replace(full_binding(value), evaluations=evaluation_reader),
            assessment_id="callback-assessment",
            decision_id="callback-decision",
            reason="Synthetic callback isolation.",
        )
    else:
        value.output.update(schema_id="output_with_context", raw_source_findings=[])
        bundle = policy()
        context = CommonOutputContext(
            schema_id="output_context",
            **value.context.model_dump(exclude={"policy", "handoff_decision_requested"}),
            bundle=bundle,
        )
        binding = CommonAcceptanceBinding(
            bundle,
            bundle.assessor,
            Assessor(),
            CommonSources(state_sources=value.sources, state_evaluation_reader=evaluation_reader),
        )
        result = await prepare_final_decision_with_review(
            value.output,
            active,
            context,
            binding=binding,
            assessment_id="callback-assessment",
            decision_id="callback-decision",
            reason="Synthetic callback isolation.",
        )
    assert value.context.model_dump(mode="json") == original_context
    if result.decision is not None:
        assert (
            result.assessment.observation.context.sop_evaluations == value.context.sop_evaluations
        )
        assert result.decision.basis == bind_incident_state(active)
    else:
        assert result.result.outcome in {ACCEPTANCE_FAILED, ACCEPTANCE_REJECTED}


@pytest.mark.asyncio
async def test_shared_review_fails_when_the_source_reader_changes():
    value = make_test_output()
    value.output.update(schema_id="output_with_context", raw_source_findings=[])
    bundle = policy()
    sources = CommonSources(
        state_sources=value.sources, state_evaluation_reader=CurrentEvaluations(value)
    )

    class MutatingAssessor(Assessor):
        async def assess(self, claims):
            object.__setattr__(sources, "state_evaluation_reader", CurrentEvaluations(value))
            return await super().assess(claims)

    context = CommonOutputContext(
        schema_id="output_context",
        **value.context.model_dump(exclude={"policy", "handoff_decision_requested"}),
        bundle=bundle,
    )
    result = await prepare_final_decision_with_review(
        value.output,
        parse_incident_state(value.state),
        context,
        binding=CommonAcceptanceBinding(bundle, bundle.assessor, MutatingAssessor(), sources),
        assessment_id="drift-assessment",
        decision_id="drift-decision",
        reason="The selected source reader changed.",
    )
    assert result.result.outcome == ACCEPTANCE_FAILED and result.assessment is result.decision is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case", ["state_binding", "context_policy", "assessor_identity", "role_assessor"]
)
async def test_acceptance_preparation_rejects_wrong_setup_before_model_calls(case):
    value = make_test_output()
    binding = full_binding(value)
    state, context = parse_incident_state(value.state), value.context
    if case == "state_binding":
        state = state.model_copy(update={"state_version": state.state_version + 1})
    elif case == "context_policy":
        context = context.model_copy(
            update={"policy": context.policy.model_copy(update={"max_agent_calls": 99})}
        )
    elif case == "assessor_identity":
        binding = replace(
            binding,
            assessor_identity=binding.assessor_identity.model_copy(
                update={"implementation_version": "wrong"}
            ),
        )
    else:
        binding = replace(
            binding,
            bundle=binding.bundle.model_copy(
                update={
                    "assessor": binding.bundle.assessor.model_copy(
                        update={"kind": "verification_role"}
                    )
                }
            ),
        )
    with pytest.raises(ValueError):
        await prepare_decision_with_state_review(
            value.output,
            state,
            context,
            binding=binding,
            assessment_id="preflight",
            decision_id="preflight",
            reason="Synthetic preflight.",
        )
    assert binding.assessor.calls == []


@pytest.mark.asyncio
async def test_original_bytes_candidate_and_exact_assessment_reader():
    from incident_platform.contracts.strict_json import InvalidJsonError
    from incident_platform.output.final_decision import load_decision_assessment

    value = make_test_output()
    result = await prepare_decision_with_state_review(
        json.dumps(value.output),
        parse_incident_state(value.state),
        value.context,
        binding=full_binding(value),
        assessment_id="bytes-assessment",
        decision_id="bytes-decision",
        reason="Synthetic bytes.",
    )
    assert result.decision.outcome == ACCEPTED_RECOMMENDATION
    raw = decision_assessment_json_bytes(result.assessment)
    assert load_decision_assessment(raw) == result.assessment
    assert result.decision.assessment.artifact_hash.value == sha256(raw).hexdigest()
    assert json.loads(raw)["schema_id"] == DECISION_ASSESSMENT
    assert "schema_version" not in json.loads(raw)
    old_record = json.loads(raw) | {"schema_id": "decision_assessment", "schema_version": "unexpected_format"}
    with pytest.raises(ValidationError):
        load_decision_assessment(json.dumps(old_record))
    with pytest.raises(InvalidJsonError):
        load_decision_assessment(
            b'{"schema_id":"decision_assessment","schema_id":"decision_assessment"}'
        )
    with pytest.raises(TypeError):
        load_decision_assessment("[]")


@pytest.mark.asyncio
async def test_final_state_change_rejects_wrong_basis_or_unresolved_items():
    from incident_platform.state.finish_incident import DecisionChangeError

    _, state, result = await prepared()
    delta = decision_change(state, result.decision)
    with pytest.raises(DecisionChangeError, match="original active State") as caught:
        apply_incident_decision_change(
            state.model_copy(update={"state_version": state.state_version + 1}), delta
        )
    assert caught.value.to_dict()["violations"][0]["code"] == "DECISION_BASIS_MISMATCH"
    decision = result.decision.model_copy(
        update={"mandatory_missing_information_ids": ("invented-missing",)}
    )
    with pytest.raises(DecisionChangeError, match="unresolved State items"):
        apply_incident_decision_change(state, decision_change(state, decision))
    with pytest.raises(TypeError):
        decision_record_json_bytes(result.decision)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mutation", ["candidate_basis", "accepted_output", "no_claim_checks", "handoff_output", "bundle"]
)
async def test_inspection_rejects_structurally_inconsistent_finish_assessment(mutation):
    _, _, prepared_result = await prepared()
    doc = prepared_result.assessment.model_dump(mode="json")
    if mutation == "candidate_basis":
        doc["observation"]["context"]["basis"]["state"]["state_version"] += 1
    elif mutation == "accepted_output":
        doc["observation"]["output"]["outcome"]["reason"] = "Changed original content."
    elif mutation == "no_claim_checks":
        doc["observation"]["claim_checks"] = []
    elif mutation == "handoff_output":
        doc["outcome"] = "human_handoff"
    else:
        doc["observation"]["policy"]["policy"]["max_agent_calls"] += 1
    with pytest.raises(ValidationError):
        DecisionAssessment.model_validate(doc)


@pytest.mark.asyncio
async def test_raw_basis_cannot_enter_final_state_adapter():
    from test_shared_output_acceptance import raw_setup

    value = make_test_output()
    _, candidate, context, binding, assessor = raw_setup()
    with pytest.raises(ValueError, match="active State"):
        await prepare_final_decision_with_review(
            candidate,
            parse_incident_state(value.state),
            context,
            binding=binding,
            assessment_id="raw",
            decision_id="raw",
            reason="B1 must remain raw.",
        )
    assert assessor.calls == 0


@pytest.mark.parametrize("reader", [load_incident_decision_state, load_incident_decision_change])
def test_decision_exact_readers_reject_non_objects(reader):
    with pytest.raises(ValidationError):
        reader("[]")


@pytest.mark.asyncio
async def test_decision_hash_does_not_hide_runtime_subclass_fields():
    from incident_platform.state.final_state import IncidentDecisionState

    _, active, result = await prepared()
    decision_state = apply_incident_decision_change(active, decision_change(active, result.decision))

    class Extended(IncidentDecisionState):
        unauthorized_flag: bool = True

    with pytest.raises(ValidationError):
        decision_record_json_bytes(Extended.model_validate(decision_state.model_dump()))
