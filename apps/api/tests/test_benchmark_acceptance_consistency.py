"""Original acceptance observations cannot acquire content or a different run outcome."""

from dataclasses import replace

import pytest
from test_benchmark_observation_boundaries import retained as _retained_fixture

from incident_platform.experiments.acceptance_record import ObservedViolation
from incident_platform.experiments.benchmark_archive import write_benchmark
from incident_platform.experiments.benchmark_artifacts import check_attempt_join
from incident_platform.experiments.benchmark_observations import check_benchmark_observations
from incident_platform.experiments.benchmark_plan import FrozenBenchmarkPlan
from incident_platform.experiments.common_verified_execution import CommonExecutionRecordV2

retained = _retained_fixture


@pytest.mark.parametrize("terminal", ["final_recommendation", "information_required"])
def test_completed_run_cannot_change_original_handoff(retained, terminal):
    config, attempt, _adapter = retained
    changed = replace(attempt, record=attempt.record.model_copy(update={"terminal_outcome": terminal}))
    for check in (check_attempt_join, lambda value, cfg: check_benchmark_observations(cfg, value)):
        with pytest.raises(ValueError, match="completed run outcome"):
            check(changed, config)
    failed = replace(attempt, record=attempt.record.model_copy(update={"execution_status": "failed",
        "terminal_outcome": None, "failure_class": "runner_error", "failure_details": {"stage": "terminal"}}))
    # A later terminal-service failure does not rewrite the original assessment.
    check_attempt_join(failed, config)
    check_benchmark_observations(config, failed)


@pytest.mark.parametrize("change", ["output", "outcome", "fallback-request", "verification-absent", "fallback-violations"])
async def test_public_writer_rejects_promoted_original_uncertain_handoff(retained, tmp_path, change):
    config, attempt, adapter = retained
    original = attempt.execution.acceptance
    assert original.result.output is None and original.result.verification is not None
    assert any(j.status == "uncertain" for j in original.result.verification.judgments)
    edits = {"output": attempt.execution.candidate} if change == "output" else (
        {"outcome": "accepted_recommendation"} if change == "outcome" else (
        {"operator_decision_requested": "different request"} if change == "fallback-request" else (
        {"verification": None} if change == "verification-absent" else
        {"violations": (ObservedViolation(code="INVENTED", loc=(), message="not observed"),)})))
    observed = original.result.model_copy(update=edits)
    execution = attempt.execution.model_copy(update={"acceptance": original.model_copy(update={"result": observed})})
    with pytest.raises((ValueError, TypeError)):
        CommonExecutionRecordV2.model_validate(execution)
    changed = replace(attempt, execution=execution)
    if change == "output":
        changed = replace(changed, record=changed.record.model_copy(update={"artifact_refs":
            changed.record.artifact_refs.model_copy(update={"validated_output": f"runs/{changed.record.run_id}/output.json"})}))
    with pytest.raises((ValueError, TypeError)):
        await write_benchmark(tmp_path / change,
            plan=FrozenBenchmarkPlan(policy_version="neutral-owned-matrix-r1", configs=(config,)),
            attempts=(changed,), source=lambda _: attempt.planned_scenario,
            export_id="rejected-promotion", created_at="2026-01-01T00:00:00.000000Z")
    assert len(adapter.received) == 3  # No new assessor/provider invocation.


@pytest.mark.parametrize("representation", ["raw", "state"])
@pytest.mark.parametrize("decision", ["recommend_action", "request_information", "human_handoff"])
@pytest.mark.parametrize("status", ["supported", "uncertain", "unsupported"])
async def test_original_result_consistency_uses_actual_common_acceptance(representation, decision, status):
    from full_output_fixtures import CurrentEvaluations, fixture
    from raw_source_fixtures import Environment
    from sop_engine_fixtures import evidence
    from test_common_output3 import Recorder, raw_setup

    from incident_platform.experiments.common_acceptance_record import common_acceptance_record
    from incident_platform.experiments.common_verified_execution import _check_original_acceptance
    from incident_platform.output.common_acceptance import assess_common_output
    from incident_platform.output.common_context import CommonOutputContext, parse_common_output
    from incident_platform.output.common_model import RawUnresolvedFinding
    from incident_platform.output.common_validator import CommonSources
    from incident_platform.output.model import DECISION_TERMINAL_STATUS

    _env, candidate, context, binding, assessor = raw_setup(
        Environment(records=[evidence({})]) if decision == "request_information" else None)
    if decision == "request_information":
        evaluation = _env.service.verify_retained(context.sop_evaluations[0])
        candidate["proposed_actions"] = []
        candidate["raw_source_findings"] = [RawUnresolvedFinding(
            evaluation=context.sop_evaluations[0], step_id=step.step_id, finding=finding).model_dump()
            for step in evaluation.steps for finding in step.requirements
            if finding.requirement_id in step.mandatory_unknown]
    retained_state = None
    if representation == "state":
        value = fixture(records=[evidence({})]) if decision == "request_information" else fixture()
        candidate = value.output
        candidate.update(schema_version="3.0.0", raw_source_findings=[])
        context = CommonOutputContext(schema_id="output_acceptance_context", schema_version="1.0.0",
            **value.context.model_dump(exclude={"policy", "handoff_decision_requested"}), bundle=context.bundle)
        binding = replace(binding, sources=CommonSources(state_sources=value.sources,
            state_evaluation_owner=CurrentEvaluations(value)))
        retained_state = value.state
    candidate["recommended_decision"] = decision
    candidate["terminal"].update(status=DECISION_TERMINAL_STATUS[decision],
        operator_decision_requested="Original candidate handoff request." if decision == "human_handoff" else None)
    assessor.status = status
    result = await assess_common_output(candidate, context, binding=binding,
        recorder=Recorder(), retained_state=retained_state)
    record = common_acceptance_record(context, result)
    candidate = parse_common_output(candidate)
    _check_original_acceptance(record, candidate)
    assert assessor.calls == 1
    assert (result.output is not None) == (status == "supported")
    if result.output is None:
        edits = ({"output": candidate}, {"outcome": "information_required"}, {"verification": None},
                 {"operator_decision_requested": "Invented fallback request."})
    else:
        edits = ({"output": None}, {"outcome": "failed"}, {"verification": None},
                 {"operator_decision_requested": "Invented accepted request."},
                 {"violations": (ObservedViolation(code="INVENTED", loc=(), message="not observed"),)})
    for change in edits:
        with pytest.raises(ValueError):
            _check_original_acceptance(record.model_copy(update={"result": record.result.model_copy(update=change)}), candidate)
    assert assessor.calls == 1  # Pure structural checks do not reassess.


@pytest.mark.parametrize("outcome", ["failed", "cancelled", "rejected"])
async def test_actual_nonaccepted_observations_cannot_acquire_semantic_approval(outcome):
    import asyncio

    from test_common_output3 import Recorder, raw_setup

    from incident_platform.experiments.common_acceptance_record import common_acceptance_record
    from incident_platform.experiments.common_verified_execution import _check_original_acceptance
    from incident_platform.output.common_acceptance import assess_common_output
    from incident_platform.output.common_context import parse_common_output

    _env, candidate, context, binding, _assessor = raw_setup()
    original = parse_common_output(candidate)
    recorder = Recorder()

    class Failure:
        async def assess(self, claims):
            if outcome == "cancelled":
                raise asyncio.CancelledError()
            raise RuntimeError("private provider detail")

    binding = replace(binding, assessor=Failure())
    if outcome == "rejected":
        candidate = {**candidate, "claims": []}
    if outcome == "cancelled":
        with pytest.raises(asyncio.CancelledError):
            await assess_common_output(candidate, context, binding=binding, recorder=recorder)
        result = recorder.results[-1]
    else:
        result = await assess_common_output(candidate, context, binding=binding, recorder=recorder)
    assert result.outcome == outcome
    observed = common_acceptance_record(context, result)
    _check_original_acceptance(observed, original)
    with pytest.raises(ValueError):
        _check_original_acceptance(observed.model_copy(update={"result": observed.result.model_copy(
            update={"output": original})}), original)
    if outcome == "rejected":
        with pytest.raises(ValueError, match="retained violations"):
            _check_original_acceptance(observed.model_copy(update={"result": observed.result.model_copy(
                update={"violations": ()})}), original)


@pytest.mark.parametrize("change", ["object", "scalar", "identity", "statement", "violation"])
def test_original_claim_material_and_retained_scope_violations_must_join(retained, change):
    import json

    from incident_platform.experiments.common_verified_execution import _check_judgment_observation
    from incident_platform.output.neutral_verifier import NeutralVerifierInput

    _config, attempt, _adapter = retained
    observed = attempt.execution.acceptance
    delivered = NeutralVerifierInput.model_validate_json(attempt.execution.requests[-1].messages[1].content)
    material = json.loads(delivered.claim_material_json)
    if change == "object":
        material = {}
    elif change == "scalar":
        material = [1]
    elif change == "identity":
        material[0]["claim_id"] = "foreign-claim"
    elif change == "statement":
        material[0]["statement"] = "Different selected statement."
    else:
        verification = observed.result.verification.model_copy(update={"violations": (
            ObservedViolation(code="INVENTED", loc=(), message="not observed"),)})
        observed = observed.model_copy(update={"result": observed.result.model_copy(update={"verification": verification})})
    delivered = delivered.model_copy(update={"claim_material_json": json.dumps(material)})
    with pytest.raises((ValueError, TypeError)):
        _check_judgment_observation(delivered, observed)
    # An absent observation is retained as absent, never reconstructed approval.
    _check_judgment_observation(delivered, observed.model_copy(update={"result":
        observed.result.model_copy(update={"verification": None})}))


@pytest.mark.parametrize("change", ["count", "retrieval-count", "replan-count", "mapped-scope", "mapped-output", "acceptance-run", "candidate-basis"])
def test_original_execution_cannot_detach_counts_mapping_or_acceptance(retained, change):
    from incident_platform.output.neutral_verifier import NeutralVerifierInput

    _config, attempt, adapter = retained
    execution = attempt.execution
    if change.endswith("count"):
        field = {"count": "agent_call_count", "retrieval-count": "retrieval_count", "replan-count": "replan_count"}[change]
        context = execution.acceptance.context
        context = context.model_copy(update={"counts": context.counts.model_copy(update={field: getattr(context.counts, field) + 1})})
        acceptance = execution.acceptance.model_copy(update={"context": context})
        capture = execution.call_prefix[-1]
        request = capture.request
        delivered = NeutralVerifierInput.model_validate_json(request.messages[1].content).model_copy(update={"context": context})
        request = request.model_copy(update={"messages": (request.messages[0], request.messages[1].model_copy(update={"content": delivered.model_dump_json()}))})
        execution = execution.model_copy(update={"acceptance": acceptance,
            "call_prefix": (*execution.call_prefix[:-1], capture.model_copy(update={"request": request}))})
    elif change == "mapped-scope":
        mapping = execution.payload_adaptation
        execution = execution.model_copy(update={"payload_adaptation": mapping.model_copy(update={"scope":
            mapping.scope.model_copy(update={"sop_steps": ()})})})
    elif change == "mapped-output":
        mapping = execution.payload_adaptation
        output = mapping.output.model_copy(update={"assessment": mapping.output.assessment.model_copy(update={"summary": "A substituted summary."})})
        execution = execution.model_copy(update={"payload_adaptation": mapping.model_copy(update={"output": output})})
    elif change == "acceptance-run":
        acceptance = execution.acceptance
        context = acceptance.context
        basis = context.basis.model_copy(update={"scope": context.basis.scope.model_copy(update={"selection": context.basis.scope.selection.model_copy(update={"run_id": "another-run"})})})
        execution = execution.model_copy(update={"acceptance": acceptance.model_copy(update={"run_id": "another-run",
            "context": context.model_copy(update={"basis": basis}), "result": acceptance.result.model_copy(update={"basis": basis})})})
    else:
        candidate = execution.candidate
        basis = candidate.basis.model_copy(update={"scope": candidate.basis.scope.model_copy(update={"selection": candidate.basis.scope.selection.model_copy(update={"run_id": "another-run"})})})
        execution = execution.model_copy(update={"candidate": candidate.model_copy(update={"basis": basis, "run_id": "another-run"})})
    with pytest.raises((ValueError, TypeError)):
        CommonExecutionRecordV2.model_validate(execution)
    assert len(adapter.received) == 3


def test_failure_cannot_retain_semantic_verification_and_unobserved_acceptance_has_no_basis(retained):
    from incident_platform.experiments.common_verified_execution import _check_original_acceptance

    config, attempt, _adapter = retained
    original = attempt.execution.acceptance
    assert original.result.verification is not None
    for outcome in ("failed", "cancelled"):
        with pytest.raises(ValueError, match="cannot retain semantic approval"):
            _check_original_acceptance(original.model_copy(update={"result":
                original.result.model_copy(update={"outcome": outcome})}), attempt.execution.candidate)
    failed = attempt.record.model_copy(update={"execution_status": "failed", "terminal_outcome": None,
        "failure_class": "runner_error", "failure_details": {"stage": "assessment"}})
    with pytest.raises(ValueError, match="unobserved acceptance"):
        check_attempt_join(replace(attempt, record=failed,
            execution=attempt.execution.model_copy(update={"acceptance": None})), config)
