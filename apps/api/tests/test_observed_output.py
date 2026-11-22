"""Synthetic read-only source2 acceptance; not campaign results or source-owner authority."""

import asyncio
from dataclasses import dataclass
from types import SimpleNamespace

import pytest
from state_fixtures import initial_state
from test_common_output3 import Assessor, policy
from test_dev30_source_binding import CASE, ROOT, raw_input
from test_inference_port import LIMITS, make_port, make_request

from incident_platform.contracts.envelope import EnvelopeError
from incident_platform.contracts.raw_evidence import RawSourceError
from incident_platform.experiments.dev30_final_only import AcceptanceProgress, _acceptance_progress
from incident_platform.experiments.dev30_source_binding import bind_dev30_sources
from incident_platform.inference import FakeInferenceAdapter, FakeReply
from incident_platform.inference.model import RunContext
from incident_platform.output import observed_acceptance
from incident_platform.output.common_context import parse_common_output
from incident_platform.output.common_model import BoundRawBasis
from incident_platform.output.full_model import StateOutputBasis
from incident_platform.output.observed_acceptance import (
    AcceptanceFailureKind,
    AcceptanceFailurePhase,
    ObservedAcceptanceBinding,
    ObservedAcceptanceResult,
    assess_observed_output,
    observe_acceptance_failures,
)
from incident_platform.output.observed_context import (
    ObservedAcceptancePolicy,
    ObservedOutputContext,
)
from incident_platform.output.observed_model import ObservedUnresolvedFinding, parse_observed_output
from incident_platform.output.observed_validator import ObservedVerificationClaim, validate_observed_output
from incident_platform.output.observed_verifier import (
    VERIFIER_VERSION,
    ObservedVerifierProfile,
    ObservedVerifierResponse,
    OwnedObservedAssessor,
    observed_verifier_identity,
    parse_observed_verifier_result,
)
from incident_platform.persistence.observed_records import (
    RecordedObservedVerification,
    observed_acceptance_record,
)
from incident_platform.sop.location_io import evaluation_reference_v2
from incident_platform.state.binding import bind_incident_state
from incident_platform.state.canonical import canonical_incident_state_bytes


class Recorder:
    def __init__(self) -> None:
        self.results: list[ObservedAcceptanceResult] = []

    def record(self, result: ObservedAcceptanceResult) -> None:
        self.results.append(result)


@dataclass(frozen=True)
class SyntheticObservation:
    artifact: object


@dataclass(frozen=True)
class SyntheticReceipt:
    context: RunContext
    observation: SyntheticObservation


def setup(raw=True):
    source = bind_dev30_sources(ROOT, CASE, "off")
    state = None
    if raw:
        evidence, scope = raw_input()
        prepared = source.prepare_raw(evidence=evidence, scope=scope, new_context_id=lambda: "never")
        basis = BoundRawBasis(kind="raw_evidence", scope=scope)
        run_id, incident_id = basis.run_id, basis.incident_id
    else:
        state = initial_state()
        binding = bind_incident_state(state)
        prepared = source.prepare_state(state=binding, state_bytes=canonical_incident_state_bytes(state),
                                        evidence={}, new_context_id=lambda: "never")
        basis = StateOutputBasis(kind="state", state=binding)
        run_id, incident_id = binding.run_id, binding.incident_id
    evaluation = prepared.service.evaluate("observed-evaluation", prepared.selection)
    reference = evaluation_reference_v2(evaluation)
    runtime = RunContext(run_id=run_id, incident_id=incident_id, trace_id="observed-trace",
                         state_version=None if raw else basis.state.state_version, role=None)

    class Owner:
        fail = False

        async def verify_receipt(self, identity):
            if self.fail or identity != "read-receipt":
                raise RawSourceError("RECEIPT_UNAVAILABLE", "synthetic revoked original")
            return SyntheticReceipt(runtime, SyntheticObservation(evaluation))

        async def verify_basis(self, selected, refs):
            assert selected == basis and not refs
            return ()

        async def verified_state(self, selected):
            assert not raw, "raw acceptance must never access hidden State"
            assert selected == bind_incident_state(state)
            return state

        async def verify_context(self, _reference):
            pytest.fail("DT-off has no context")

        async def verify_evaluation(self, selected):
            assert selected == reference
            current = prepared.service.evaluate(evaluation.evaluation_id, evaluation.selection)
            assert current == evaluation
            return current

        def sop_json(self, selected):
            return prepared.sources.sop_json(selected)

    old = policy().model_dump(mode="json")
    old.update(schema_version="3.0.0", output_schema_version="4.0.0",
               validator_version="observed-output-validator-r1")
    bundle = ObservedAcceptancePolicy.model_validate(old)
    context = ObservedOutputContext(
        schema_id="output_acceptance_context", schema_version="2.0.0",
        run_id=run_id, incident_id=incident_id, basis=basis, evidence_sources=(),
        sop_evaluations=(reference,), dt_contexts=(), source_receipt_ids=("read-receipt",),
        counts={"retrieval_count": 1, "replan_count": 0, "agent_call_count": 1}, bundle=bundle,
    )
    findings = tuple(ObservedUnresolvedFinding(evaluation=reference, step_id=step.step_id, finding=fact)
                     for step in evaluation.steps for fact in step.requirements
                     if fact.requirement_id in step.mandatory_unknown or fact.status == "conflicted")
    citation = {"evaluation": reference, "step_ref": {"sop_id": source.sop.sop_id,
                "sop_data_version": source.sop.sop_data_version, "step_id": evaluation.steps[0].step_id}}
    candidate = {
        "schema_id": "structured_output", "schema_version": "4.0.0", "run_id": run_id,
        "incident_id": incident_id, "basis": basis,
        "assessment": {"summary": "Mandatory requirements remain unknown.", "claims": ({
            "claim_id": "needs", "statement": "The selected SOP has unresolved requirements.",
            "evidence_refs": (), "sop_refs": (citation,), "digital_twin_refs": (),
        },)},
        "recommended_decision": "request_information", "proposed_actions": (),
        "unresolved_conflicts": (), "mandatory_missing_information": (), "source_findings": findings,
        "terminal": {"status": "information_required", "reason": "Independent sources are incomplete.",
                     "operator_decision_requested": None},
    }
    return candidate, context, Owner(), state


@pytest.mark.parametrize("raw", (True, False))
async def test_source2_reads_keep_unresolveds_without_state_mutation(raw):
    candidate, context, owner, state = setup(raw)
    original = canonical_incident_state_bytes(state) if state is not None else None
    assessor, recorder = Assessor(), Recorder()
    result = await assess_observed_output(candidate, context,
        binding=ObservedAcceptanceBinding(context.bundle, context.bundle.assessor, assessor, owner),
        recorder=recorder)
    assert result.outcome == "information_required" and not result.is_accepted
    assert result.output is not None and result.output.source_findings
    assert assessor.calls == 1 and recorder.results == [result]
    assert (canonical_incident_state_bytes(state) if state is not None else None) == original
    with pytest.raises(EnvelopeError):
        parse_common_output(result.output)


async def test_dropped_observation_cannot_reach_semantic_assessor():
    candidate, context, owner, _ = setup()
    candidate["source_findings"] = candidate["source_findings"][:-1]
    assessor, recorder = Assessor(), Recorder()
    result = await assess_observed_output(candidate, context,
        binding=ObservedAcceptanceBinding(context.bundle, context.bundle.assessor, assessor, owner),
        recorder=recorder)
    assert result.outcome == "rejected" and assessor.calls == 0
    assert result.violations[0].code == "SOURCE_FINDING_SCOPE_MISMATCH"


async def test_opt_in_acceptance_progress_reveals_only_fixed_rejection_codes() -> None:
    candidate, context, owner, _ = setup(raw=True)
    candidate["source_findings"] = candidate["source_findings"][:-1]
    assessor = Assessor()
    result = await assess_observed_output(candidate, context,
        binding=ObservedAcceptanceBinding(context.bundle, context.bundle.assessor, assessor, owner),
        recorder=Recorder())
    assert result.outcome == "rejected" and assessor.calls == 0
    recorded = observed_acceptance_record(context, result).result
    assert _acceptance_progress(recorded) == AcceptanceProgress(
        "rejected", "pre-assessor", ("SOURCE_FINDING_SCOPE_MISMATCH",),
    )

    original = recorded.violations[0]
    tampered = recorded.model_copy(update={
        "verification": RecordedObservedVerification(judgments=(), violations=()),
        "violations": (original, original.model_copy(update={
            "code": "private-code-sentinel", "message": "private-message-sentinel",
        })),
    })
    assert _acceptance_progress(tampered) == AcceptanceProgress(
        "rejected", "post-assessor", ("SOURCE_FINDING_SCOPE_MISMATCH", "UNCLASSIFIED"),
    )


async def test_source_access_revocation_after_assessment_prevents_acceptance():
    candidate, context, owner, _ = setup()

    class RevokingAssessor(Assessor):
        async def assess(self, claims):
            owner.fail = True
            return await super().assess(claims)

    assessor = RevokingAssessor()
    result = await assess_observed_output(candidate, context,
        binding=ObservedAcceptanceBinding(context.bundle, context.bundle.assessor, assessor, owner),
        recorder=Recorder())
    assert result.outcome == "rejected" and result.violations[0].code == "RECEIPT_UNAVAILABLE"
    assert assessor.calls == 1


async def test_uncertain_judgment_remains_handoff_without_accepted_output():
    candidate, context, owner, _ = setup()
    result = await assess_observed_output(candidate, context,
        binding=ObservedAcceptanceBinding(context.bundle, context.bundle.assessor, Assessor("uncertain"), owner),
        recorder=Recorder())
    assert result.outcome == "human_handoff" and result.output is None and not result.is_accepted


async def test_assessor_dependency_failure_reports_only_allowlisted_operation_metadata() -> None:
    candidate, context, owner, _ = setup(raw=False)

    class FailingAssessor:
        async def assess(self, _claims: object) -> object:
            raise TimeoutError("synthetic-private-payload")

    observed: list[tuple[AcceptanceFailurePhase, AcceptanceFailureKind]] = []

    def observe(phase: AcceptanceFailurePhase, kind: AcceptanceFailureKind) -> None:
        observed.append((phase, kind))

    recorder = Recorder()
    with observe_acceptance_failures(observe):
        result = await assess_observed_output(candidate, context,
            binding=ObservedAcceptanceBinding(context.bundle, context.bundle.assessor,
                                              FailingAssessor(), owner), recorder=recorder)
    assert observed == [("assessor", "timeout")]
    assert result.outcome == "failed" and result.output is None
    assert [violation.code for violation in result.violations] == ["ACCEPTANCE_DEPENDENCY_FAILURE"]
    assert recorder.results == [result]
    assert "synthetic-private-payload" not in repr(result)


async def test_cancelled_assessment_records_cancellation_without_acceptance():
    candidate, context, owner, _ = setup()

    class CancelledAssessor:
        async def assess(self, _claims):
            raise asyncio.CancelledError()

    recorder = Recorder()
    with pytest.raises(asyncio.CancelledError):
        await assess_observed_output(candidate, context,
            binding=ObservedAcceptanceBinding(context.bundle, context.bundle.assessor,
                                              CancelledAssessor(), owner), recorder=recorder)
    assert len(recorder.results) == 1 and recorder.results[0].outcome == "cancelled"


def test_unknown_source_findings_cannot_be_relabelled_as_final_recommendation():
    candidate, _, _, _ = setup()
    candidate["recommended_decision"] = "recommend_action"
    candidate["terminal"] = {"status": "final_recommendation", "reason": "Unsupported final claim.",
                             "operator_decision_requested": None}
    from incident_platform.output.loader import StructuredOutputValidationError
    with pytest.raises(StructuredOutputValidationError) as rejected:
        parse_observed_output(candidate)
    assert "FINAL_WITH_UNRESOLVED" in {item.code for item in rejected.value.violations}


async def test_owned_verifier_replays_without_redispatch_and_keeps_settings_gate():
    candidate, context, owner, _ = setup()
    request_sample = make_request(seed=None)
    profile = ObservedVerifierProfile(schema_id="observed_verifier_profile", schema_version="1.0.0",
        implementation=VERIFIER_VERSION, transport_version="shared-observed-projections-r1",
        model=request_sample.model, settings=request_sample.settings,
        limits=LIMITS.model_copy(update={"max_input_chars": 500000}), timeout_ms=5000)
    context = context.model_copy(update={"bundle": context.bundle.model_copy(update={
        "assessor": observed_verifier_identity(profile),
    })})
    checked = await validate_observed_output(candidate, context, sources=owner)
    assert checked.output is not None
    runtime = RunContext(run_id=context.run_id, incident_id=context.incident_id,
                         trace_id="verification-trace", state_version=None, role="verification")
    response = ObservedVerifierResponse(schema_id="observed_verifier_response", schema_version="1.0.0",
        basis=context.basis, judgments=tuple({"claim_id": claim.claim_id, "status": "uncertain",
            "reason": "Synthetic uncertainty.", "evidence_refs": (), "sop_refs": (), "digital_twin_refs": ()}
            for claim in checked.claims))
    adapter = FakeInferenceAdapter([FakeReply(completion_text=response.model_dump_json())])
    port = make_port(adapter, limits=profile.limits)
    calls = []

    async def invoke(request):
        result = await port.invoke(request)
        calls.append((request, result))
        return result

    assessor = OwnedObservedAssessor(profile=profile, call_id="verification-call", run_context=runtime,
        candidate=checked.output, context=context, invoke_owned_verifier=invoke)
    assert await assessor.assess(checked.claims) == response.judgments
    assert parse_observed_verifier_result(*calls[0], checked.claims) == response.judgments
    with pytest.raises(ValueError, match="already started"):
        await assessor.assess(checked.claims)
    assert len(adapter.received) == 1
    request, result = calls[0]
    with pytest.raises(ValueError, match="settings"):
        parse_observed_verifier_result(request, result.model_copy(update={"effective_settings": ()}), checked.claims)


async def test_completed_verifier_missing_judgments_gets_fixed_scope_reason() -> None:
    candidate, context, owner, _ = setup()
    sample = make_request(seed=None)
    profile = ObservedVerifierProfile(
        schema_id="observed_verifier_profile", schema_version="1.0.0",
        implementation=VERIFIER_VERSION, transport_version="shared-observed-projections-r1",
        model=sample.model, settings=sample.settings,
        limits=LIMITS.model_copy(update={"max_input_chars": 500000}), timeout_ms=5000,
    )
    context = context.model_copy(update={"bundle": context.bundle.model_copy(update={
        "assessor": observed_verifier_identity(profile),
    })})
    runtime = RunContext(run_id=context.run_id, incident_id=context.incident_id,
                         trace_id="verification-trace", state_version=None, role="verification")
    response = ObservedVerifierResponse(
        schema_id="observed_verifier_response", schema_version="1.0.0", basis=context.basis, judgments=(),
    )
    adapter = FakeInferenceAdapter((FakeReply(completion_text=response.model_dump_json()),))
    port = make_port(adapter, limits=profile.limits)
    observed: list[tuple[AcceptanceFailurePhase, AcceptanceFailureKind]] = []

    def observe(phase: AcceptanceFailurePhase, kind: AcceptanceFailureKind) -> None:
        observed.append((phase, kind))

    assessor = OwnedObservedAssessor(
        profile=profile, call_id="diagnostic-verifier", run_context=runtime,
        candidate=parse_observed_output(candidate), context=context, invoke_owned_verifier=port.invoke,
    )
    with observe_acceptance_failures(observe):
        result = await assess_observed_output(
            candidate, context,
            binding=ObservedAcceptanceBinding(context.bundle, context.bundle.assessor, assessor, owner),
            recorder=Recorder(),
        )
    assert len(adapter.received) == 1
    assert result.outcome == "failed" and result.output is None
    assert [item.code for item in result.violations] == ["ACCEPTANCE_DEPENDENCY_FAILURE"]
    assert observed == [("assessor", "verifier-judgment-claim-scope")]


async def test_supervisor_only_headroom_keeps_delayed_post_result_proof() -> None:
    for budget_ms in (60_000, 75_000):
        candidate, context, owner, _ = setup(raw=False)
        bundle = context.bundle.model_copy(update={"assessor_timeout_ms": budget_ms})
        context = context.model_copy(update={"bundle": bundle})
        deadline: asyncio.Timeout | None = None
        configured: list[float] = []
        observed: list[str] = []

        def controlled_deadline(configured_seconds: float) -> asyncio.Timeout:
            nonlocal deadline
            configured.append(configured_seconds)
            deadline = asyncio.timeout(None)
            return deadline

        class DelayedProofAssessor:
            async def assess(self, claims: tuple[ObservedVerificationClaim, ...]) -> object:
                verdict = await Assessor("uncertain").assess(claims)
                observed.append("original_result_completed")
                assert deadline is not None and configured
                try:
                    # Virtual elapsed time, not a wall-clock scheduling guess.
                    if 62.0 >= configured[0]:
                        deadline.reschedule(asyncio.get_running_loop().time())
                        await asyncio.Event().wait()
                    await owner.verify_basis(context.basis, context.evidence_sources)
                    observed.append("post_result_checked")
                except asyncio.CancelledError:
                    observed.append("post_result_cancelled")
                    raise
                return verdict

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(observed_acceptance, "asyncio", SimpleNamespace(
                timeout=controlled_deadline, shield=asyncio.shield,
                ensure_future=asyncio.ensure_future, CancelledError=asyncio.CancelledError,
            ))
            result = await assess_observed_output(candidate, context,
                binding=ObservedAcceptanceBinding(bundle, bundle.assessor, DelayedProofAssessor(), owner),
                recorder=Recorder())
        await asyncio.sleep(0)  # Allow deadline-abandoned fake task to observe cancellation.
        assert configured == [budget_ms / 1000]
        assert result.output is None
        if budget_ms == 60_000:
            assert result.outcome == "failed"
            assert observed == ["original_result_completed", "post_result_cancelled"]
        else:
            assert result.outcome == "human_handoff"
            assert observed == ["original_result_completed", "post_result_checked"]
