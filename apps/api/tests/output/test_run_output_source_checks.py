"""Check that output keeps its source findings and that readers enforce access."""

import asyncio
import logging
from dataclasses import dataclass
from types import SimpleNamespace

import pytest
from incident_state_test_data import initial_state
from test_case_source_selection import CASE, ROOT, raw_input
from test_inference_port import LIMITS, make_port, make_request
from test_shared_output_acceptance import Assessor, policy

from incident_platform.agents.role_ids import ROLE_VERIFICATION
from incident_platform.contracts.claim_verdicts import CLAIM_UNCERTAIN
from incident_platform.contracts.incident_reply import HUMAN_HANDOFF, INFORMATION_REQUIRED
from incident_platform.contracts.raw_evidence import RawSourceError
from incident_platform.contracts.reply_check_codes import (
    ACCEPTANCE_DEPENDENCY_FAILURE,
    EXECUTION_LIMIT_EXCEEDED,
    INVALID_OUTPUT_ENVELOPE,
    OUTPUT_BASIS_MISMATCH,
    SOURCE_FINDING_SCOPE_MISMATCH,
)
from incident_platform.experiments.inputs.digital_twin_conditions import DIGITAL_TWIN_OFF
from incident_platform.experiments.runs.run_selected_cases import (
    AcceptanceProgress,
    _acceptance_progress,
)
from incident_platform.experiments.sources.case_sources import load_case_sources
from incident_platform.inference import FakeInferenceAdapter, FakeReply
from incident_platform.inference.model import RunContext
from incident_platform.output import source_output_checks as observed_acceptance
from incident_platform.output.acceptance import ACCEPTANCE_CANCELLED, ACCEPTANCE_FAILED
from incident_platform.output.check_source_claims import (
    VERIFIER_VERSION,
    ObservedVerifierProfile,
    ObservedVerifierResponse,
    RunClaimVerifier,
    observed_verifier_identity,
    parse_observed_verifier_result,
)
from incident_platform.output.check_source_read_proofs import (
    ObservedVerificationClaim,
    validate_observed_output,
)
from incident_platform.output.full_model import StateOutputBasis
from incident_platform.output.loader import StructuredOutputValidationError
from incident_platform.output.output_with_source_findings import (
    ObservedUnresolvedFinding,
    parse_observed_output,
)
from incident_platform.output.reference_output import (
    RAW_EVIDENCE_SCOPE_BASIS,
    RawEvidenceScopeBasis,
)
from incident_platform.output.reference_output_context import parse_common_output
from incident_platform.output.source_output_checks import (
    AcceptanceFailureKind,
    AcceptanceFailurePhase,
    ObservedAcceptanceBinding,
    ObservedAcceptanceResult,
    assess_observed_output,
    observe_acceptance_failures,
)
from incident_platform.output.source_output_settings import (
    ObservedAcceptancePolicy,
    ObservedOutputContext,
)
from incident_platform.persistence.roles.source_output_check_records import (
    RecordedObservedVerification,
    observed_acceptance_record,
)
from incident_platform.sop.location_evaluation_io import case_evaluation_reference
from incident_platform.state.binding import bind_incident_state
from incident_platform.state.json_bytes import incident_state_json_bytes
from incident_platform.tracing.run_logs import LOG_FAILED, RunEvent, log_run, use_run_logs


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
    source = load_case_sources(ROOT, CASE, DIGITAL_TWIN_OFF)
    state = None
    if raw:
        evidence, scope = raw_input()
        prepared = source.prepare_raw(evidence=evidence, scope=scope, new_context_id=lambda: "never")
        basis = RawEvidenceScopeBasis(kind=RAW_EVIDENCE_SCOPE_BASIS, scope=scope)
        run_id, incident_id = basis.run_id, basis.incident_id
    else:
        state = initial_state()
        binding = bind_incident_state(state)
        prepared = source.prepare_state(state=binding, state_bytes=incident_state_json_bytes(state),
                                        evidence={}, new_context_id=lambda: "never")
        basis = StateOutputBasis(kind="state", state=binding)
        run_id, incident_id = binding.run_id, binding.incident_id
    evaluation = prepared.service.evaluate("observed-evaluation", prepared.selection)
    reference = case_evaluation_reference(evaluation)
    runtime = RunContext(run_id=run_id, incident_id=incident_id, trace_id="observed-trace",
                         state_version=None if raw else basis.state.state_version, role=None)

    class SampleCaseSourceReader:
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

    base_policy = policy().model_dump(mode="json")
    base_policy.update(schema_id="source_checked_output_policy")
    bundle = ObservedAcceptancePolicy.model_validate(base_policy)
    context = ObservedOutputContext(
        schema_id="source_checked_output_context",
        run_id=run_id, incident_id=incident_id, basis=basis, evidence_sources=(),
        sop_evaluations=(reference,), dt_contexts=(), source_receipt_ids=("read-receipt",),
        counts={"retrieval_count": 1, "replan_count": 0, "agent_call_count": 1}, bundle=bundle,
    )
    findings = tuple(ObservedUnresolvedFinding(evaluation=reference, step_id=step.step_id, finding=fact)
                     for step in evaluation.steps for fact in step.requirements
                     if fact.requirement_id in step.mandatory_unknown or fact.status == "conflicted")
    citation = {"evaluation": reference, "step_ref": {"sop_id": source.sop.sop_id,
                "step_set": source.sop.step_set, "step_id": evaluation.steps[0].step_id}}
    candidate = {
        "schema_id": "output_with_source_findings", "run_id": run_id,
        "incident_id": incident_id, "basis": basis,
        "assessment": {"summary": "Mandatory requirements remain unknown.", "claims": ({
            "claim_id": "needs", "statement": "The selected SOP has unresolved requirements.",
            "evidence_refs": (), "sop_refs": (citation,), "digital_twin_refs": (),
        },)},
        "recommended_decision": "request_information", "proposed_actions": (),
        "unresolved_conflicts": (), "mandatory_missing_information": (), "source_findings": findings,
        "outcome": {"status": INFORMATION_REQUIRED, "reason": "Independent sources are incomplete.",
                     "operator_decision_requested": None},
    }
    return candidate, context, SampleCaseSourceReader(), state


@pytest.mark.parametrize("raw", (True, False))
async def test_source_reads_keep_findings_and_leave_state_unchanged(raw):
    candidate, context, case_sources, state = setup(raw)
    original = incident_state_json_bytes(state) if state is not None else None
    assessor, recorder = Assessor(), Recorder()
    result = await assess_observed_output(candidate, context,
        binding=ObservedAcceptanceBinding(context.bundle, context.bundle.assessor, assessor, case_sources),
        recorder=recorder)
    assert result.outcome == INFORMATION_REQUIRED and not result.is_accepted
    assert result.output is not None and result.output.source_findings
    assert assessor.calls == 1 and recorder.results == [result]
    assert (incident_state_json_bytes(state) if state is not None else None) == original
    with pytest.raises(StructuredOutputValidationError):
        parse_common_output(result.output)


@pytest.mark.parametrize(
    ("case", "expected_code"),
    [
        ("missing_finding", SOURCE_FINDING_SCOPE_MISMATCH),
        ("limit_exceeded", EXECUTION_LIMIT_EXCEEDED),
        ("wrong_basis", OUTPUT_BASIS_MISMATCH),
        ("bad_format", INVALID_OUTPUT_ENVELOPE),
        ("large_output", "OUTPUT_TOO_LARGE"),
    ],
)
async def test_invalid_output_stops_at_the_first_check(
    case: str, expected_code: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    candidate, context, case_sources, _ = setup(raw=False)
    candidate["source_findings"] = candidate["source_findings"][:-1]
    reply: object = candidate
    if case != "missing_finding":
        counts = context.counts.model_copy(
            update={
                "agent_call_count": context.bundle.policy.max_agent_calls + 1,
                "retrieval_count": context.bundle.policy.max_retrievals + 1,
            }
        )
        context = context.model_copy(update={"counts": counts})

        async def unexpected_read(*_args: object) -> None:
            pytest.fail("rejected output reached the source reader")

        monkeypatch.setattr(case_sources, "verify_basis", unexpected_read)
    if case == "wrong_basis":
        assert isinstance(context.basis, StateOutputBasis)
        state = context.basis.state
        wrong_hash = state.state_hash.model_copy(update={"value": "0" * 64})
        other_state = state.model_copy(update={"state_hash": wrong_hash})
        candidate["basis"] = context.basis.model_copy(update={"state": other_state})
    if case == "bad_format":
        reply = "{"
    if case == "large_output":
        reply = "x" * (context.bundle.policy.max_raw_output_chars + 1)
    assessor, recorder = Assessor(), Recorder()
    result = await assess_observed_output(reply, context,
        binding=ObservedAcceptanceBinding(context.bundle, context.bundle.assessor, assessor, case_sources),
        recorder=recorder)
    assert result.outcome == "rejected" and assessor.calls == 0
    assert [error.code for error in result.violations] == [expected_code]


async def test_opt_in_acceptance_progress_reveals_only_fixed_rejection_codes() -> None:
    candidate, context, case_sources, _ = setup(raw=True)
    candidate["source_findings"] = candidate["source_findings"][:-1]
    assessor = Assessor()
    result = await assess_observed_output(candidate, context,
        binding=ObservedAcceptanceBinding(context.bundle, context.bundle.assessor, assessor, case_sources),
        recorder=Recorder())
    assert result.outcome == "rejected" and assessor.calls == 0
    recorded = observed_acceptance_record(context, result).result
    assert _acceptance_progress(recorded) == AcceptanceProgress(
        "rejected", "pre-assessor", (SOURCE_FINDING_SCOPE_MISMATCH,),
    )

    original = recorded.violations[0]
    tampered = recorded.model_copy(update={
        "verification": RecordedObservedVerification(claim_checks=(), violations=()),
        "violations": (original, original.model_copy(update={
            "code": "private-code-sentinel", "message": "private-message-sentinel",
        })),
    })
    assert _acceptance_progress(tampered) == AcceptanceProgress(
        "rejected", "post-assessor", (SOURCE_FINDING_SCOPE_MISMATCH, "UNCLASSIFIED"),
    )


async def test_source_access_revocation_after_assessment_prevents_acceptance():
    candidate, context, case_sources, _ = setup()

    class RevokingAssessor(Assessor):
        async def assess(self, claims):
            case_sources.fail = True
            return await super().assess(claims)

    assessor = RevokingAssessor()
    events: list[RunEvent] = []
    with use_run_logs(SimpleNamespace(min_level=logging.DEBUG, put=events.append)), log_run(
        run_id=context.run_id, incident_id=context.incident_id, trace_id="observed-trace",
    ):
        result = await assess_observed_output(candidate, context,
            binding=ObservedAcceptanceBinding(context.bundle, context.bundle.assessor, assessor, case_sources),
            recorder=Recorder())
    assert result.outcome == "rejected" and result.violations[0].code == "RECEIPT_UNAVAILABLE"
    assert assessor.calls == 1
    [event] = events
    assert (event.name, event.place.level, event.place.stage) == (
        "output_rejected", logging.WARNING, "validation",
    )
    assert (event.code, event.result, event.item_count) == ("check_failed", LOG_FAILED, 1)
    assert event.run is not None and event.run.trace_id == "observed-trace"
    assert event.span_id is None
    assert "synthetic revoked original" not in event.model_dump_json()


async def test_uncertain_claim_check_remains_handoff_without_accepted_output():
    candidate, context, case_sources, _ = setup()
    result = await assess_observed_output(candidate, context,
        binding=ObservedAcceptanceBinding(context.bundle, context.bundle.assessor, Assessor("uncertain"), case_sources),
        recorder=Recorder())
    assert result.outcome == HUMAN_HANDOFF and result.output is None and not result.is_accepted


async def test_assessor_dependency_failure_reports_only_allowlisted_operation_metadata() -> None:
    candidate, context, case_sources, _ = setup(raw=False)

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
                                              FailingAssessor(), case_sources), recorder=recorder)
    assert observed == [("assessor", "timeout")]
    assert result.outcome == ACCEPTANCE_FAILED and result.output is None
    assert [violation.code for violation in result.violations] == [ACCEPTANCE_DEPENDENCY_FAILURE]
    assert recorder.results == [result]
    assert "synthetic-private-payload" not in repr(result)


async def test_cancelled_assessment_records_cancellation_without_acceptance():
    candidate, context, case_sources, _ = setup()

    class CancelledAssessor:
        async def assess(self, _claims):
            raise asyncio.CancelledError()

    recorder = Recorder()
    with pytest.raises(asyncio.CancelledError):
        await assess_observed_output(candidate, context,
            binding=ObservedAcceptanceBinding(context.bundle, context.bundle.assessor,
                                              CancelledAssessor(), case_sources), recorder=recorder)
    assert len(recorder.results) == 1 and recorder.results[0].outcome == ACCEPTANCE_CANCELLED


def test_unknown_source_findings_cannot_be_relabelled_as_final_recommendation():
    candidate, _, _, _ = setup()
    candidate["recommended_decision"] = "recommend_action"
    candidate["outcome"] = {"status": "final_recommendation", "reason": "Unsupported final claim.",
                             "operator_decision_requested": None}
    with pytest.raises(StructuredOutputValidationError) as rejected:
        parse_observed_output(candidate)
    assert "FINAL_WITH_UNRESOLVED" in {item.code for item in rejected.value.violations}


async def test_saved_verifier_response_replays_without_new_calls_and_checks_settings():
    candidate, context, case_sources, _ = setup()
    request_sample = make_request(seed=None)
    profile = ObservedVerifierProfile(schema_id="observed_verifier_profile",
        implementation=VERIFIER_VERSION, model=request_sample.model, settings=request_sample.settings,
        limits=LIMITS.model_copy(update={"max_input_chars": 500000}), timeout_ms=5000)
    context = context.model_copy(update={"bundle": context.bundle.model_copy(update={
        "assessor": observed_verifier_identity(profile),
    })})
    checked = await validate_observed_output(candidate, context, sources=case_sources)
    assert checked.output is not None
    runtime = RunContext(run_id=context.run_id, incident_id=context.incident_id,
                         trace_id="verification-trace", state_version=None, role=ROLE_VERIFICATION)
    response = ObservedVerifierResponse(schema_id="observed_verifier_response",
        basis=context.basis, claim_checks=tuple({"claim_id": claim.claim_id, "status": CLAIM_UNCERTAIN,
            "reason": "Synthetic uncertainty.", "evidence_refs": (), "sop_refs": (), "digital_twin_refs": ()}
            for claim in checked.claims))
    adapter = FakeInferenceAdapter([FakeReply(completion_text=response.model_dump_json())])
    port = make_port(adapter, limits=profile.limits)
    calls = []

    async def invoke(request):
        result = await port.invoke(request)
        calls.append((request, result))
        return result

    assessor = RunClaimVerifier(profile=profile, call_id="verification-call", run_context=runtime,
        candidate=checked.output, context=context, call_installed_verifier=invoke)
    assert await assessor.assess(checked.claims) == response.claim_checks
    assert parse_observed_verifier_result(*calls[0], checked.claims) == response.claim_checks
    with pytest.raises(ValueError, match="already started"):
        await assessor.assess(checked.claims)
    assert len(adapter.received) == 1
    request, result = calls[0]
    with pytest.raises(ValueError, match="settings"):
        parse_observed_verifier_result(request, result.model_copy(update={"effective_settings": ()}), checked.claims)


async def test_completed_verifier_missing_claim_checks_gets_fixed_scope_reason() -> None:
    candidate, context, case_sources, _ = setup()
    sample = make_request(seed=None)
    profile = ObservedVerifierProfile(
        schema_id="observed_verifier_profile",
        implementation=VERIFIER_VERSION, model=sample.model, settings=sample.settings,
        limits=LIMITS.model_copy(update={"max_input_chars": 500000}), timeout_ms=5000,
    )
    context = context.model_copy(update={"bundle": context.bundle.model_copy(update={
        "assessor": observed_verifier_identity(profile),
    })})
    runtime = RunContext(run_id=context.run_id, incident_id=context.incident_id,
                         trace_id="verification-trace", state_version=None, role=ROLE_VERIFICATION)
    response = ObservedVerifierResponse(
        schema_id="observed_verifier_response", basis=context.basis, claim_checks=(),
    )
    adapter = FakeInferenceAdapter((FakeReply(completion_text=response.model_dump_json()),))
    port = make_port(adapter, limits=profile.limits)
    observed: list[tuple[AcceptanceFailurePhase, AcceptanceFailureKind]] = []

    def observe(phase: AcceptanceFailurePhase, kind: AcceptanceFailureKind) -> None:
        observed.append((phase, kind))

    assessor = RunClaimVerifier(
        profile=profile, call_id="verifier-check", run_context=runtime,
        candidate=parse_observed_output(candidate), context=context, call_installed_verifier=port.invoke,
    )
    with observe_acceptance_failures(observe):
        result = await assess_observed_output(
            candidate, context,
            binding=ObservedAcceptanceBinding(context.bundle, context.bundle.assessor, assessor, case_sources),
            recorder=Recorder(),
        )
    assert len(adapter.received) == 1
    assert result.outcome == ACCEPTANCE_FAILED and result.output is None
    assert [item.code for item in result.violations] == [ACCEPTANCE_DEPENDENCY_FAILURE]
    assert observed == [("assessor", "verifier_claim_scope_mismatch")]


@pytest.mark.parametrize("budget_ms", (60_000, 75_000))
async def test_late_source_check_stops_when_assessor_time_runs_out(budget_ms: int) -> None:
    candidate, context, case_sources, _ = setup(raw=False)
    bundle = context.bundle.model_copy(update={"assessor_timeout_ms": budget_ms})
    context = context.model_copy(update={"bundle": bundle})
    deadline: asyncio.Timeout | None = None
    configured: list[float] = []
    observed: list[str] = []
    events: list[RunEvent] = []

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
                # Simulate 62 seconds of waiting so the test does not depend on scheduling.
                if 62.0 >= configured[0]:
                    deadline.reschedule(asyncio.get_running_loop().time())
                    await asyncio.Event().wait()
                await case_sources.verify_basis(context.basis, context.evidence_sources)
                observed.append("post_result_checked")
            except asyncio.CancelledError:
                observed.append("post_result_cancelled")
                raise
            return verdict

    with (
        pytest.MonkeyPatch.context() as patch,
        use_run_logs(SimpleNamespace(min_level=logging.DEBUG, put=events.append)),
    ):
        patch.setattr(observed_acceptance, "asyncio", SimpleNamespace(
            timeout=controlled_deadline, shield=asyncio.shield,
            ensure_future=asyncio.ensure_future, CancelledError=asyncio.CancelledError,
        ))
        result = await assess_observed_output(candidate, context,
            binding=ObservedAcceptanceBinding(bundle, bundle.assessor, DelayedProofAssessor(), case_sources),
            recorder=Recorder())
    await asyncio.sleep(0)  # Let the fake task receive its cancellation.
    assert configured == [budget_ms / 1000]
    assert result.output is None
    if budget_ms == 60_000:
        assert result.outcome == ACCEPTANCE_FAILED
        assert observed == ["original_result_completed", "post_result_cancelled"]
        assert [(event.name, event.place.level) for event in events] == [
            ("check_timeout", logging.WARNING)
        ]
    else:
        assert result.outcome == HUMAN_HANDOFF
        assert observed == ["original_result_completed", "post_result_checked"]
        assert events == []
