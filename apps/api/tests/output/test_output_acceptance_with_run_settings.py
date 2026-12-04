"""Check how the run records the independent output review before saving the final decision."""

import asyncio
import json
from dataclasses import replace
from typing import Literal

import pytest
from output_test_data import make_test_output
from test_batch_runs_with_sources import TRACE_LIMITS, configuration
from test_raw_evidence_runs import CATALOG, StubValidator, environment

from incident_platform.contracts.baselines import B1, B2
from incident_platform.contracts.incident_reply import HUMAN_HANDOFF
from incident_platform.experiments.inputs.evidence_run_records import (
    EVIDENCE_SHARED_SETTINGS_HASH_RULE,
)
from incident_platform.experiments.inputs.input_hashes import (
    encode_saved_comparison_fields,
    make_saved_run_hash,
)
from incident_platform.experiments.inputs.paired_hashes import hash_raw_and_state_config
from incident_platform.experiments.runs.evidence_batch import BatchPreflightError
from incident_platform.experiments.runs.paired_runner import PairedAttemptLog, run_paired_attempt
from incident_platform.experiments.storage.paired_records import (
    RawAndStateRunSettings,
    parse_raw_and_state_settings,
)
from incident_platform.experiments.storage.run_records import (
    RUN_CANCELLED,
    RUN_COMPLETED,
    RUN_FAILED,
    FactorReference,
)
from incident_platform.inference import (
    AdapterResponse,
    FakeInferenceAdapter,
    FakeReply,
    InferenceRequest,
)
from incident_platform.output.acceptance import (
    ACCEPTANCE_CANCELLED,
    ACCEPTANCE_FAILED,
    ACCEPTANCE_REJECTED,
)
from incident_platform.output.full_acceptance import (
    FullAcceptanceBinding,
    FullAcceptanceDependencyError,
)
from incident_platform.output.full_validator import VerificationClaim
from incident_platform.output.policy import (
    AcceptancePolicyBundle,
    AcceptancePolicyError,
    acceptance_policy_hash,
    dump_acceptance_policy,
    load_acceptance_policy_json,
    parse_acceptance_policy,
)
from incident_platform.tracing.model import (
    TRACE_ACTION_CANCELLED,
    TRACE_ACTION_ERROR,
    FinishedEvent,
    ValidationOperation,
    VerificationOperation,
)


def bundle() -> AcceptancePolicyBundle:
    return parse_acceptance_policy(
        {
            "schema_id": "state_output_policy",
            "policy": {
                "policy_id": "synthetic-one-shot",
                "policy_version": "check_output_limits",
                "max_retrievals": 0,
                "max_replans": 0,
                "max_agent_calls": 1,
                "max_raw_output_chars": 100000,
            },
            "assessor": {
                "kind": "in_process",
                "implementation_id": "synthetic-checker",
                "implementation_version": "test_claim_checks",
                "settings": {"make_test_output": "observed"},
            },
            "assessor_timeout_ms": 1000,
            "handoff_decision_requested": "Review the synthetic conclusion.",
        }
    )


class Assessor:
    def __init__(
        self, status: Literal["supported", "unsupported", "uncertain"] = "supported"
    ) -> None:
        self.calls: list[tuple[VerificationClaim, ...]] = []
        self.status = status

    async def assess(self, claims: tuple[VerificationClaim, ...]) -> object:
        self.calls.append(claims)
        return [
            {
                "claim_id": c.claim_id,
                "status": self.status
                if c.statement == "Received evidence." and c.evidence
                else "unsupported",
                "reason": "Synthetic make_test_output only.",
                "evidence_refs": [r.model_dump() for r in c.original.evidence_refs],
                "sop_refs": [],
                "digital_twin_refs": [],
            }
            for c in claims
        ]


class Adapter:
    provider = "fake"

    def __init__(self, *, invalid: bool = False) -> None:
        self.received: list[InferenceRequest] = []
        self.invalid = invalid

    async def generate(self, request: InferenceRequest) -> AdapterResponse:
        self.received.append(request)
        ctx = json.loads(request.messages[1].content)["output_context"]
        document = {
            "schema_id": "state_output",
            "run_id": request.context.run_id,
            "incident_id": request.context.incident_id,
            "basis": ctx["basis"],
            "assessment": {
                "summary": "Received evidence.",
                "claims": [
                    {
                        "claim_id": "received",
                        "statement": "Received evidence.",
                        "evidence_refs": ctx["evidence_sources"],
                        "sop_refs": [],
                        "digital_twin_refs": [],
                    }
                ],
            },
            "recommended_decision": "human_handoff",
            "proposed_actions": [],
            "unresolved_conflicts": [],
            "mandatory_missing_information": [],
            "outcome": {
                "status": "human_handoff",
                "reason": "Synthetic make_test_output.",
                "operator_decision_requested": "Review the synthetic conclusion.",
            },
        }
        if self.invalid:
            document["incident_id"] = "wrong-incident"
        return await FakeInferenceAdapter(
            [FakeReply(completion_text=json.dumps(document))]
        ).generate(request)


def configured(
    flag: str = B2, policy: AcceptancePolicyBundle | None = None
) -> RawAndStateRunSettings:
    chosen = policy or bundle()
    doc = configuration(flag).model_dump(mode="json", exclude_unset=True)
    doc["common_factors"]["validator"] = FactorReference.resolved(
        "full-output-acceptance",
        acceptance_policy_hash(chosen),
    ).model_dump()
    doc["common_factors"]["output"] = "state_output"
    candidate = parse_raw_and_state_settings(doc)
    return candidate.model_copy(
        update={
            "config_hash": hash_raw_and_state_config(candidate),
            "comparison_inputs_hash": make_saved_run_hash(
                encode_saved_comparison_fields(candidate), EVIDENCE_SHARED_SETTINGS_HASH_RULE
            ),
        }
    )


def binding(
    assessor: Assessor | None = None, policy: AcceptancePolicyBundle | None = None
) -> FullAcceptanceBinding:
    chosen = policy or bundle()
    return FullAcceptanceBinding(chosen, chosen.assessor, assessor or Assessor(), make_test_output().sources)


def limits():
    return TRACE_LIMITS.model_copy(
        update={
            "max_actions": TRACE_LIMITS.max_actions + 2,
            "max_events": TRACE_LIMITS.max_events + 4,
            "max_total_bytes": TRACE_LIMITS.max_total_bytes + 100000,
        }
    )


@pytest.mark.parametrize("flag", [B1, B2])
async def test_real_common_gate_keeps_policy_basis_sources_and_assessment(flag: str) -> None:
    adapter, assessor, unused_validator = Adapter(), Assessor(), StubValidator()
    log = PairedAttemptLog()
    result = await run_paired_attempt(
        configured(flag),
        environment(adapter, unused_validator),
        log,
        trace_limits=limits(),
        acceptance=binding(assessor),
    )
    assert result.record.execution_status == RUN_COMPLETED
    assert result.record.final_outcome == HUMAN_HANDOFF
    assert result.acceptance is not None and result.acceptance.result.outcome == HUMAN_HANDOFF
    assert result.acceptance.bundle == bundle()
    assert result.acceptance.context.counts.agent_call_count == 1
    assert len(assessor.calls) == 1 and all(c.evidence for c in assessor.calls[0])
    assert not unused_validator.calls
    assert (result.state_history is None) == (flag == B1)
    assert len(adapter.received) == 1 and result.record.usage.llm_calls.value == 1
    events = [e for e in result.action_trace.events if isinstance(e, FinishedEvent)]
    assert sum(isinstance(e.details.operation, ValidationOperation) for e in events) == 1
    assert sum(isinstance(e.details.operation, VerificationOperation) for e in events) == 1
    assert result.action_trace.trace_status == "sealed"


@pytest.mark.parametrize("change", ["policy", "assessor", "output", "missing_binding"])
async def test_changed_output_binding_is_rejected_before_run(change: str) -> None:
    chosen = bundle()
    installed = binding(policy=chosen)
    config = configured(policy=chosen)
    if change == "policy":
        doc = dump_acceptance_policy(chosen)
        doc["policy"]["max_retrievals"] = 1
        installed = replace(installed, bundle=parse_acceptance_policy(doc))
    elif change == "assessor":
        installed = replace(
            installed,
            assessor_identity=chosen.assessor.model_copy(update={"implementation_version": "different_claim_checks"}),
        )
    elif change == "output":
        config = config.model_copy(
            update={
                "common_factors": config.common_factors.model_copy(
                    update={"output": "report_output"}
                )
            }
        )
    adapter, log = Adapter(), PairedAttemptLog()
    with pytest.raises(BatchPreflightError):
        await run_paired_attempt(
            config,
            environment(adapter),
            log,
            trace_limits=limits(),
            acceptance=None if change == "missing_binding" else installed,
        )
    assert not adapter.received and not log.attempts


async def test_invalid_reply_skips_assessor_and_other_validator() -> None:
    assessor = Assessor()
    result = await run_paired_attempt(
        configured(),
        environment(Adapter(invalid=True)),
        PairedAttemptLog(),
        trace_limits=limits(),
        acceptance=binding(assessor),
    )
    assert result.record.failure_class == "invalid_output" and not assessor.calls
    assert result.acceptance is not None and result.acceptance.result.outcome == ACCEPTANCE_REJECTED


@pytest.mark.parametrize("status", ["unsupported", "uncertain"])
async def test_semantic_failure_is_handoff_not_accepted_recommendation(status) -> None:
    result = await run_paired_attempt(
        configured(),
        environment(Adapter()),
        PairedAttemptLog(),
        trace_limits=limits(),
        acceptance=binding(Assessor(status)),
    )
    assert result.acceptance is not None
    assert result.acceptance.result.outcome == HUMAN_HANDOFF
    assert result.acceptance.result.output is None and not result.acceptance.result.is_accepted


@pytest.mark.parametrize("cancel", [False, True])
async def test_failed_assessment_saves_a_safe_error(cancel: bool) -> None:
    class Broken(Assessor):
        async def assess(self, claims):
            if cancel:
                raise asyncio.CancelledError("PRIVATE")
            raise RuntimeError("PRIVATE")

    log = PairedAttemptLog()

    async def run():
        return await run_paired_attempt(
            configured(),
            environment(Adapter()),
            log,
            trace_limits=limits(),
            acceptance=binding(Broken()),
        )

    if cancel:
        with pytest.raises(asyncio.CancelledError):
            await run()
    else:
        with pytest.raises(FullAcceptanceDependencyError):
            await run()
        assert log.attempts[0].record.failure_class == "runner_error"
    assert len(log.attempts) == 1 and "PRIVATE" not in repr(log.attempts)
    assert log.attempts[0].acceptance.result.outcome == (ACCEPTANCE_CANCELLED if cancel else ACCEPTANCE_FAILED)


async def test_assessor_timeout_keeps_a_separate_cancellation_result() -> None:
    class Hung(Assessor):
        async def assess(self, claims):
            await asyncio.Event().wait()

    doc = dump_acceptance_policy(bundle())
    doc["assessor_timeout_ms"] = 1
    chosen = parse_acceptance_policy(doc)
    log = PairedAttemptLog()
    with pytest.raises(FullAcceptanceDependencyError):
        await run_paired_attempt(
            configured(policy=chosen),
            environment(Adapter()),
            log,
            trace_limits=limits(),
            acceptance=binding(Hung(), chosen),
        )
    assert log.attempts[0].record.failure_class == "runner_error"
    assert log.attempts[0].acceptance.result.outcome == ACCEPTANCE_FAILED


def test_policy_round_trip_checks_the_hash_and_copies_nested_settings() -> None:
    value = bundle()
    assert load_acceptance_policy_json(json.dumps(dump_acceptance_policy(value))) == value
    before = acceptance_policy_hash(value)
    copy = parse_acceptance_policy(value)
    value.assessor.settings["make_test_output"] = "changed"
    assert copy.assessor.settings["make_test_output"] == "observed"
    assert acceptance_policy_hash(value) != before
    doc = dump_acceptance_policy(copy)
    doc["schema_version"] = "unexpected_format"
    with pytest.raises(AcceptancePolicyError) as rejected:
        parse_acceptance_policy(doc)
    assert ("extra_forbidden", ("schema_version",)) in {
        (item.code, item.loc) for item in rejected.value.violations
    }
    with pytest.raises(AcceptancePolicyError):
        parse_acceptance_policy([])
    doc = dump_acceptance_policy(copy)
    doc["extra"] = True
    with pytest.raises(AcceptancePolicyError):
        parse_acceptance_policy(doc)


@pytest.mark.parametrize("change", ["role", "zero_calls"])
async def test_unsupported_one_shot_policy_rejects_before_inference(change: str) -> None:
    doc = dump_acceptance_policy(bundle())
    if change == "role":
        doc["assessor"]["kind"] = "verification_role"
    else:
        doc["policy"]["max_agent_calls"] = 0
    policy = parse_acceptance_policy(doc)
    adapter = Adapter()
    with pytest.raises(BatchPreflightError):
        await run_paired_attempt(
            configured(policy=policy),
            environment(adapter),
            PairedAttemptLog(),
            trace_limits=limits(),
            acceptance=binding(policy=policy),
        )
    assert not adapter.received


async def test_raw_run_reads_evidence_without_loading_state(monkeypatch) -> None:
    installed = binding()

    def forbidden_state(*args, **kwargs):
        raise AssertionError("B1 must not construct or bind State")

    monkeypatch.setattr(
        "incident_platform.output.full_acceptance.bind_incident_state", forbidden_state
    )
    monkeypatch.setattr("incident_platform.experiments.runs.paired_runner.EvidenceStateSession", forbidden_state)

    class NoStateReader:
        resolver_id = "test-unused"
        source_rules = "check_saved_evidence"

        def evidence_json(self, reference):
            raise AssertionError("evidence must come from attempt ingestion")

        def history_for(self, state):
            raise AssertionError("B1 must not consult State history")

        def sop_json(self, reference):
            raise AssertionError("no SOP claimed")

    result = await run_paired_attempt(
        configured(B1),
        environment(Adapter()),
        PairedAttemptLog(),
        trace_limits=limits(),
        acceptance=replace(installed, source_reader=NoStateReader()),
    )
    assert result.record.execution_status == RUN_COMPLETED and result.record.final_state is None
    context = result.acceptance.context.model_dump(mode="json")
    assert context["basis"]["kind"] == "raw_evidence" and "state" not in context["basis"]


async def test_valid_json_still_fails_the_raw_output_size_limit() -> None:
    doc = dump_acceptance_policy(bundle())
    doc["policy"]["max_raw_output_chars"] = 1
    chosen, assessor = parse_acceptance_policy(doc), Assessor()
    result = await run_paired_attempt(
        configured(policy=chosen),
        environment(Adapter()),
        PairedAttemptLog(),
        trace_limits=limits(),
        acceptance=binding(assessor, chosen),
    )
    assert result.record.execution_status == RUN_FAILED and not assessor.calls
    assert result.acceptance.result.violations[0].code == "OUTPUT_TOO_LARGE"


async def test_trace_admission_failure_keeps_output_but_cannot_accept() -> None:
    from incident_platform.tracing.errors import TraceValidationError
    from incident_platform.tracing.model import TraceLimits

    narrow = TraceLimits.model_validate(
        {**TRACE_LIMITS.model_dump(), "max_actions": 1, "max_events": 2}
    )
    log = PairedAttemptLog()
    with pytest.raises(TraceValidationError):
        await run_paired_attempt(
            configured(B1), environment(Adapter()), log, trace_limits=narrow, acceptance=binding()
        )
    assert len(log.attempts) == 1 and log.attempts[0].record.execution_status == RUN_FAILED
    assert (
        log.attempts[0].artifacts.raw_output is not None
        and log.attempts[0].acceptance.result is None
    )


async def test_paired_export_rejects_full_acceptance_without_its_saved_details(tmp_path) -> None:
    from test_batch_archive_with_sources import plan

    from incident_platform.experiments.storage.batch_export import ExportIntegrityError
    from incident_platform.experiments.storage.paired_archive import save_paired_archive

    result = await run_paired_attempt(
        configured(),
        environment(Adapter()),
        PairedAttemptLog(),
        trace_limits=limits(),
        acceptance=binding(),
    )
    with pytest.raises(ExportIntegrityError, match="acceptance companion"):
        save_paired_archive(
            tmp_path / "out",
            plan=plan(),
            catalog=CATALOG,
            attempts=(result,),
            export_id="full-test",
            created_at="2026-10-25T00:00:00.000Z",
        )
    assert not (tmp_path / "out").exists()


def test_policy_rejects_unsafe_original_attributes_and_numbers() -> None:
    value = bundle()
    bad = value.model_copy(update={"unexpected": True})
    with pytest.raises(AcceptancePolicyError):
        parse_acceptance_policy(bad)
    doc = dump_acceptance_policy(value)
    doc["assessor"]["settings"]["unsafe"] = float("nan")
    with pytest.raises(AcceptancePolicyError):
        parse_acceptance_policy(doc)
    error = AcceptancePolicyError(())
    assert error.to_dict() == {"violations": []}


async def test_verification_trace_admission_failure_does_not_refinish_validation() -> None:
    from incident_platform.tracing.model import TraceLimits

    narrow = TraceLimits.model_validate(
        {**TRACE_LIMITS.model_dump(), "max_actions": 2, "max_events": 4}
    )
    log, assessor = PairedAttemptLog(), Assessor()
    with pytest.raises(FullAcceptanceDependencyError):
        await run_paired_attempt(
            configured(B1),
            environment(Adapter()),
            log,
            trace_limits=narrow,
            acceptance=binding(assessor),
        )
    assert not assessor.calls
    result = log.attempts[0]
    assert (
        result.record.failure_class == "runner_error"
        and result.acceptance.result.outcome == ACCEPTANCE_FAILED
    )
    assert result.action_trace.trace_status == "sealed"


def test_paired_archive_requires_saved_details_for_full_acceptance(tmp_path) -> None:
    from test_batch_archive_with_sources import plan, rewrite, write_bundle

    from incident_platform.experiments.storage.batch_export import ExportIntegrityError
    from incident_platform.experiments.storage.paired_archive import check_saved_paired_runs

    root = tmp_path / "missing-acceptance-details"
    manifest = write_bundle(root, plan())
    relative = manifest.config_refs[0]
    doc = json.loads((root / relative).read_text())
    doc["common_factors"]["validator"] = FactorReference.resolved(
        "full-output-acceptance",
        acceptance_policy_hash(bundle()),
    ).model_dump()
    rewrite(root, relative, doc)
    with pytest.raises(ExportIntegrityError, match="acceptance companion"):
        check_saved_paired_runs(root)


def test_policy_writer_rejects_full_profile_even_before_first_attempt(tmp_path) -> None:
    from test_batch_archive_with_sources import plan

    from incident_platform.experiments.storage.batch_export import ExportIntegrityError
    from incident_platform.experiments.storage.paired_archive import save_paired_archive

    plan_data = plan()
    doc = plan_data.model_dump(mode="python", exclude_unset=True)
    doc["case_plan"]["common_factors"]["validator"] = FactorReference.resolved(
        "full-output-acceptance",
        acceptance_policy_hash(bundle()),
    ).model_dump()
    plan_data = type(plan_data).model_validate(doc)
    with pytest.raises(ExportIntegrityError, match="acceptance companion"):
        save_paired_archive(
            tmp_path / "new",
            plan=plan_data,
            catalog=CATALOG,
            attempts=(),
            export_id="full-test",
            created_at="2026-10-25T00:00:00.000Z",
        )
    assert not (tmp_path / "new").exists()


async def test_provider_error_saves_policy_without_acceptance() -> None:
    adapter = FakeInferenceAdapter([FakeReply(error=RuntimeError("private provider error"))])
    result = await run_paired_attempt(
        configured(),
        environment(adapter),
        PairedAttemptLog(),
        trace_limits=limits(),
        acceptance=binding(),
    )
    assert result.record.failure_class == "provider_error"
    assert result.acceptance.bundle == bundle()
    assert result.acceptance.context is not None and result.acceptance.result is None


def test_policy_nested_json_array_settings_roundtrip_without_loss() -> None:
    doc = dump_acceptance_policy(bundle())
    doc["assessor"]["settings"]["role"] = {
        "state_fields": ["evidence_refs", "risk_severity"],
        "nested": [{"enabled": True, "values": [None, 1, "x"]}],
    }
    policy = parse_acceptance_policy(doc)
    assert dump_acceptance_policy(policy) == doc
    assert load_acceptance_policy_json(json.dumps(doc)) == policy
    assert acceptance_policy_hash(parse_acceptance_policy(policy)) == acceptance_policy_hash(
        policy
    )


async def test_assessor_descriptor_comparison_does_not_equate_boolean_and_integer() -> None:
    doc = dump_acceptance_policy(bundle())
    doc["assessor"]["settings"] = {"enabled": True}
    policy = parse_acceptance_policy(doc)
    installed = binding(policy=policy)
    wrong = policy.assessor.model_copy(update={"settings": {"enabled": 1}})
    with pytest.raises(BatchPreflightError):
        await run_paired_attempt(
            configured(policy=policy),
            environment(Adapter()),
            PairedAttemptLog(),
            trace_limits=limits(),
            acceptance=replace(installed, assessor_identity=wrong),
        )


@pytest.mark.parametrize("external_cancel", [False, True])
@pytest.mark.parametrize("late_error", [False, True])
async def test_uncooperative_assessor_cannot_swallow_deadline_or_caller_cancellation(
    external_cancel: bool,
    late_error: bool,
) -> None:
    started, saw_cancellation = asyncio.Event(), asyncio.Event()
    release, finished = asyncio.Event(), asyncio.Event()
    errors: list[dict[str, object]] = []
    loop = asyncio.get_running_loop()
    previous_handler = loop.get_exception_handler()
    loop.set_exception_handler(lambda _loop, context: errors.append(context))

    class SwallowsCancellation(Assessor):
        async def assess(self, claims: tuple[VerificationClaim, ...]) -> object:
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                saw_cancellation.set()
                try:
                    await release.wait()
                    if late_error:
                        raise RuntimeError("PRIVATE late assessor failure")
                    return await super().assess(claims)
                finally:
                    finished.set()

    doc = dump_acceptance_policy(bundle())
    doc["assessor_timeout_ms"] = 5000 if external_cancel else 1
    policy, log = parse_acceptance_policy(doc), PairedAttemptLog()
    task = asyncio.create_task(
        run_paired_attempt(
            configured(policy=policy),
            environment(Adapter()),
            log,
            trace_limits=limits(),
            acceptance=binding(SwallowsCancellation(), policy),
        )
    )
    try:
        await started.wait()
        if external_cancel:
            task.cancel("original caller cancellation")
        done, _ = await asyncio.wait({task}, timeout=1)
        assert done == {task}, "the supervisor must not await an uncooperative assessor"
        if external_cancel:
            with pytest.raises(asyncio.CancelledError, match="original caller cancellation"):
                await task
        else:
            with pytest.raises(FullAcceptanceDependencyError):
                await task
        await saw_cancellation.wait()
        assert not release.is_set() and len(log.attempts) == 1
        result = log.attempts[0]
        assert result.record.execution_status == (RUN_CANCELLED if external_cancel else RUN_FAILED)
        assert result.acceptance.result.outcome == (ACCEPTANCE_CANCELLED if external_cancel else ACCEPTANCE_FAILED)
        assert result.acceptance.result.verification is None
        verification = [
            e
            for e in result.action_trace.events
            if isinstance(e, FinishedEvent)
            and isinstance(e.details.operation, VerificationOperation)
        ]
        assert len(verification) == 1
        assert verification[0].details.status == (TRACE_ACTION_CANCELLED if external_cancel else TRACE_ACTION_ERROR)
        saved = result.acceptance
        release.set()
        await finished.wait()
        await asyncio.sleep(0)  # the shared abandonment callback retrieves the late outcome
        assert result.acceptance is saved and len(log.attempts) == 1
        assert not errors
    finally:
        release.set()
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await finished.wait()
        await asyncio.sleep(0)
        loop.set_exception_handler(previous_handler)


@pytest.mark.parametrize("flag", [B1, B2])
@pytest.mark.parametrize("completion", [None, "", "   "])
async def test_absent_and_present_empty_responses_remain_failed_with_honest_observations(
    flag: str, completion: str | None,
) -> None:
    assessor = Assessor()
    attempt = await run_paired_attempt(
        configured(flag),
        environment(FakeInferenceAdapter([FakeReply(completion_text=completion)])),
        PairedAttemptLog(), trace_limits=limits(), acceptance=binding(assessor),
    )
    assert attempt.record.execution_status == RUN_FAILED
    assert attempt.record.failure_class == "invalid_output"
    assert attempt.record.final_outcome is None
    assert attempt.artifacts.raw_output == completion
    assert attempt.acceptance is not None
    if completion is None:
        assert attempt.acceptance.result is None
    else:
        assert attempt.acceptance.result is not None
        assert attempt.acceptance.result.outcome == ACCEPTANCE_REJECTED
        assert attempt.acceptance.result.output is None
    assert not assessor.calls
