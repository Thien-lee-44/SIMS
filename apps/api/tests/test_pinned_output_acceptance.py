"""One-shot common acceptance is independently assessed and frozen before effects."""

import asyncio
import json
from dataclasses import replace
from typing import Literal

import pytest
from full_output_fixtures import fixture
from test_b1_pilot_runner import CATALOG, StubValidator, environment
from test_source_bound_batch_runner import TRACE_LIMITS, configuration

from incident_platform.contracts.envelope import EnvelopeError
from incident_platform.experiments.batch import BatchPreflightError
from incident_platform.experiments.full_acceptance import (
    FullAcceptanceBinding,
    FullAcceptanceDependencyError,
)
from incident_platform.experiments.identities import _hash, _shared_bytes
from incident_platform.experiments.paired_identities import _config_hash
from incident_platform.experiments.paired_records import (
    ExperimentConfigV3,
    parse_experiment_config_v3,
)
from incident_platform.experiments.paired_runner import InMemoryAttemptLogV3, run_attempt_v3
from incident_platform.experiments.pilot_records import SHARED_FACTORS_PROJECTION_ID
from incident_platform.experiments.records import FactorReference
from incident_platform.inference import (
    AdapterResponse,
    FakeInferenceAdapter,
    FakeReply,
    InferenceRequest,
)
from incident_platform.output.full_validator import VerificationClaim
from incident_platform.output.policy import (
    AcceptancePolicyBundle,
    AcceptancePolicyError,
    acceptance_policy_version,
    dump_acceptance_policy,
    load_acceptance_policy_json,
    parse_acceptance_policy,
)
from incident_platform.tracing.model import (
    FinishedEvent,
    ValidationOperation,
    VerificationOperation,
)


def bundle() -> AcceptancePolicyBundle:
    return parse_acceptance_policy(
        {
            "schema_id": "acceptance_policy_bundle",
            "schema_version": "1.0.0",
            "validator_version": "full-output-validator-r1",
            "output_schema_version": "2.0.0",
            "policy": {
                "policy_id": "synthetic-one-shot",
                "policy_version": "r1",
                "max_retrievals": 0,
                "max_replans": 0,
                "max_agent_calls": 1,
                "max_raw_output_chars": 100000,
            },
            "assessor": {
                "kind": "in_process",
                "implementation_id": "synthetic-checker",
                "implementation_version": "r1",
                "settings": {"fixture": "observed"},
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
                "reason": "Synthetic fixture only.",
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
            "schema_id": "structured_output",
            "schema_version": "2.0.0",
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
            "terminal": {
                "status": "human_handoff",
                "reason": "Synthetic fixture.",
                "operator_decision_requested": "Review the synthetic conclusion.",
            },
        }
        if self.invalid:
            document["incident_id"] = "wrong-incident"
        return await FakeInferenceAdapter(
            [FakeReply(completion_text=json.dumps(document))]
        ).generate(request)


def configured(
    flag: str = "B2", policy: AcceptancePolicyBundle | None = None
) -> ExperimentConfigV3:
    chosen = policy or bundle()
    doc = configuration(flag).model_dump(mode="json", exclude_unset=True)
    doc["common_factors"]["validator"] = FactorReference.resolved(
        "full-output-acceptance",
        acceptance_policy_version(chosen),
    ).model_dump()
    doc["common_factors"]["output"] = FactorReference.resolved(
        "structured_output", "2.0.0"
    ).model_dump()
    candidate = parse_experiment_config_v3(doc)
    return candidate.model_copy(
        update={
            "config_hash": _config_hash(candidate),
            "shared_factors_fingerprint": _hash(
                _shared_bytes(candidate), SHARED_FACTORS_PROJECTION_ID
            ),
        }
    )


def binding(
    assessor: Assessor | None = None, policy: AcceptancePolicyBundle | None = None
) -> FullAcceptanceBinding:
    chosen = policy or bundle()
    return FullAcceptanceBinding(chosen, chosen.assessor, assessor or Assessor(), fixture().sources)


def limits():
    return TRACE_LIMITS.model_copy(
        update={
            "max_actions": TRACE_LIMITS.max_actions + 2,
            "max_events": TRACE_LIMITS.max_events + 4,
            "max_total_bytes": TRACE_LIMITS.max_total_bytes + 100000,
        }
    )


@pytest.mark.parametrize("flag", ["B1", "B2"])
async def test_real_common_gate_retains_policy_basis_sources_and_assessment(flag: str) -> None:
    adapter, assessor, legacy = Adapter(), Assessor(), StubValidator()
    log = InMemoryAttemptLogV3()
    result = await run_attempt_v3(
        configured(flag),
        environment(adapter, legacy),
        log,
        trace_limits=limits(),
        acceptance=binding(assessor),
    )
    assert result.record.execution_status == "completed"
    assert result.record.terminal_outcome == "human_handoff"
    assert result.acceptance is not None and result.acceptance.result.outcome == "human_handoff"
    assert result.acceptance.bundle == bundle()
    assert result.acceptance.context.counts.agent_call_count == 1
    assert len(assessor.calls) == 1 and all(c.evidence for c in assessor.calls[0])
    assert not legacy.calls
    assert (result.state_history is None) == (flag == "B1")
    assert len(adapter.received) == 1 and result.record.usage.llm_calls.value == 1
    events = [e for e in result.action_trace.events if isinstance(e, FinishedEvent)]
    assert sum(isinstance(e.details.operation, ValidationOperation) for e in events) == 1
    assert sum(isinstance(e.details.operation, VerificationOperation) for e in events) == 1
    assert result.action_trace.capture_status == "sealed"


@pytest.mark.parametrize("change", ["policy", "assessor", "output", "missing_binding"])
async def test_frozen_binding_mismatch_rejects_before_any_effect(change: str) -> None:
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
            assessor_identity=chosen.assessor.model_copy(update={"implementation_version": "r2"}),
        )
    elif change == "output":
        config = config.model_copy(
            update={
                "common_factors": config.common_factors.model_copy(
                    update={"output": FactorReference.resolved("structured_output", "1.0.0")}
                )
            }
        )
    adapter, log = Adapter(), InMemoryAttemptLogV3()
    with pytest.raises(BatchPreflightError):
        await run_attempt_v3(
            config,
            environment(adapter),
            log,
            trace_limits=limits(),
            acceptance=None if change == "missing_binding" else installed,
        )
    assert not adapter.received and not log.attempts


async def test_deterministic_failure_never_calls_assessor_or_legacy_validator() -> None:
    assessor = Assessor()
    result = await run_attempt_v3(
        configured(),
        environment(Adapter(invalid=True)),
        InMemoryAttemptLogV3(),
        trace_limits=limits(),
        acceptance=binding(assessor),
    )
    assert result.record.failure_class == "invalid_output" and not assessor.calls
    assert result.acceptance is not None and result.acceptance.result.outcome == "rejected"


@pytest.mark.parametrize("status", ["unsupported", "uncertain"])
async def test_semantic_failure_is_handoff_not_accepted_recommendation(status) -> None:
    result = await run_attempt_v3(
        configured(),
        environment(Adapter()),
        InMemoryAttemptLogV3(),
        trace_limits=limits(),
        acceptance=binding(Assessor(status)),
    )
    assert result.acceptance is not None
    assert result.acceptance.result.outcome == "human_handoff"
    assert result.acceptance.result.output is None and not result.acceptance.result.is_accepted


@pytest.mark.parametrize("cancel", [False, True])
async def test_assessor_failure_retained_without_leaking_details(cancel: bool) -> None:
    class Broken(Assessor):
        async def assess(self, claims):
            if cancel:
                raise asyncio.CancelledError("PRIVATE")
            raise RuntimeError("PRIVATE")

    log = InMemoryAttemptLogV3()

    async def run():
        return await run_attempt_v3(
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
    assert log.attempts[0].acceptance.result.outcome == ("cancelled" if cancel else "failed")


async def test_assessor_timeout_is_bounded_and_not_external_cancellation() -> None:
    class Hung(Assessor):
        async def assess(self, claims):
            await asyncio.Event().wait()

    doc = dump_acceptance_policy(bundle())
    doc["assessor_timeout_ms"] = 1
    chosen = parse_acceptance_policy(doc)
    log = InMemoryAttemptLogV3()
    with pytest.raises(FullAcceptanceDependencyError):
        await run_attempt_v3(
            configured(policy=chosen),
            environment(Adapter()),
            log,
            trace_limits=limits(),
            acceptance=binding(Hung(), chosen),
        )
    assert log.attempts[0].record.failure_class == "runner_error"
    assert log.attempts[0].acceptance.result.outcome == "failed"


def test_policy_exact_read_hash_and_nested_settings_snapshot() -> None:
    value = bundle()
    assert load_acceptance_policy_json(json.dumps(dump_acceptance_policy(value))) == value
    before = acceptance_policy_version(value)
    copy = parse_acceptance_policy(value)
    value.assessor.settings["fixture"] = "changed"
    assert copy.assessor.settings["fixture"] == "observed"
    assert acceptance_policy_version(value) != before
    doc = dump_acceptance_policy(copy)
    doc["schema_version"] = "1.1.0"
    with pytest.raises(EnvelopeError):
        parse_acceptance_policy(doc)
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
        await run_attempt_v3(
            configured(policy=policy),
            environment(adapter),
            InMemoryAttemptLogV3(),
            trace_limits=limits(),
            acceptance=binding(policy=policy),
        )
    assert not adapter.received


async def test_raw_b1_never_accesses_state_or_external_evidence_ownership(monkeypatch) -> None:
    installed = binding()

    def forbidden_state(*args, **kwargs):
        raise AssertionError("B1 must not construct or bind State")

    monkeypatch.setattr(
        "incident_platform.experiments.full_acceptance.bind_incident_state", forbidden_state
    )
    monkeypatch.setattr("incident_platform.experiments.paired_runner.B2StateSession", forbidden_state)

    class NoStateReader:
        resolver_id = "test-unused"
        resolver_rules_version = "r1"

        def evidence_json(self, reference):
            raise AssertionError("evidence must come from attempt ingestion")

        def history_for(self, state):
            raise AssertionError("B1 must not consult State history")

        def sop_json(self, reference):
            raise AssertionError("no SOP claimed")

    result = await run_attempt_v3(
        configured("B1"),
        environment(Adapter()),
        InMemoryAttemptLogV3(),
        trace_limits=limits(),
        acceptance=replace(installed, source_reader=NoStateReader()),
    )
    assert result.record.execution_status == "completed" and result.record.final_state is None
    context = result.acceptance.context.model_dump(mode="json")
    assert context["basis"]["kind"] == "raw_evidence" and "state" not in context["basis"]


async def test_policy_raw_size_bound_cannot_be_overridden_by_valid_json() -> None:
    doc = dump_acceptance_policy(bundle())
    doc["policy"]["max_raw_output_chars"] = 1
    chosen, assessor = parse_acceptance_policy(doc), Assessor()
    result = await run_attempt_v3(
        configured(policy=chosen),
        environment(Adapter()),
        InMemoryAttemptLogV3(),
        trace_limits=limits(),
        acceptance=binding(assessor, chosen),
    )
    assert result.record.execution_status == "failed" and not assessor.calls
    assert result.acceptance.result.violations[0].code == "OUTPUT_TOO_LARGE"


async def test_trace_admission_failure_keeps_output_but_cannot_accept() -> None:
    from incident_platform.tracing.errors import TraceValidationError
    from incident_platform.tracing.model import TraceLimits

    narrow = TraceLimits.model_validate(
        {**TRACE_LIMITS.model_dump(), "max_actions": 1, "max_events": 2}
    )
    log = InMemoryAttemptLogV3()
    with pytest.raises(TraceValidationError):
        await run_attempt_v3(
            configured("B1"), environment(Adapter()), log, trace_limits=narrow, acceptance=binding()
        )
    assert len(log.attempts) == 1 and log.attempts[0].record.execution_status == "failed"
    assert (
        log.attempts[0].artifacts.raw_output is not None
        and log.attempts[0].acceptance.result is None
    )


async def test_legacy_export_cannot_silently_drop_full_acceptance(tmp_path) -> None:
    from test_source_bound_batch_archive import plan

    from incident_platform.experiments.export import ExportIntegrityError
    from incident_platform.experiments.paired_archive import write_v3_export

    result = await run_attempt_v3(
        configured(),
        environment(Adapter()),
        InMemoryAttemptLogV3(),
        trace_limits=limits(),
        acceptance=binding(),
    )
    with pytest.raises(ExportIntegrityError, match="acceptance companion"):
        write_v3_export(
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
    log, assessor = InMemoryAttemptLogV3(), Assessor()
    with pytest.raises(FullAcceptanceDependencyError):
        await run_attempt_v3(
            configured("B1"),
            environment(Adapter()),
            log,
            trace_limits=narrow,
            acceptance=binding(assessor),
        )
    assert not assessor.calls
    result = log.attempts[0]
    assert (
        result.record.failure_class == "runner_error"
        and result.acceptance.result.outcome == "failed"
    )
    assert result.action_trace.capture_status == "sealed"


def test_legacy_archive_reader_rejects_full_policy_label_without_companion(tmp_path) -> None:
    from test_source_bound_batch_archive import plan, rewrite, write_bundle

    from incident_platform.experiments.export import ExportIntegrityError
    from incident_platform.experiments.paired_archive import verify_v3_export

    root = tmp_path / "legacy"
    manifest = write_bundle(root, plan())
    relative = manifest.config_refs[0]
    doc = json.loads((root / relative).read_text())
    doc["common_factors"]["validator"] = FactorReference.resolved(
        "full-output-acceptance",
        acceptance_policy_version(bundle()),
    ).model_dump()
    rewrite(root, relative, doc)
    with pytest.raises(ExportIntegrityError, match="acceptance companion"):
        verify_v3_export(root)


def test_policy_writer_rejects_full_profile_even_before_first_attempt(tmp_path) -> None:
    from test_source_bound_batch_archive import plan

    from incident_platform.experiments.export import ExportIntegrityError
    from incident_platform.experiments.paired_archive import write_v3_export

    frozen = plan()
    doc = frozen.model_dump(mode="python", exclude_unset=True)
    doc["pilot_plan"]["common_factors"]["validator"] = FactorReference.resolved(
        "full-output-acceptance",
        acceptance_policy_version(bundle()),
    ).model_dump()
    frozen = type(frozen).model_validate(doc)
    with pytest.raises(ExportIntegrityError, match="acceptance companion"):
        write_v3_export(
            tmp_path / "new",
            plan=frozen,
            catalog=CATALOG,
            attempts=(),
            export_id="full-test",
            created_at="2026-10-25T00:00:00.000Z",
        )
    assert not (tmp_path / "new").exists()


async def test_provider_failure_retains_frozen_policy_without_fabricating_acceptance() -> None:
    adapter = FakeInferenceAdapter([FakeReply(error=RuntimeError("private provider error"))])
    result = await run_attempt_v3(
        configured(),
        environment(adapter),
        InMemoryAttemptLogV3(),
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
    assert acceptance_policy_version(parse_acceptance_policy(policy)) == acceptance_policy_version(
        policy
    )


async def test_assessor_descriptor_comparison_does_not_equate_boolean_and_integer() -> None:
    doc = dump_acceptance_policy(bundle())
    doc["assessor"]["settings"] = {"enabled": True}
    policy = parse_acceptance_policy(doc)
    installed = binding(policy=policy)
    wrong = policy.assessor.model_copy(update={"settings": {"enabled": 1}})
    with pytest.raises(BatchPreflightError):
        await run_attempt_v3(
            configured(policy=policy),
            environment(Adapter()),
            InMemoryAttemptLogV3(),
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
    policy, log = parse_acceptance_policy(doc), InMemoryAttemptLogV3()
    task = asyncio.create_task(
        run_attempt_v3(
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
        assert result.record.execution_status == ("cancelled" if external_cancel else "failed")
        assert result.acceptance.result.outcome == ("cancelled" if external_cancel else "failed")
        assert result.acceptance.result.verification is None
        verification = [
            e
            for e in result.action_trace.events
            if isinstance(e, FinishedEvent)
            and isinstance(e.details.operation, VerificationOperation)
        ]
        assert len(verification) == 1
        assert verification[0].details.status == ("cancelled" if external_cancel else "error")
        retained = result.acceptance
        release.set()
        await finished.wait()
        await asyncio.sleep(0)  # the shared abandonment callback retrieves the late outcome
        assert result.acceptance is retained and len(log.attempts) == 1
        assert not errors
    finally:
        release.set()
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await finished.wait()
        await asyncio.sleep(0)
        loop.set_exception_handler(previous_handler)


@pytest.mark.parametrize("flag", ["B1", "B2"])
@pytest.mark.parametrize("completion", [None, "", "   "])
async def test_absent_and_present_empty_responses_remain_failed_with_honest_observations(
    flag: str, completion: str | None,
) -> None:
    assessor = Assessor()
    attempt = await run_attempt_v3(
        configured(flag),
        environment(FakeInferenceAdapter([FakeReply(completion_text=completion)])),
        InMemoryAttemptLogV3(), trace_limits=limits(), acceptance=binding(assessor),
    )
    assert attempt.record.execution_status == "failed"
    assert attempt.record.failure_class == "invalid_output"
    assert attempt.record.terminal_outcome is None
    assert attempt.artifacts.raw_output == completion
    assert attempt.acceptance is not None
    if completion is None:
        assert attempt.acceptance.result is None
    else:
        assert attempt.acceptance.result is not None
        assert attempt.acceptance.result.outcome == "rejected"
        assert attempt.acceptance.result.output is None
    assert not assessor.calls
