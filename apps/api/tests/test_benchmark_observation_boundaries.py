"""Reject cross-record substitutions against one actual retained raw attempt."""

from dataclasses import replace

import pytest
import pytest_asyncio
from test_neutral_benchmark import NeutralEngineeringReplies, raw_environment, selected_config

from incident_platform.experiments.benchmark_artifacts import check_attempt_join
from incident_platform.experiments.benchmark_execution import OwnedBenchmarkProducer
from incident_platform.experiments.benchmark_observations import check_benchmark_observations
from incident_platform.experiments.benchmark_plan import FrozenBenchmarkPlan
from incident_platform.experiments.export import ExportIntegrityError
from incident_platform.inference.model import Measurement
from incident_platform.tracing.model import (
    FinishedEvent,
    LlmOperation,
    StartedEvent,
    TerminalOperation,
    TerminalResult,
    ValidationOperation,
    VerificationOperation,
)


@pytest_asyncio.fixture(scope="module", loop_scope="module")
async def retained(tmp_path_factory):
    root = tmp_path_factory.mktemp("original-benchmark-observations")
    config, _ = selected_config()
    adapter = NeutralEngineeringReplies()
    environment, _ = raw_environment(config, adapter)
    plan = FrozenBenchmarkPlan(policy_version="neutral-owned-matrix-r1", configs=(config,))
    producer = OwnedBenchmarkProducer(plan, environment, authority_directory=root / "authority",
        bundle_directory=root / "bundles", owner_id="boundary-owner")
    outcome = await producer.execute()
    attempt, = outcome.verified.attempts
    assert len(adapter.received) == 3
    return config, attempt, adapter


@pytest.mark.parametrize("field,value", [
    ("config_id", "other-config"), ("run_id", "other-run"), ("trace_id", "other-trace"),
    ("incident_id", "other-incident"), ("adapter_id", "owned-neutral-fixed-roles"),
])
def test_run_identity_cannot_detach_from_original_artifacts(retained, field, value):
    config, attempt, adapter = retained
    changed = replace(attempt, record=attempt.record.model_copy(update={field: value}))
    with pytest.raises(ValueError):
        check_attempt_join(changed, config)
    assert len(adapter.received) == 3


@pytest.mark.parametrize("field,value", [("run_id", "other-run"), ("incident_id", "other-incident")])
def test_recovery_identity_requires_same_original_attempt(retained, field, value):
    config, attempt, _ = retained
    with pytest.raises(ValueError, match="recovery"):
        check_attempt_join(replace(attempt, recovery=attempt.recovery.model_copy(update={field: value})), config)


@pytest.mark.parametrize("change", ["trace-id", "ingestion-scope", "input-inventory", "acceptance-basis", "policy", "hidden-state"])
def test_attempt_companion_joins_are_not_declarations(retained, change):
    config, attempt, _ = retained
    if change == "trace-id":
        changed = replace(attempt, ingestion_trace=attempt.ingestion_trace.model_copy(update={"trace_id": attempt.action_trace.trace_id}))
    elif change == "ingestion-scope":
        changed = replace(attempt, ingestion_trace=attempt.ingestion_trace.model_copy(update={"incident_id": "other"}))
    elif change == "input-inventory":
        changed = replace(attempt, inputs={})
    elif change == "acceptance-basis":
        changed = replace(attempt, record=attempt.record.model_copy(update={"acceptance_basis": None}))
    elif change == "policy":
        acceptance = attempt.execution.acceptance
        context = acceptance.context.model_copy(update={"bundle": acceptance.context.bundle.model_copy(update={"assessor_timeout_ms": acceptance.context.bundle.assessor_timeout_ms + 1})})
        changed = replace(attempt, execution=attempt.execution.model_copy(update={"acceptance": acceptance.model_copy(update={"context": context})}))
    else:
        changed = replace(attempt, recovery=attempt.recovery.model_copy(update={"initial_snapshot_id": "hidden"}))
    with pytest.raises(ValueError):
        check_attempt_join(changed, config)


@pytest.mark.parametrize("change", ["usage", "scenario", "incident", "model", "settings", "timeout", "raw-state", "prompt", "limits", "retry", "input-bytes", "input-extra", "candidate-bytes"])
def test_physical_inventory_matches_actual_effective_resources(retained, change):
    config, attempt, _ = retained
    changed = attempt
    if change == "usage":
        changed = replace(attempt, record=attempt.record.model_copy(update={"usage": attempt.record.usage.model_copy(update={"llm_calls": Measurement.reported(99)})}))
    elif change in {"scenario", "incident"}:
        changed = replace(attempt, record=attempt.record.model_copy(update={"scenario_id" if change == "scenario" else "incident_id": "other"}))
    elif change in {"model", "settings", "timeout", "raw-state", "prompt"}:
        capture = attempt.execution.call_prefix[0]
        request = capture.request
        if change == "model":
            request = request.model_copy(update={"model": request.model.model_copy(update={"model_id": "other"})})
        elif change == "settings":
            request = request.model_copy(update={"settings": request.settings.model_copy(update={"seed": 999})})
        elif change == "timeout":
            request = request.model_copy(update={"timeout_ms": request.timeout_ms + 1})
        elif change == "raw-state":
            request = request.model_copy(update={"context": request.context.model_copy(update={"state_version": 1})})
        else:
            request = request.model_copy(update={"prompt": request.prompt.model_copy(update={"prompt_id": "other"})})
        changed = replace(attempt, execution=attempt.execution.model_copy(update={"call_prefix": (capture.model_copy(update={"request": request}), *attempt.execution.call_prefix[1:])}))
    elif change in {"limits", "retry"}:
        edits = {"retry_of_run_id": "other"} if change == "retry" else {"limits": attempt.action_trace.limits.model_copy(update={"max_events": 1})}
        changed = replace(attempt, action_trace=attempt.action_trace.model_copy(update=edits))
    else:
        inputs = dict(attempt.inputs)
        if change == "input-extra":
            inputs["unknown:structured_output"] = b"{}"
        elif change == "candidate-bytes":
            key = next(key for key in inputs if key.endswith(":structured_output"))
            inputs[key] = b"{}"
        else:
            key = next(key for key in inputs if key.endswith(":inference_request"))
            inputs[key] = b"{}"
        changed = replace(attempt, inputs=inputs)
    with pytest.raises(ExportIntegrityError):
        check_benchmark_observations(config, changed)


@pytest.mark.parametrize("change", ["missing-start", "actor", "parent", "finish", "tool-id", "handler"])
def test_trace_original_call_and_tool_observations_cannot_disagree(retained, change):
    config, attempt, _ = retained
    events = list(attempt.action_trace.events)
    index = next(i for i, event in enumerate(events) if isinstance(event, StartedEvent) and isinstance(event.details.operation, LlmOperation))
    start = events[index]
    changed = attempt
    if change == "missing-start":
        events.pop(index)
    elif change == "actor":
        events[index] = start.model_copy(update={"actor": start.actor.model_copy(update={"agent_id": "other"})})
    elif change == "parent":
        events[index] = start.model_copy(update={"parent_action_id": "other"})
    elif change == "finish":
        end_index = next(i for i, event in enumerate(events) if isinstance(event, FinishedEvent) and event.action_id == start.action_id)
        end = events[end_index]
        events[end_index] = end.model_copy(update={"details": end.details.model_copy(update={"status": "error"})})
    else:
        tool = attempt.execution.tools[0]
        edits = {"action_id": "other"} if change == "tool-id" else {"handler_invoked": not tool.handler_invoked}
        changed = replace(attempt, execution=attempt.execution.model_copy(update={"tools": (tool.model_copy(update=edits),)}))
    changed = replace(changed, action_trace=attempt.action_trace.model_copy(update={"events": tuple(events)}))
    with pytest.raises(ExportIntegrityError):
        check_benchmark_observations(config, changed)


@pytest.mark.parametrize(
    "change",
    ["missing-validation", "verifier-version", "missing-terminal-finish", "terminal-status"],
)
def test_acceptance_actions_reconcile_to_original_owner_records(retained, change):
    config, attempt, _ = retained
    events = list(attempt.action_trace.events)
    if change == "missing-validation":
        events = [
            event
            for event in events
            if not isinstance(event.details.operation, ValidationOperation)
        ]
    elif change == "verifier-version":
        index = next(
            i
            for i, event in enumerate(events)
            if isinstance(event, StartedEvent)
            and isinstance(event.details.operation, VerificationOperation)
        )
        event = events[index]
        operation = event.details.operation.model_copy(
            update={"verifier_version": "different-version"}
        )
        events[index] = event.model_copy(
            update={"details": event.details.model_copy(update={"operation": operation})}
        )
    else:
        index = next(
            i
            for i, event in enumerate(events)
            if isinstance(event, FinishedEvent)
            and isinstance(event.details.operation, TerminalOperation)
        )
        if change == "missing-terminal-finish":
            events.pop(index)
        else:
            event = events[index]
            result = event.details.result
            assert isinstance(result, TerminalResult)
            result = result.model_copy(update={"terminal_status": "final_recommendation"})
            events[index] = event.model_copy(
                update={"details": event.details.model_copy(update={"result": result})}
            )
    changed = replace(
        attempt,
        action_trace=attempt.action_trace.model_copy(update={"events": tuple(events)}),
    )
    with pytest.raises(ExportIntegrityError):
        check_benchmark_observations(config, changed)


def test_interrupted_acceptance_prefix_keeps_original_observation(retained):
    from incident_platform.experiments.benchmark_observations import (
        _check_acceptance_observations,
    )

    _config, attempt, _adapter = retained
    interrupted = tuple(
        event for event in attempt.action_trace.events
        if not isinstance(event.details.operation, TerminalOperation)
    )
    _check_acceptance_observations(
        attempt.execution, interrupted, completed=False
    )
    with pytest.raises(ExportIntegrityError, match="acceptance action inventory"):
        _check_acceptance_observations(
            attempt.execution, interrupted, completed=True
        )


def test_interrupted_acceptance_cannot_omit_retained_verification_trace(retained):
    from incident_platform.experiments.benchmark_observations import (
        _check_acceptance_observations,
    )

    _config, attempt, _adapter = retained
    assert attempt.execution.acceptance is not None
    assert attempt.execution.acceptance.result.verification is not None
    # An interrupted attempt may legitimately lack terminal capture, but its
    # existing verifier judgment must still have its original action pair.
    interrupted = tuple(
        event for event in attempt.action_trace.events
        if not isinstance(event.details.operation, TerminalOperation)
    )
    _check_acceptance_observations(
        attempt.execution, interrupted, completed=False
    )
    without_verification = tuple(
        event for event in interrupted
        if not isinstance(event.details.operation, VerificationOperation)
    )
    with pytest.raises(ExportIntegrityError, match="verification requires"):
        _check_acceptance_observations(
            attempt.execution, without_verification, completed=False
        )


def test_post_verification_source_rejection_preserves_validation_and_verification(retained):
    from incident_platform.contracts.errors import ContractViolation
    from incident_platform.experiments.benchmark_observations import (
        _check_acceptance_observations,
    )
    from incident_platform.experiments.common_acceptance_record import (
        common_acceptance_record,
    )

    _config, attempt, _adapter = retained
    acceptance = attempt.execution.acceptance
    assert acceptance is not None and acceptance.result.verification is not None
    # The first deterministic validation and the independent semantic verifier
    # have finished, but the source may drift during post-assessment revalidation.
    post_verification_rejection = replace(
        acceptance.result.restored(),
        outcome="rejected",
        output=None,
        violations=(
            ContractViolation(
                "ASSESSMENT_SOURCE_DRIFT", (),
                "source material changed during independent assessment",
            ),
        ),
    )
    rejected = common_acceptance_record(
        acceptance.context, post_verification_rejection
    )
    execution = attempt.execution.model_copy(update={"acceptance": rejected})
    no_terminal = tuple(
        event for event in attempt.action_trace.events
        if not isinstance(event.details.operation, TerminalOperation)
    )
    _check_acceptance_observations(execution, no_terminal, completed=False)

    # A retained verifier result still requires its original action pair.
    without_verifier = tuple(
        event for event in no_terminal
        if not isinstance(event.details.operation, VerificationOperation)
    )
    with pytest.raises(ExportIntegrityError, match="verification requires"):
        _check_acceptance_observations(
            execution, without_verifier, completed=False
        )


def test_interrupted_acceptance_requires_finished_validation_when_verified(retained):
    from incident_platform.experiments.benchmark_observations import (
        _check_acceptance_observations,
    )

    _config, attempt, _adapter = retained
    assert attempt.execution.acceptance is not None
    assert attempt.execution.acceptance.result.verification is not None
    interrupted = tuple(
        event for event in attempt.action_trace.events
        if not isinstance(event.details.operation, TerminalOperation)
    )
    missing_validation_finish = tuple(
        event for event in interrupted
        if not (
            isinstance(event, FinishedEvent)
            and isinstance(event.details.operation, ValidationOperation)
        )
    )
    with pytest.raises(ExportIntegrityError, match="validation trace differs"):
        _check_acceptance_observations(
            attempt.execution, missing_validation_finish, completed=False
        )


def test_acceptance_trace_requires_original_raw_planning_basis(retained):
    from incident_platform.tracing.model import AvailableInput, InputRef, RawEvidenceBasis

    config, attempt, _adapter = retained
    wrong_basis = RawEvidenceBasis(
        kind="raw_evidence",
        state_version=None,
        input=AvailableInput(
            status="available",
            reference=InputRef(input_id="foreign-planner", representation="inference_request"),
        ),
    )
    events = tuple(
        event.model_copy(update={"basis": wrong_basis})
        if isinstance(
            event.details.operation,
            ValidationOperation | VerificationOperation | TerminalOperation,
        )
        else event
        for event in attempt.action_trace.events
    )
    changed = replace(
        attempt, action_trace=attempt.action_trace.model_copy(update={"events": events})
    )
    with pytest.raises(ExportIntegrityError):
        check_benchmark_observations(config, changed)


def test_fixed_role_acceptance_is_reconciled_by_owned_journal_not_trace(retained):
    from types import SimpleNamespace

    from incident_platform.experiments.benchmark_observations import (
        _check_acceptance_observations,
    )

    _config, attempt, _adapter = retained
    # B3 acceptance lives in its replayed owner journal, unlike the B1/B2 hooks.
    execution = SimpleNamespace(
        role_execution=object(), acceptance=attempt.execution.acceptance
    )
    _check_acceptance_observations(execution, (), completed=True)
    synthetic = tuple(
        event for event in attempt.action_trace.events
        if isinstance(
            event.details.operation,
            ValidationOperation | VerificationOperation | TerminalOperation,
        )
    )
    with pytest.raises(ExportIntegrityError, match="synthetic acceptance trace"):
        _check_acceptance_observations(execution, synthetic, completed=True)


@pytest.mark.parametrize("change", ["duplicate-call", "cross-run", "unknown-prefix", "duplicate-scope", "unknown-scope", "missing-planner", "verifier-order", "verifier-role", "no-candidate", "no-planner", "no-tail-result", "neutral-prompt", "neutral-instructions", "neutral-context", "neutral-judgment", "prefix-count", "handler-count", "raw-payload", "mapped-output"])
def test_original_execution_lineage_rejects_detached_native_or_verifier_observations(retained, change):
    import json

    _config, attempt, _ = retained
    original = attempt.execution
    calls = list(original.call_prefix)
    edits = {}
    if change == "duplicate-call":
        calls.insert(0, calls[0])
    elif change == "cross-run":
        call = calls[0]
        calls[0] = call.model_copy(update={"request": call.request.model_copy(update={"context": call.request.context.model_copy(update={"run_id": "other"})})})
    elif change == "unknown-prefix":
        calls[0] = calls[0].model_copy(update={"result": None})
    elif change == "duplicate-scope":
        edits["payload_scopes"] = (*original.payload_scopes, original.payload_scopes[0])
    elif change == "unknown-scope":
        edits["payload_scopes"] = (original.payload_scopes[0].model_copy(update={"call_id": "other"}), *original.payload_scopes[1:])
    elif change == "missing-planner":
        edits["planning_call_id"] = "absent"
    elif change == "verifier-order":
        edits["verifier_call_id"] = original.planning_call_id
    elif change == "verifier-role":
        tail = calls[-1]
        calls[-1] = tail.model_copy(update={"request": tail.request.model_copy(update={"context": tail.request.context.model_copy(update={"role": "planning"})})})
    elif change == "no-candidate":
        edits["candidate"] = None
    elif change == "no-planner":
        edits["planning_call_id"] = None
    elif change == "no-tail-result":
        calls[-1] = calls[-1].model_copy(update={"result": None})
    elif change in {"neutral-prompt", "neutral-instructions", "neutral-context"}:
        tail = calls[-1]
        request = tail.request
        if change == "neutral-prompt":
            request = request.model_copy(update={"prompt": request.prompt.model_copy(update={"prompt_version": "other"})})
        else:
            messages = list(request.messages)
            if change == "neutral-instructions":
                messages[0] = messages[0].model_copy(update={"content": "Different verifier instructions"})
            else:
                value = json.loads(messages[1].content)
                value["context"]["counts"]["agent_call_count"] += 1
                messages[1] = messages[1].model_copy(update={"content": json.dumps(value)})
            request = request.model_copy(update={"messages": tuple(messages)})
        calls[-1] = tail.model_copy(update={"request": request})
    elif change == "neutral-judgment":
        tail = calls[-1]
        value = json.loads(tail.result.completion_text)
        value["judgments"][0]["status"] = "unsupported"
        calls[-1] = tail.model_copy(update={"result": tail.result.model_copy(update={"completion_text": json.dumps(value)})})
    elif change == "prefix-count":
        acceptance = original.acceptance
        ctx = acceptance.context
        edits["acceptance"] = acceptance.model_copy(update={"context": ctx.model_copy(update={"counts": ctx.counts.model_copy(update={"agent_call_count": 99})})})
    elif change == "handler-count":
        edits["tools"] = (original.tools[0].model_copy(update={"handler_invoked": False}),)
    elif change == "raw-payload":
        changed_payload = json.loads(original.payload_adaptation.raw_payload)
        changed_payload["assessment"]["summary"] = "Different original payload"
        edits["payload_adaptation"] = original.payload_adaptation.model_copy(update={"raw_payload": json.dumps(changed_payload)})
    else:
        edits["payload_adaptation"] = original.payload_adaptation.model_copy(update={"output": original.candidate.model_copy(update={"recommended_decision": "information_required"})})
    edits["call_prefix"] = tuple(calls)
    with pytest.raises(ValueError):
        type(original).model_validate(original.model_copy(update=edits))


@pytest.mark.parametrize("change", ["unknown-config", "duplicate-run", "pending-collision", "pending-wrong-retry", "pending-unknown-config"])
def test_matrix_inventory_preserves_original_attempt_and_retry_denominators(retained, change):
    from incident_platform.experiments.benchmark_archive import check_inventory
    from incident_platform.experiments.benchmark_plan import PendingBenchmarkAttempt
    from incident_platform.experiments.paired_execution import _unknown_usage
    from incident_platform.experiments.paired_plan import ReservedAttempt

    config, attempt, _ = retained
    plan = FrozenBenchmarkPlan(policy_version="neutral-owned-matrix-r1", configs=(config,))
    attempts, pending = (attempt,), None
    if change == "unknown-config":
        attempts = (replace(attempt, record=attempt.record.model_copy(update={"config_id": "other"})),)
    elif change == "duplicate-run":
        attempts = (attempt, attempt)
    else:
        pending = PendingBenchmarkAttempt(reservation=ReservedAttempt(
            run_id=attempt.record.run_id if change == "pending-collision" else "new-run",
            trace_id="new-trace", config_id="other" if change == "pending-unknown-config" else config.config_id,
            retry_of_run_id=None, usage=_unknown_usage()), execution=None, action_trace=None,
            ingestion_trace=None, recovery=None, inputs={}, terminal_actions=())
    with pytest.raises(ExportIntegrityError):
        check_inventory(plan, attempts, pending)


async def test_structural_archive_requires_installed_exact_plan_and_source_without_dispatch(retained, tmp_path):
    from incident_platform.experiments.benchmark_archive import inspect_benchmark, write_benchmark
    from incident_platform.experiments.benchmark_config import ExperimentConfigV6
    from incident_platform.experiments.benchmark_config_identity import (
        config_hash_v6,
        shared_hash_v6,
    )

    config, attempt, adapter = retained
    plan = FrozenBenchmarkPlan(policy_version="neutral-owned-matrix-r1", configs=(config,))
    source = lambda _: attempt.planned_scenario
    await write_benchmark(tmp_path / "structural-copy", plan=plan, attempts=(attempt,), source=source,
        export_id="structural-copy", created_at="2026-01-01T00:00:00.000000Z")
    document = config.model_dump(mode="json")
    document["common_factors"]["inference"]["retry"]["max_attempts"] += 1
    changed = ExperimentConfigV6.model_validate(document)
    changed = ExperimentConfigV6.model_validate(changed.model_copy(update={"config_hash": config_hash_v6(changed), "shared_factors_fingerprint": shared_hash_v6(changed)}))
    other_plan = FrozenBenchmarkPlan(policy_version="neutral-owned-matrix-r1", configs=(changed,))
    with pytest.raises(ExportIntegrityError, match="plan"):
        await inspect_benchmark(tmp_path / "structural-copy", source=source, expected_plan=other_plan)
    with pytest.raises(ExportIntegrityError, match="source"):
        await inspect_benchmark(tmp_path / "structural-copy", source=lambda _: attempt.planned_scenario.model_copy(update={"scenario_id": "other"}), expected_plan=plan)
    (tmp_path / "absent").mkdir()
    with pytest.raises(ExportIntegrityError, match="unavailable"):
        await inspect_benchmark(tmp_path / "absent", source=source, expected_plan=plan)
    assert len(adapter.received) == 3


@pytest.mark.parametrize("change", ["duplicate-call", "wrong-run", "unknown-prefix", "duplicate-scope", "foreign-scope",
    "missing-planner-scope", "early-verifier", "verifier-role", "verifier-tools", "missing-candidate", "acceptance-run",
    "missing-verifier", "unobserved-verifier", "verifier-prompt", "verifier-instructions", "missing-mapping-planner",
    "mapping-bytes", "mapping-output", "role-header-absent"])
def test_execution2_keeps_original_call_and_semantic_ownership_joins(retained, change):
    from incident_platform.experiments.common_verified_execution import CommonExecutionRecordV2
    _config, attempt, _ = retained
    original = attempt.execution
    changes = {}
    first, last = original.call_prefix[0], original.call_prefix[-1]
    if change == "duplicate-call":
        changes["call_prefix"] = (*original.call_prefix, last)
    elif change == "wrong-run":
        changes["run_id"] = "different-run"
    elif change == "unknown-prefix":
        changes["call_prefix"] = (first.model_copy(update={"result": None}), *original.call_prefix[1:])
    elif change == "duplicate-scope":
        changes["payload_scopes"] = (*original.payload_scopes, original.payload_scopes[0])
    elif change == "foreign-scope":
        changes["payload_scopes"] = (original.payload_scopes[0].model_copy(update={"call_id": "foreign"}), *original.payload_scopes[1:])
    elif change == "missing-planner-scope":
        changes["payload_scopes"] = tuple(value for value in original.payload_scopes if value.call_id != original.planning_call_id)
    elif change == "early-verifier":
        changes["verifier_call_id"] = first.request.call_id
    elif change in {"verifier-role", "verifier-tools", "verifier-prompt", "verifier-instructions"}:
        request = last.request
        if change == "verifier-role":
            request = request.model_copy(update={"context": request.context.model_copy(update={"role": "planning"})})
        elif change == "verifier-tools":
            request = request.model_copy(update={"allowed_tools": first.request.allowed_tools})
        elif change == "verifier-prompt":
            request = request.model_copy(update={"prompt": first.request.prompt})
        else:
            request = request.model_copy(update={"messages": (request.messages[0].model_copy(update={"content": "different instructions"}), request.messages[1])})
        changes["call_prefix"] = (*original.call_prefix[:-1], last.model_copy(update={"request": request}))
    elif change == "missing-candidate":
        changes["candidate"] = None
    elif change == "acceptance-run":
        changes["acceptance"] = original.acceptance.model_copy(update={"run_id": "different-run"})
    elif change == "missing-verifier":
        changes["verifier_call_id"] = None
    elif change == "unobserved-verifier":
        changes["call_prefix"] = (*original.call_prefix[:-1], last.model_copy(update={"result": None}))
    elif change == "missing-mapping-planner":
        changes.update(planning_call_id=None, acceptance=None)
    elif change == "mapping-bytes":
        changes["payload_adaptation"] = original.payload_adaptation.model_copy(update={"raw_payload": original.payload_adaptation.raw_payload + " "})
    elif change == "mapping-output":
        changes["payload_adaptation"] = original.payload_adaptation.model_copy(update={"output": None})
    else:
        changes["adapter_id"] = "owned-neutral-fixed-roles"
    with pytest.raises(ValueError):
        CommonExecutionRecordV2.model_validate(original.model_copy(update=changes))
