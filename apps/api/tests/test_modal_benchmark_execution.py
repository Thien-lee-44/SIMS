"""Unsupported current-contract Modal probes through actual owned B1/B2/B3 attempts."""

from dataclasses import replace

import pytest
from modal_benchmark_probe import MOCK_MODEL, ModalProbe, rebind_plan
from neutral_matrix_fixtures import MatrixReplies, matrix
from neutral_role_benchmark_probe import installed as role_environment
from neutral_terminal_probe import installed as state_environment
from test_neutral_benchmark import raw_environment

from incident_platform.evaluation.benchmark_accounting import inspect_benchmark_accounting
from incident_platform.experiments.benchmark_config import ExperimentConfigV6
from incident_platform.experiments.benchmark_config_identity import config_hash_v6, shared_hash_v6
from incident_platform.experiments.benchmark_execution import OwnedBenchmarkProducer
from incident_platform.experiments.benchmark_plan import FrozenBenchmarkPlan
from incident_platform.experiments.shared_dispatch_budget import (
    BudgetedInferenceAdapter,
    DispatchReservations,
    SharedDispatchBudget,
)
from incident_platform.inference import InferenceRequestError
from incident_platform.output import neutral_verifier
from incident_platform.output.common_acceptance import CommonAcceptanceBinding


def installation(arm, plan, adapter, monkeypatch):
    config, = plan.configs
    if arm == "B1":
        environment, _ = raw_environment(config, adapter)
        return environment
    if arm == "B2":
        _, environment, *_ = state_environment(monkeypatch)
        factory = environment.common.state_application

        async def state(context, session, trace):
            application = await factory(context, session, trace)
            previous = application._acceptance
            application._acceptance = CommonAcceptanceBinding(
                config.common_factors.acceptance, config.common_factors.acceptance.assessor,
                previous.assessor, previous.sources,
            )
            return application

        return replace(environment, common=replace(environment.common,
            state_application=state, adapter_factory=lambda: adapter))
    _, environment, *_ = role_environment(monkeypatch)
    return replace(environment, common=replace(environment.common, adapter_factory=lambda: adapter))


def bounded(probe, max_calls):
    budget = SharedDispatchBudget(max_calls=max_calls,
        max_requested_output_tokens=max_calls * probe.settings.max_output_tokens,
        monotonic_deadline=100.0, restored=DispatchReservations(0, 0), monotonic=lambda: 0.0)
    return BudgetedInferenceAdapter(probe, budget), budget


@pytest.mark.parametrize(("arm", "revision_status", "refusal"), [
    ("B1", "unavailable", "actual verifier settings differ from frozen profile"),
    ("B2", "unavailable", "actual verifier settings differ from frozen profile"),
    ("B3", "unavailable", "actual verifier settings differ from frozen profile"),
    ("B1", "provider_managed", "original verifier invocation did not return matching completed content"),
])
async def test_actual_modal_attempt_retains_strict_verifier_refusal_and_restart(
    arm, revision_status, refusal, monkeypatch, tmp_path,
):
    original, source = matrix()
    scripted = MatrixReplies()
    model = MOCK_MODEL.model_copy(update={"revision_status": revision_status})
    probe = ModalProbe(reply_factory=scripted.generate, model=model)
    candidate = rebind_plan(original, probe, batch_id="unsupported-modal-verifier-probe")
    assert len({config.shared_factors_fingerprint.value for config in candidate.configs}) == 1
    config = next(config for config in candidate.configs if config.configuration == arm)
    plan = FrozenBenchmarkPlan(policy_version=candidate.policy_version, configs=(config,))
    adapter, budget = bounded(probe, config.common_factors.resources.max_calls)
    environment = installation(arm, plan, adapter, monkeypatch)
    refusals = []
    original_parser = neutral_verifier.parse_verifier_result

    def observe_refusal(*args, **kwargs):
        try:
            return original_parser(*args, **kwargs)
        except ValueError as error:
            refusals.append(str(error))
            raise

    monkeypatch.setattr(neutral_verifier, "parse_verifier_result", observe_refusal)
    owner = OwnedBenchmarkProducer(plan, environment, authority_directory=tmp_path / "authority",
        bundle_directory=tmp_path / "bundles", owner_id="unsupported-modal-probe-owner")
    completed = await owner.execute()
    attempt, = completed.verified.attempts
    assert attempt.record.execution_status == "failed", attempt.record.failure_details
    assert refusal in refusals
    assert not attempt.terminal_actions
    assert len(probe.requests) == len(probe.wire_requests) == (6 if arm == "B3" else 3)
    assert len(scripted.received) == len(probe.requests)
    verifier = attempt.execution.calls[-1]
    assert verifier.context.role == "verification" and verifier.status == "completed"
    assert verifier.requested_model == model and verifier.resolved_model == MOCK_MODEL
    assert verifier.completion_text and '"schema_id": "neutral_verifier_response"' in verifier.completion_text
    effective = {item.name: item for item in verifier.effective_settings}
    assert effective["temperature"].status == effective["max_output_tokens"].status == "provider_managed"
    assert effective["temperature"].effective is effective["max_output_tokens"].effective is None
    assert all(call.usage.input_tokens.value is None for call in attempt.execution.calls)
    assert attempt.record.usage.input_tokens.value is None
    assert attempt.record.usage.provider_cost.amount is None
    assert attempt.record.usage.llm_calls.value == len(probe.requests)
    assert budget.reservations == DispatchReservations(len(probe.requests), 1024 * len(probe.requests))
    accounting = await inspect_benchmark_accounting(completed.directory, expected_plan=plan, source=lambda _: source)
    assert accounting.cells[0].status == "failed"
    assert accounting.cells[0].attempts == (attempt.record,)
    before = len(probe.requests)
    reopened = OwnedBenchmarkProducer(plan, environment, authority_directory=tmp_path / "authority",
        bundle_directory=tmp_path / "bundles", owner_id="unsupported-modal-probe-owner")
    assert (await reopened.inspect()).manifest_sha256 == completed.manifest_sha256
    assert (await reopened.execute()).manifest_sha256 == completed.manifest_sha256
    assert len(probe.requests) == before


async def test_modal_transport_retry_keeps_parent_then_truthful_verifier_refusal(monkeypatch, tmp_path):
    original, _ = matrix()
    scripted = MatrixReplies()
    probe = ModalProbe(reply_factory=scripted.generate, model=MOCK_MODEL, fail_first_request=True)
    candidate = rebind_plan(original, probe, batch_id="unsupported-modal-retry-probe")
    document = candidate.configs[0].model_dump(mode="json")
    document["common_factors"]["inference"]["retry"].update(policy_version="synthetic-retry-once-r1", max_attempts=2, retry_on=["provider_error"])
    config = ExperimentConfigV6.model_validate(document)
    config = ExperimentConfigV6.model_validate(config.model_copy(update={
        "config_hash": config_hash_v6(config), "shared_factors_fingerprint": shared_hash_v6(config)}))
    plan = FrozenBenchmarkPlan(policy_version=candidate.policy_version, configs=(config,))
    adapter, budget = bounded(probe, 2 * config.common_factors.resources.max_calls)
    environment = installation("B1", plan, adapter, monkeypatch)
    owner = OwnedBenchmarkProducer(plan, environment, authority_directory=tmp_path / "authority",
        bundle_directory=tmp_path / "bundles", owner_id="unsupported-modal-retry-owner")
    completed = await owner.execute()
    failed_transport, failed_verification = completed.verified.attempts
    assert failed_transport.record.failure_class == "provider_error"
    assert failed_verification.record.execution_status == "failed"
    assert failed_verification.record.retry_of_run_id == failed_transport.record.run_id
    assert failed_verification.record.run_id != failed_transport.record.run_id
    assert len(probe.requests) == len(probe.wire_requests) == 4
    assert completed.verified.manifest.total_attempt_usage.llm_calls.value == 4
    assert budget.reservations == DispatchReservations(4, 4096)
    assert completed.verified.manifest.total_attempt_usage.input_tokens.value is None
    assert not completed.verified.manifest.missing_or_unexecuted
    assert not failed_transport.terminal_actions and not failed_verification.terminal_actions
    assert (await owner.execute()).manifest_sha256 == completed.manifest_sha256
    assert len(probe.requests) == 4


async def test_matched_arms_share_one_modal_dispatch_budget(monkeypatch, tmp_path):
    original, _ = matrix()
    scripted = MatrixReplies()
    probe = ModalProbe(reply_factory=scripted.generate, model=MOCK_MODEL)
    plan = rebind_plan(original, probe, batch_id="unsupported-modal-matched-matrix")
    adapter, budget = bounded(probe, 12)
    attempts = []
    for config in plan.configs:
        # The retained unit source/store fixture owns one incident. Keep each
        # original owner separate while sharing the actual aggregate admission
        # budget; this is not a combined PostgreSQL matrix claim.
        with monkeypatch.context() as scoped:
            selected = FrozenBenchmarkPlan(policy_version=plan.policy_version, configs=(config,))
            environment = installation(config.configuration, selected, adapter, scoped)
            ids = environment.common.new_id
            environment = replace(environment, common=replace(environment.common,
                new_id=lambda arm=config.configuration, source=ids: arm + "-" + source()))
            directory = tmp_path / config.configuration
            owner = OwnedBenchmarkProducer(selected, environment, authority_directory=directory / "authority",
                bundle_directory=directory / "bundles", owner_id="unsupported-modal-matrix-owner")
            completed = await owner.execute()
            attempts.extend(completed.verified.attempts)
            assert not completed.verified.manifest.missing_or_unexecuted
            before = len(probe.requests)
            assert (await owner.execute()).manifest_sha256 == completed.manifest_sha256
            assert len(probe.requests) == before
    assert [attempt.record.configuration for attempt in attempts] == ["B1", "B2", "B3"]
    assert all(attempt.record.execution_status == "failed" for attempt in attempts)
    assert all(not attempt.terminal_actions for attempt in attempts)
    assert len({attempt.record.run_id for attempt in attempts}) == 3
    assert sum(request.context.role == "verification" for request in probe.requests) == 3
    assert len(probe.requests) == len(probe.wire_requests) == 12
    assert budget.reservations == DispatchReservations(12, 12288)
    assert sum(attempt.record.usage.llm_calls.value for attempt in attempts) == 12
    assert all(attempt.record.usage.input_tokens.value is None for attempt in attempts)
    with pytest.raises(InferenceRequestError):
        adapter.input_size(probe.requests[-1])
    assert len(probe.requests) == 12
