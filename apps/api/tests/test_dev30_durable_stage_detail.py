"""Durable diagnostics preserve the original exception and never echo its text."""

import pytest
from pydantic import BaseModel, ValidationError

from incident_platform.experiments.observed_campaign_runner import (
    _durable_phase,
    durable_rejection_detail,
)


def test_durable_value_error_keeps_innermost_fixed_phase_and_stage() -> None:
    original = ValueError("private provider payload")
    with pytest.raises(ValueError) as raised, _durable_phase("attempt-execution"):
        with _durable_phase("checkpoint-commit", "verification"):
            raise original
    assert raised.value is original
    assert durable_rejection_detail(raised.value) == {
        "phase": "checkpoint-commit", "attempt_stage": "verification",
    }
    with pytest.raises(ValueError) as raised, _durable_phase("archive-write", "private stage"):
        raise ValueError("private owner path")
    assert durable_rejection_detail(raised.value) == {"phase": "archive-write"}

    class Sample(BaseModel):
        field: int

    with pytest.raises(ValidationError) as raised, _durable_phase("archive-write", "verification"):
        Sample.model_validate({})
    assert durable_rejection_detail(raised.value) is None
    assert durable_rejection_detail(ValueError("no internal scope")) is None


async def test_fresh_pilot_supervisor_does_not_cancel_physical_port_deadline() -> None:
    import asyncio

    from observed_native_fixtures import ROOT
    from test_inference_port import make_port, make_request
    from test_observed_output import Recorder, setup

    from incident_platform.experiments.dev30_cli import _scoped_template
    from incident_platform.experiments.dev30_profile import openai_defaults_template
    from incident_platform.inference import FakeInferenceAdapter, FakeReply
    from incident_platform.output.observed_acceptance import (
        ObservedAcceptanceBinding,
        assess_observed_output,
    )

    template = openai_defaults_template(ROOT, "gpt-6-luna")
    saved_pilot = _scoped_template(template, pilot=True, final_only=False)
    new_pilot = _scoped_template(template, pilot=True, final_only=False, fresh_default_openai=True)
    assert saved_pilot.suite_id != new_pilot.suite_id
    assert saved_pilot.common_factors.acceptance.assessor_timeout_ms == 60_000
    assert new_pilot.common_factors.acceptance.assessor_timeout_ms == 180_000
    assert new_pilot.common_factors.verifier.timeout_ms == new_pilot.common_factors.resources.timeout_ms == 60_000
    assert _scoped_template(template, pilot=False, final_only=False, fresh_default_openai=True) == template

    candidate, context, owner, _ = setup(raw=False)
    # Scaled offline deadlines: overhead longer than the physical call timeout
    # but short enough for the separately bound assessor supervisor.
    bundle = context.bundle.model_copy(update={"assessor_timeout_ms": 180})
    context = context.model_copy(update={"bundle": bundle})
    adapter = FakeInferenceAdapter((FakeReply(hang=True),))
    port = make_port(adapter)
    published = []

    class Assessor:
        async def assess(self, _claims):
            await asyncio.sleep(0.065)
            call = await port.invoke(make_request(timeout_ms=60))
            assert call.status == "timeout" and call.error.code == "TIMEOUT"
            published.append(call.status)  # Synthetic durable acknowledgement boundary.
            raise TimeoutError

    recorder = Recorder()
    result = await assess_observed_output(
        candidate, context, binding=ObservedAcceptanceBinding(bundle, bundle.assessor, Assessor(), owner),
        recorder=recorder,
    )
    assert published == ["timeout"]
    assert result.outcome == "failed" and recorder.results == [result]


def test_durable_acceptance_progress_uses_only_safe_existing_enum(capsys) -> None:
    from dataclasses import replace

    from incident_platform.experiments.dev30_cli import _campaign_progress
    from incident_platform.experiments.observed_campaign_runner import ObservedCampaignProgress

    event = ObservedCampaignProgress(
        kind="acceptance-failure", phase="B1-B3", condition="on", retained_cells=2, planned_cells=9,
        baseline="B3", case_id="synthetic-case",
        acceptance_failure=("assessor", "verifier-call-scope"),
    )
    _campaign_progress(event)
    shown = capsys.readouterr().err
    assert "DT-on B1-B3" in shown
    assert "B3 synthetic-case acceptance failure: assessor/verifier-call-scope" in shown
    _campaign_progress(replace(event, acceptance_failure=("assessor", "private-source-payload")))
    _campaign_progress(replace(event, acceptance_failure=("private-source-payload", "timeout")))
    assert not capsys.readouterr().err


@pytest.mark.parametrize("outer_expires", [False, True])
async def test_acceptance_distinguishes_supervisor_from_dependency_timeout(outer_expires: bool) -> None:
    import asyncio

    from test_observed_output import Recorder, setup

    from incident_platform.output.observed_acceptance import (
        AcceptanceFailureKind,
        AcceptanceFailurePhase,
        ObservedAcceptanceBinding,
        assess_observed_output,
        observe_acceptance_failures,
    )

    candidate, context, owner, _ = setup(raw=False)
    bundle = context.bundle.model_copy(update={"assessor_timeout_ms": 1 if outer_expires else 60_000})
    context = context.model_copy(update={"bundle": bundle})
    observed: list[tuple[AcceptanceFailurePhase, AcceptanceFailureKind]] = []

    class Assessor:
        async def assess(self, _claims: object) -> object:
            if outer_expires:
                await asyncio.Event().wait()
            raise TimeoutError("private-provider-payload")

    with observe_acceptance_failures(lambda phase, reason: observed.append((phase, reason))):
        result = await assess_observed_output(
            candidate, context, binding=ObservedAcceptanceBinding(bundle, bundle.assessor, Assessor(), owner),
            recorder=Recorder(),
        )
    expected = "assessor-supervisor-timeout" if outer_expires else "timeout"
    assert observed == [("assessor", expected)]
    assert result.outcome == "failed"
    assert result.violations[0].code == "ACCEPTANCE_DEPENDENCY_FAILURE"
    assert "private-provider-payload" not in result.violations[0].message


def test_owned_verifier_phase_logs_only_fixed_label_and_monotonic_elapsed(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from incident_platform.experiments import owned_common_calls as calls

    ticks = iter((1.0, 1.125))
    monkeypatch.setattr(calls, "perf_counter", lambda: next(ticks))
    with calls._verifier_phase(False, "provider"):
        pass
    assert not caplog.records
    with pytest.raises(TimeoutError, match="private"), calls._verifier_phase(True, "result-publication"):
        raise TimeoutError("private")
    assert caplog.messages == ["owned_verifier_timing phase=result-publication elapsed_ms=125.000"]
