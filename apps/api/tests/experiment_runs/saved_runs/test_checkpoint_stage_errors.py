"""Saved errors keep the failure type and leave out exception text."""

import logging

import pytest
from pydantic import BaseModel, ValidationError

from incident_platform.contracts.reply_check_codes import ACCEPTANCE_DEPENDENCY_FAILURE
from incident_platform.experiments.runs.batches import (
    _durable_phase,
    durable_rejection_detail,
)
from incident_platform.output.acceptance import ACCEPTANCE_FAILED


def test_durable_value_error_keeps_innermost_fixed_phase_and_stage() -> None:
    original = ValueError("private provider payload")
    with pytest.raises(ValueError) as raised, _durable_phase("run_attempt"):
        with _durable_phase("save_attempt", "verification"):
            raise original
    assert raised.value is original
    assert durable_rejection_detail(raised.value) == {
        "phase": "save_attempt", "attempt_stage": "verification",
    }
    with pytest.raises(ValueError) as raised, _durable_phase("check_saved_result", "private stage"):
        raise ValueError("private run path")
    assert durable_rejection_detail(raised.value) == {"phase": "check_saved_result"}

    class Sample(BaseModel):
        field: int

    with pytest.raises(ValidationError) as raised, _durable_phase("check_saved_result", "verification"):
        Sample.model_validate({})
    assert durable_rejection_detail(raised.value) is None
    assert durable_rejection_detail(ValueError("no internal scope")) is None


async def test_case_supervisor_timeout_does_not_replace_the_model_call_deadline() -> None:
    import asyncio

    from test_inference_port import make_port, make_request
    from test_run_output_source_checks import Recorder, setup
    from workflow_plan_setup import ROOT

    from incident_platform.experiments.commands.campaign_setup import _scoped_template
    from incident_platform.experiments.inputs.comparison_profile import (
        make_responses_defaults_template,
    )
    from incident_platform.inference import FakeInferenceAdapter, FakeReply
    from incident_platform.output.source_output_checks import (
        ObservedAcceptanceBinding,
        assess_observed_output,
    )

    template = make_responses_defaults_template(ROOT, "gpt-6-luna")
    saved_check_settings = _scoped_template(template, case_check=True)
    new_check_settings = _scoped_template(template, case_check=True, built_from_responses_model=True)
    assert saved_check_settings.suite_id != new_check_settings.suite_id
    assert saved_check_settings.common_factors.acceptance.assessor_timeout_ms == 60_000
    assert new_check_settings.common_factors.acceptance.assessor_timeout_ms == 180_000
    assert new_check_settings.common_factors.verifier.timeout_ms == new_check_settings.common_factors.resources.timeout_ms == 60_000
    assert _scoped_template(template, case_check=False, built_from_responses_model=True) == template

    candidate, context, case_sources, _ = setup(raw=False)
    # The test lets result checks take longer than the model call limit
    # but short enough for the assessor's separate time limit.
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
            published.append(call.status)  # Record the status the test received after saving.
            raise TimeoutError

    recorder = Recorder()
    result = await assess_observed_output(
        candidate, context, binding=ObservedAcceptanceBinding(bundle, bundle.assessor, Assessor(), case_sources),
        recorder=recorder,
    )
    assert published == ["timeout"]
    assert result.outcome == ACCEPTANCE_FAILED and recorder.results == [result]


def test_acceptance_progress_uses_only_safe_failure_codes() -> None:
    from incident_platform.experiments.runs.batches import durable_acceptance_detail

    assert durable_acceptance_detail(("assessor", "verifier-call-scope")) == "assessor/verifier-call-scope"
    assert durable_acceptance_detail(("assessor", "private-source-payload")) is None
    assert durable_acceptance_detail(("private-source-payload", "timeout")) is None


@pytest.mark.parametrize("outer_expires", [False, True])
async def test_acceptance_distinguishes_supervisor_from_dependency_timeout(outer_expires: bool) -> None:
    import asyncio

    from test_run_output_source_checks import Recorder, setup

    from incident_platform.output.source_output_checks import (
        AcceptanceFailureKind,
        AcceptanceFailurePhase,
        ObservedAcceptanceBinding,
        assess_observed_output,
        observe_acceptance_failures,
    )

    candidate, context, case_sources, _ = setup(raw=False)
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
            candidate, context, binding=ObservedAcceptanceBinding(bundle, bundle.assessor, Assessor(), case_sources),
            recorder=Recorder(),
        )
    expected = "assessor-supervisor-timeout" if outer_expires else "timeout"
    assert observed == [("assessor", expected)]
    assert result.outcome == ACCEPTANCE_FAILED
    assert result.violations[0].code == ACCEPTANCE_DEPENDENCY_FAILURE
    assert "private-provider-payload" not in result.violations[0].message


def test_verifier_logs_keep_fixed_labels_and_elapsed_time(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from incident_platform.experiments.runs import call_history as calls

    caplog.set_level(logging.DEBUG, logger=calls.__name__)
    ticks = iter((1.0, 1.125))
    monkeypatch.setattr(calls, "perf_counter", lambda: next(ticks))
    with calls._verifier_phase(False, "provider"):
        pass
    assert not caplog.records
    with pytest.raises(TimeoutError, match="private"), calls._verifier_phase(True, "result-publication"):
        raise TimeoutError("private")
    assert caplog.messages == ["verifier_phase_time phase=result-publication elapsed_ms=125.000"]
    assert caplog.records[0].levelno == logging.DEBUG
