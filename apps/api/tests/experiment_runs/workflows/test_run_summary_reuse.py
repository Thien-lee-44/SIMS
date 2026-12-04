"""Operational campaign telemetry never runs providers or archive inspection."""

import asyncio
import json
from argparse import Namespace
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import cast
from unittest.mock import AsyncMock, Mock

import pytest

from incident_platform.contracts.baselines import B1, B2, B3, B4
from incident_platform.contracts.incident_reply import ACCEPTED_RECOMMENDATION
from incident_platform.contracts.source_operations import (
    DIGITAL_TWIN_SOURCE_TOOL,
    SOP_CHECK_TOOL,
    SOP_MISSING_FACTS_TOOL,
)
from incident_platform.evaluation.case_answers import ReviewedExpectedResults
from incident_platform.experiments.commands import campaign_reports, campaign_run, campaign_setup
from incident_platform.experiments.inputs.digital_twin_conditions import (
    DIGITAL_TWIN_OFF,
    DIGITAL_TWIN_ON,
)
from incident_platform.experiments.inputs.settings import ObservedNativePlan
from incident_platform.experiments.storage.archive import ObservedNativeAttempt, observed_usage
from incident_platform.experiments.storage.run_records import (
    RUN_COMPLETED,
    RUN_FAILED,
    RUN_TIMED_OUT,
    RUN_UNRESOLVED,
    STATE_SAVE_UNCONFIRMED,
    STATE_SAVED,
)
from incident_platform.inference.model import (
    CALL_COMPLETED,
    CALL_MEASUREMENTS_MISSING,
    INVALID_ADAPTER_RESPONSE,
    UNREGISTERED_TOOL_REQUEST,
    Measurement,
)
from incident_platform.tracing.errors import INVALID_ARGUMENTS, OPERATION_ERROR, PERMISSION_DENIED


def _config(config_id: str, baseline: str) -> SimpleNamespace:
    return SimpleNamespace(config_id=config_id, configuration=baseline)


def _attempt(
    config_id: str, status: str, *, input_tokens: int | None = None,
    latency: int | None = None, state_commit_status: str = STATE_SAVED,
) -> SimpleNamespace:
    return SimpleNamespace(calls=(), source_receipts=(),
                           acceptance=SimpleNamespace(result=SimpleNamespace(output=object()))
                           if status == RUN_COMPLETED else None, record=SimpleNamespace(
        config_id=config_id,
        run_id=config_id,
        execution_status=status,
        state_commit_status=state_commit_status,
        final_outcome=ACCEPTED_RECOMMENDATION if status == RUN_COMPLETED else None,
        duration_ms=500,
        usage=observed_usage((), ()).model_copy(update={
            "provider_latency_ms": Measurement.reported(latency) if latency is not None else Measurement.unavailable(CALL_MEASUREMENTS_MISSING),
            "input_tokens": Measurement.reported(input_tokens) if input_tokens is not None else Measurement.unavailable(CALL_MEASUREMENTS_MISSING),
            "output_tokens": Measurement.unavailable(CALL_MEASUREMENTS_MISSING),
        }),
    ))


def test_summary_distinguishes_missing_failed_and_valid_cells_from_retry_telemetry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = cast(ObservedNativePlan, SimpleNamespace(configs=(
        _config("reported_smoke", B1), _config("model_timeout", B1), _config("unconfirmed_state", B2),
        _config("missing_state_result", B2), _config("unfinished_role_run", B3), _config("other_workflow", B4),
    )))
    attempts = cast(tuple[ObservedNativeAttempt, ...], (
        _attempt("reported_smoke", RUN_FAILED, input_tokens=5),
        _attempt("reported_smoke", RUN_COMPLETED, input_tokens=10, latency=125),
        _attempt("model_timeout", RUN_TIMED_OUT),
        _attempt("unconfirmed_state", RUN_UNRESOLVED, state_commit_status=STATE_SAVE_UNCONFIRMED),
        _attempt("other_workflow", RUN_COMPLETED, input_tokens=999),
    ))
    answer = ReviewedExpectedResults(MappingProxyType({}), (), "synthetic-review", 0)
    invoked = []

    def score(attempt: ObservedNativeAttempt, supplied: ReviewedExpectedResults) -> SimpleNamespace:
        assert supplied is answer
        invoked.append(attempt.record.config_id)
        return SimpleNamespace(accepted=SimpleNamespace(decision_type_agreement=1.0))

    monkeypatch.setattr(campaign_reports, "score_saved_attempt", score)
    b1, b2, b3 = campaign_reports.summarize_baselines(plan, attempts, unfinished_config_id="unfinished_role_run", reviewed_answers=answer)
    assert invoked == ["reported_smoke"]
    assert (b1["baseline"], b2["baseline"], b3["baseline"]) == (B1, B2, B3)
    assert (b1["planned_cells"], b1["settled_cells"], b1["valid_decision_cells"],
            b1["failed_cells"], b1["missing_cells"]) == (2, 2, 1, 1, 0)
    assert b1["saved_attempts"] == 3
    assert b1["input_tokens"] == {
        "measured_total": 15, "measured_attempts": 2, "saved_attempts": 3,
    }
    assert b1["output_tokens"] == {
        "measured_total": None, "measured_attempts": 0, "saved_attempts": 3,
    }
    assert b1["provider_reported_latency_ms"] == {
        "measured_total": 125, "measured_attempts": 1, "saved_attempts": 3,
    }
    assert b1["attempt_wall_duration_ms"] == {
        "measured_total": 1500, "measured_attempts": 3, "saved_attempts": 3,
    }
    assert b1["decision_type_score"] == {
        "value": 1.0, "correct_cells": 1, "scored_cells": 1, "unscored_valid_cells": 0,
        "rejected_score_inputs": 0, "reviewed_answers_available": True,
    }
    assert b1["full_task_accuracy"] is None
    assert campaign_reports.summarize_baselines(plan, attempts)[0]["decision_type_score"]["value"] is None
    assert (b2["unresolved_cells"], b2["missing_cells"], b2["settled_cells"]) == (1, 1, 0)
    assert (b3["cells_with_unfinished_attempts"], b3["missing_cells"], b3["settled_cells"]) == (1, 0, 0)
    assert [row["missing_cells"] for row in campaign_reports.summarize_baselines(plan)] == [2, 2, 1]


@pytest.mark.parametrize(
    ("show_progress", "case_workers", "close_fails"),
    [(False, 1, False), (True, 2, False), (False, 1, True)],
    ids=["quiet_one_case", "progress_for_overlapping_cases", "close_after_cleanup_error"],
)
async def test_run_report_keeps_request_results_with_their_case(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path,
    show_progress: bool, case_workers: int, close_fails: bool,
) -> None:
    setup = cast(campaign_setup.CampaignSetup, SimpleNamespace(
        template=SimpleNamespace(suite_id="case-summary", common_factors=SimpleNamespace(
            transport=SimpleNamespace(kind="openai_responses"),
        )),
        root=tmp_path, work=tmp_path, directory=tmp_path, b4_test_plan=None,
        plans=tuple(SimpleNamespace(configs=(SimpleNamespace(
            config_id=f"{condition}-b1-1", configuration=B1, dt_condition=condition,
            scenario=SimpleNamespace(scenario_instance_id="sample-room-report", scenario_input_id="sample-input"), repetition_index=1,
        ),)) for condition in (DIGITAL_TWIN_ON, DIGITAL_TWIN_OFF)),
    ))
    answer = ReviewedExpectedResults(MappingProxyType({}), (), "synthetic-review", 0)
    close_error = RuntimeError("could not close installation")
    close = AsyncMock(side_effect=[close_error, None] if close_fails else None)

    async def install(**kwargs: object) -> SimpleNamespace:
        callback = kwargs.get("http_progress")
        assert callable(callback)
        return SimpleNamespace(close=close, http_progress=callback)

    async def run(*, installations, on_result, on_cell_start, on_cell_update,
                  on_attempt_start, on_cell_finish, on_unresolved, workers, **selection):
        assert callable(on_unresolved) and workers == case_workers
        assert selection["requested_condition"] == "both"
        assert set(installations) == {"on", "off"}
        assert callable(on_cell_start)
        assert (on_cell_update is not None) == show_progress
        attempts = []
        off_headers = asyncio.Event()
        statuses = {"on": 200, "off": 202}

        async def execute(condition, settled):
            config = setup.plans[0 if condition == "on" else 1].configs[0]
            on_cell_start(config, settled, 2)
            on_attempt_start(config)
            if on_cell_update is not None:
                on_cell_update(config, campaign_run.CellProgress("reasoning", 1, 0, 0, None))
                await asyncio.sleep(0.001)
            installations[condition].http_progress("openai_responses", None)
            if workers > 1 and condition == "on":
                await off_headers.wait()
            installations[condition].http_progress("openai_responses", statuses[condition])
            if condition == "off":
                off_headers.set()
            attempt = _attempt(config.config_id, RUN_COMPLETED, input_tokens=8)
            attempt.record.dt_condition = condition
            attempt.record.configuration = B1
            attempt.record.repetition_index = 1
            attempt.record.scenario_instance_id = "sample-room-report"
            attempt.record.failure_class = None
            attempt.record.failure_details = None
            attempt.record.run_id = condition + "-attempt-1"
            on_cell_finish(config)
            return config, attempt

        if workers > 1:
            results = await asyncio.gather(execute("on", 0), execute("off", 0))
            for config, attempt in results:
                await on_result(config, attempt)
                attempts.append(attempt)
        else:
            for condition in ("on", "off"):
                config, attempt = await execute(condition, len(attempts))
                await on_result(config, attempt)
                attempts.append(attempt)
        return tuple(attempts)

    scorer = Mock(return_value=SimpleNamespace(accepted=SimpleNamespace(
        decision_type_agreement=1.0,
    )))
    monkeypatch.setattr(campaign_run, "_SLOW_CASE_NOTICE_SECONDS", 0)
    monkeypatch.setattr(campaign_reports, "score_saved_attempt", scorer)
    monkeypatch.setattr(campaign_run, "transport_check", lambda *_: None)
    monkeypatch.setattr(campaign_run, "credential_check", lambda *_, **__: None)
    monkeypatch.setattr(campaign_run, "load_reviewed_answers", lambda *_: answer)
    monkeypatch.setattr(campaign_run, "install_observed_campaign", install)
    monkeypatch.setattr(campaign_run, "run_selected_cases", run)
    report_row = Mock(wraps=campaign_reports.build_case_result)
    monkeypatch.setattr(campaign_run, "build_case_result", report_row)
    arguments = Namespace(progress=show_progress, workers=case_workers)
    if close_fails:
        with pytest.raises(RuntimeError) as raised:
            await campaign_run.run_campaign(setup, arguments)
        assert raised.value is close_error
        assert close.await_count == 2
        return
    report = await campaign_run.run_campaign(setup, arguments)
    assert [call.kwargs["headers_by_request"] for call in report_row.call_args_list] == [(200,), (202,)]
    assert not (tmp_path / "saved_replies").exists()
    output = capsys.readouterr()
    rows = [json.loads(line) for line in output.out.splitlines()]
    if show_progress:
        assert "0/2 settled; elapsed " in output.err and "starting Digital Twin on B1 sample-room-report rep 1" in output.err
        assert "starting Digital Twin off B1 sample-room-report rep 1" in output.err
        assert output.err.count("0/2 settled; elapsed ") == 2
        assert "model settled/reserved: 0/1" in output.err
        assert "Model reply 1 (openai responses), HTTP 200." in output.err
        assert "Model reply 1 (openai responses), HTTP 202." in output.err
        assert output.err.count("at reasoning; still running") == 2
    else:
        assert not output.err
    assert [row["condition"] for row in rows] == ["on", "off"]
    assert all(row["kind"] == "case_result" and row["decision_type_agreement"] == 1 for row in rows)
    assert report["kind"] == "final_summary" and report["status"] == "completed"
    assert scorer.call_count == 2 and close.await_count == 2



def test_run_report_exposes_typed_latest_rejection_without_payload() -> None:
    attempt = _attempt("off-b1", RUN_FAILED)
    record = attempt.record
    record.dt_condition = DIGITAL_TWIN_OFF
    record.configuration = B1
    record.repetition_index = 1
    record.scenario_instance_id = "sample-room-report"
    record.failure_class = "inference_rejected"
    record.failure_details = {"stage": "reasoning", "code": "ORIGINAL_INFERENCE_REJECTED"}
    last = SimpleNamespace(status="rejected", adapter_invoked=True,
        requested_model=SimpleNamespace(provider="openai"),
        error=SimpleNamespace(code=UNREGISTERED_TOOL_REQUEST, provider_code=None, message="sensitive-response-body"),
        completion_text="sensitive-model-content", tool_requests=("sensitive-tool-arguments",))
    attempt.calls = (SimpleNamespace(result=SimpleNamespace(status=CALL_COMPLETED)), SimpleNamespace(result=last))
    row = campaign_reports.build_case_result(attempt, (None, False))
    assert row["inference_rejection"] == {
        "code": UNREGISTERED_TOOL_REQUEST, "stage": "reasoning",
        "recorded_call_count": 2, "adapter_invoked": True,
    }
    assert "sensitive" not in json.dumps(row)
    last.error.code = "sensitive-unknown-code"
    assert campaign_reports.build_case_result(attempt, (None, False))["inference_rejection"]["code"] is None
    last.error.code = INVALID_ADAPTER_RESPONSE
    last.error.provider_code = "incomplete_max_output_tokens"
    rejected = campaign_reports.build_case_result(attempt, (None, False))["inference_rejection"]
    assert rejected["subtype"] == "incomplete_max_output_tokens"
    last.error.provider_code = "sensitive-provider-code"
    row = campaign_reports.build_case_result(attempt, (None, False))
    assert "subtype" not in row["inference_rejection"] and "sensitive" not in json.dumps(row)


def test_final_summary_reports_why_the_decision_is_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    attempt = _attempt("off-b1", RUN_COMPLETED)
    record = attempt.record
    record.dt_condition, record.configuration = DIGITAL_TWIN_OFF, B1
    record.repetition_index, record.scenario_instance_id = 1, "sample-room-report"
    record.failure_class = record.failure_details = None
    record.final_outcome = "human_handoff"
    answer = object()

    def row(selection):
        agreement, rejected, reason = campaign_reports.decision_agreement_detail(attempt, selection)
        final = campaign_reports.build_case_result(attempt, (agreement, rejected), unavailable_reason=reason)
        return tuple(final[key] for key in (
            "decision_type_agreement", "decision_type_score_rejected", "decision_type_score_reason",
        ))

    attempt.acceptance.result.output = None
    assert row(None) == (None, False, "reviewed_answers_unavailable")
    assert row(answer) == (None, False, "no_saved_accepted_output")
    attempt.acceptance.result.output = object()

    scorer = Mock(side_effect=KeyError("private"))
    monkeypatch.setattr(campaign_reports, "score_saved_attempt", scorer)
    assert row(answer) == (None, True, "score_input_rejected")
    scorer.side_effect = None
    scorer.return_value = SimpleNamespace(accepted=SimpleNamespace(
        decision_type_agreement=None, unavailable_reason="private arbitrary value",
    ))
    assert row(answer) == (None, False, "score_unavailable")
    scorer.return_value.accepted.decision_type_agreement = 0.0
    assert row(answer) == (0.0, False, None)


def test_run_source_failure_distinguishes_arguments_from_handler_errors() -> None:
    from incident_platform.experiments.runs.run_selected_cases import _AttemptMemory
    from incident_platform.tools.model import ToolExecution
    from incident_platform.tracing.model import FinishDetails, FinishedEvent, ToolOperation

    attempt = _attempt("off-b1", RUN_FAILED)
    record = attempt.record
    record.dt_condition, record.configuration = DIGITAL_TWIN_OFF, B1
    record.repetition_index, record.scenario_instance_id = 1, "sample-room-report"
    record.failure_class = "inference_rejected"
    record.failure_details = {"stage": "reasoning", "code": "SOURCE_TOOL_FAILED"}
    for status, code, invoked, name in (
        ("rejected", INVALID_ARGUMENTS, False, DIGITAL_TWIN_SOURCE_TOOL),
        ("error", OPERATION_ERROR, True, SOP_CHECK_TOOL),
        ("rejected", PERMISSION_DENIED, False, SOP_MISSING_FACTS_TOOL),
        ("error", "private-code", True, "private-tool"),
    ):
        action_id = "private-action"
        operation = ToolOperation.model_construct(
            tool=SimpleNamespace(name=name), arguments="private-arguments",
        )
        event = FinishedEvent.model_construct(
            action_id=action_id,
            details=FinishDetails.model_construct(status=status, operation=operation),
        )
        attempt.action_trace = SimpleNamespace(events=(event,))
        attempt.tools = (ToolExecution(action_id, status, None, code, invoked),)
        expected = {
            "operation": None if name.startswith("private") else name,
            "status": status,
            "code": None if code.startswith("private") else code,
            "handler_invoked": invoked,
        }
        row = campaign_reports.build_case_result(attempt, (None, False))
        assert row["source_tool_failure"] == expected
        updates = []
        memory = _AttemptMemory.__new__(_AttemptMemory)
        memory._last = None
        memory._routes = []
        memory._update = updates.append
        memory._attempt_progress = SimpleNamespace(
            action_trace=attempt.action_trace,
            execution=SimpleNamespace(tools=attempt.tools, call_prefix=(), acceptance=None),
        )
        memory.notify("reasoning")
        assert updates[0].source_failure == expected
        assert "private" not in json.dumps(row)
