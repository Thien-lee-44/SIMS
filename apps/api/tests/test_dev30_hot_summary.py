"""Operational campaign telemetry never runs providers or archive inspection."""

import asyncio
import json
from argparse import Namespace
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import cast
from unittest.mock import AsyncMock, Mock

import pytest

from incident_platform.evaluation.dev30_gold import Dev30GoldSelection
from incident_platform.experiments import dev30_cli
from incident_platform.experiments.observed_native_archive import ObservedNativeAttempt
from incident_platform.experiments.observed_native_records import ObservedNativePlan


def _config(config_id: str, baseline: str) -> SimpleNamespace:
    return SimpleNamespace(config_id=config_id, configuration=baseline)


def _attempt(
    config_id: str, status: str, *, input_tokens: int | None = None,
    latency: int | None = None, state_commit_status: str = "confirmed_durable",
) -> SimpleNamespace:
    return SimpleNamespace(acceptance=SimpleNamespace(result=SimpleNamespace(output=object()))
                           if status == "completed" else None, record=SimpleNamespace(
        config_id=config_id,
        execution_status=status,
        state_commit_status=state_commit_status,
        terminal_outcome="accepted_recommendation" if status == "completed" else None,
        duration_ms=500,
        usage=SimpleNamespace(
            provider_latency_ms=SimpleNamespace(value=latency),
            input_tokens=SimpleNamespace(value=input_tokens),
            output_tokens=SimpleNamespace(value=None),
        ),
    ))


def test_summary_distinguishes_missing_failed_and_valid_cells_from_retry_telemetry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = cast(ObservedNativePlan, SimpleNamespace(configs=(
        _config("b1-1", "B1"), _config("b1-2", "B1"), _config("b2-1", "B2"),
        _config("b2-2", "B2"), _config("b3-1", "B3"), _config("b4-1", "B4"),
    )))
    attempts = cast(tuple[ObservedNativeAttempt, ...], (
        _attempt("b1-1", "failed", input_tokens=5),
        _attempt("b1-1", "completed", input_tokens=10, latency=125),
        _attempt("b1-2", "timeout"),
        _attempt("b2-1", "unresolved", state_commit_status="unresolved"),
        _attempt("b4-1", "completed", input_tokens=999),
    ))
    gold = Dev30GoldSelection(MappingProxyType({}), (), "synthetic-review", 0)
    invoked = []

    def score(attempt: ObservedNativeAttempt, supplied: Dev30GoldSelection) -> SimpleNamespace:
        assert supplied is gold
        invoked.append(attempt.record.config_id)
        return SimpleNamespace(accepted=SimpleNamespace(pilot_decision_class_agreement=1.0))

    monkeypatch.setattr(dev30_cli, "score_dev30_observed_attempt", score)
    b1, b2, b3 = dev30_cli._b1_b3_summary(plan, attempts, pending_config_id="b3-1", gold=gold)
    assert invoked == ["b1-1"]
    assert (b1["baseline"], b2["baseline"], b3["baseline"]) == ("B1", "B2", "B3")
    assert (b1["planned_cells"], b1["settled_cells"], b1["valid_terminal_cells"],
            b1["failed_cells"], b1["missing_cells"]) == (2, 2, 1, 1, 0)
    assert b1["retained_attempts"] == 3
    assert b1["input_tokens"] == {
        "measured_total": 15, "measured_attempts": 2, "retained_attempts": 3,
    }
    assert b1["output_tokens"] == {
        "measured_total": None, "measured_attempts": 0, "retained_attempts": 3,
    }
    assert b1["provider_reported_latency_ms"] == {
        "measured_total": 125, "measured_attempts": 1, "retained_attempts": 3,
    }
    assert b1["attempt_wall_duration_ms"] == {
        "measured_total": 1500, "measured_attempts": 3, "retained_attempts": 3,
    }
    assert b1["pilot_decision_accuracy"] == {
        "value": 1.0, "correct_cells": 1, "scored_cells": 1, "unscored_valid_cells": 0,
        "rejected_score_inputs": 0, "gold_available": True,
    }
    assert b1["full_task_accuracy"] is None
    assert dev30_cli._b1_b3_summary(plan, attempts)[0]["pilot_decision_accuracy"]["value"] is None
    assert (b2["unresolved_cells"], b2["missing_cells"], b2["settled_cells"]) == (1, 1, 0)
    assert (b3["pending_cells"], b3["missing_cells"], b3["settled_cells"]) == (1, 0, 0)
    assert [row["missing_cells"] for row in dev30_cli._b1_b3_summary(plan)] == [2, 2, 1]


@pytest.mark.parametrize("show_progress", [False, True], ids=["quiet", "stderr-progress"])
async def test_final_only_cli_emits_settled_rows_and_does_not_reinspect(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path,
    show_progress: bool,
) -> None:
    setup = cast(dev30_cli.Setup, SimpleNamespace(
        template=SimpleNamespace(common_factors=SimpleNamespace(
            transport=SimpleNamespace(kind="openai_responses"),
        )),
        root=tmp_path, work=tmp_path, directory=tmp_path,
        plans=tuple(SimpleNamespace(configs=(SimpleNamespace(
            config_id=f"{condition}-b1-1", configuration="B1", dt_condition=condition,
            scenario=SimpleNamespace(scenario_instance_id="case-1"), repetition_index=1,
        ),)) for condition in ("on", "off")),
    ))
    gold = Dev30GoldSelection(MappingProxyType({}), (), "synthetic-review", 0)
    close = AsyncMock()

    async def install(**kwargs: object) -> SimpleNamespace:
        callback = kwargs.get("openai_http_progress")
        assert callable(callback)
        return SimpleNamespace(close=close, http_progress=callback)

    async def run(*, installations, on_final, on_cell_start, on_cell_update):
        assert set(installations) == {"on", "off"}
        assert callable(on_cell_start)
        assert (on_cell_update is not None) == show_progress
        attempts = []
        for condition in ("on", "off"):
            config = setup.plans[0 if condition == "on" else 1].configs[0]
            on_cell_start(config, len(attempts), 2)
            if on_cell_update is not None:
                on_cell_update(config, dev30_cli.CellProgress("reasoning", 1, 0, 0, None))
                await asyncio.sleep(0.001)
            installations[condition].http_progress(None)
            installations[condition].http_progress(200)
            attempt = _attempt(config.config_id, "completed", input_tokens=8)
            attempt.record.dt_condition = condition
            attempt.record.configuration = "B1"
            attempt.record.repetition_index = 1
            attempt.record.scenario_instance_id = "case-1"
            attempt.record.failure_class = None
            attempt.record.failure_details = None
            attempt.record.run_id = condition + "-attempt-1"
            await on_final(config, attempt)
            attempts.append(attempt)
        return tuple(attempts)

    scorer = Mock(return_value=SimpleNamespace(accepted=SimpleNamespace(
        pilot_decision_class_agreement=1.0,
    )))
    monkeypatch.setattr(dev30_cli, "_FINAL_ONLY_SLOW_NOTICE_SECONDS", 0)
    monkeypatch.setattr(dev30_cli, "score_dev30_observed_attempt", scorer)
    monkeypatch.setattr(dev30_cli, "transport_check", lambda *_: None)
    monkeypatch.setattr(dev30_cli, "credential_check", lambda *_, **__: None)
    monkeypatch.setattr(dev30_cli, "_reviewed_gold", lambda *_: gold)
    monkeypatch.setattr(dev30_cli, "install_observed_campaign", install)
    monkeypatch.setattr(dev30_cli, "run_final_only", run)
    report_row = Mock(wraps=dev30_cli._final_only_result)
    monkeypatch.setattr(dev30_cli, "_final_only_result", report_row)
    report = await dev30_cli.operate_final_only(setup, Namespace(progress=show_progress))
    assert [call.kwargs["headers_by_request"] for call in report_row.call_args_list] == [(200,), (200,)]
    assert not (tmp_path / "response-review").exists()
    captured = capsys.readouterr()
    rows = [json.loads(line) for line in captured.out.splitlines()]
    if show_progress:
        assert "0/2 settled; elapsed " in captured.err and "starting DT-on B1 case-1 rep 1" in captured.err
        assert "1/2 settled; elapsed " in captured.err and "starting DT-off B1 case-1 rep 1" in captured.err
        assert "model settled/reserved: 0/1" in captured.err
        assert captured.err.count("OpenAI HTTP 200") == 2
        assert captured.err.count("at reasoning; still running") == 2
    else:
        assert not captured.err
    assert [row["condition"] for row in rows] == ["on", "off"]
    assert all(row["kind"] == "case_result" and row["pilot_decision_agreement"] == 1 for row in rows)
    assert report["kind"] == "final_summary" and report["status"] == "completed"
    assert scorer.call_count == 2 and close.await_count == 2



def test_final_only_report_exposes_typed_latest_rejection_without_payload() -> None:
    attempt = _attempt("off-b1", "failed")
    record = attempt.record
    record.dt_condition = "off"
    record.configuration = "B1"
    record.repetition_index = 1
    record.scenario_instance_id = "case-1"
    record.failure_class = "inference_rejected"
    record.failure_details = {"stage": "reasoning", "code": "ORIGINAL_INFERENCE_REJECTED"}
    last = SimpleNamespace(status="rejected", adapter_invoked=True,
        requested_model=SimpleNamespace(provider="openai"),
        error=SimpleNamespace(code="UNREGISTERED_TOOL_REQUEST", provider_code=None, message="sensitive-response-body"),
        completion_text="sensitive-model-content", tool_requests=("sensitive-tool-arguments",))
    attempt.calls = (SimpleNamespace(result=SimpleNamespace(status="completed")), SimpleNamespace(result=last))
    row = dev30_cli._final_only_result(attempt, (None, False))
    assert row["inference_rejection"] == {
        "code": "UNREGISTERED_TOOL_REQUEST", "stage": "reasoning",
        "recorded_call_count": 2, "adapter_invoked": True,
    }
    assert "sensitive" not in json.dumps(row)
    last.error.code = "sensitive-unknown-code"
    assert dev30_cli._final_only_result(attempt, (None, False))["inference_rejection"]["code"] is None
    last.error.code = "INVALID_ADAPTER_RESPONSE"
    last.error.provider_code = "incomplete_max_output_tokens"
    rejected = dev30_cli._final_only_result(attempt, (None, False))["inference_rejection"]
    assert rejected["subtype"] == "incomplete_max_output_tokens"
    last.error.provider_code = "sensitive-provider-code"
    row = dev30_cli._final_only_result(attempt, (None, False))
    assert "subtype" not in row["inference_rejection"] and "sensitive" not in json.dumps(row)


def test_final_only_reports_safe_pilot_decision_unavailable_reason(monkeypatch: pytest.MonkeyPatch) -> None:
    attempt = _attempt("off-b1", "completed")
    record = attempt.record
    record.dt_condition, record.configuration = "off", "B1"
    record.repetition_index, record.scenario_instance_id = 1, "case-1"
    record.failure_class = record.failure_details = None
    record.terminal_outcome = "human_handoff"
    gold = object()

    def row(selection):
        agreement, rejected, reason = dev30_cli._pilot_agreement_detail(attempt, selection)
        final = dev30_cli._final_only_result(attempt, (agreement, rejected), unavailable_reason=reason)
        return tuple(final[key] for key in (
            "pilot_decision_agreement", "pilot_decision_score_rejected", "pilot_decision_unavailable_reason",
        ))

    attempt.acceptance.result.output = None
    assert row(None) == (None, False, "reviewed_gold_unavailable")
    assert row(gold) == (None, False, "no_retained_accepted_output")
    attempt.acceptance.result.output = object()

    scorer = Mock(side_effect=KeyError("private"))
    monkeypatch.setattr(dev30_cli, "score_dev30_observed_attempt", scorer)
    assert row(gold) == (None, True, "score_input_rejected")
    scorer.side_effect = None
    scorer.return_value = SimpleNamespace(accepted=SimpleNamespace(
        pilot_decision_class_agreement=None, unavailable_reason="private arbitrary value",
    ))
    assert row(gold) == (None, False, "score_unavailable")
    scorer.return_value.accepted.pilot_decision_class_agreement = 0.0
    assert row(gold) == (0.0, False, None)


def test_final_only_source_failure_distinguishes_arguments_from_handler_errors() -> None:
    from incident_platform.experiments.dev30_final_only import _AttemptMemory
    from incident_platform.tools.model import ToolExecution
    from incident_platform.tracing.model import FinishDetails, FinishedEvent, ToolOperation

    attempt = _attempt("off-b1", "failed")
    record = attempt.record
    record.dt_condition, record.configuration = "off", "B1"
    record.repetition_index, record.scenario_instance_id = 1, "case-1"
    record.failure_class = "inference_rejected"
    record.failure_details = {"stage": "reasoning", "code": "SOURCE_TOOL_FAILED"}
    for status, code, invoked, name in (
        ("rejected", "INVALID_ARGUMENTS", False, "source.dt.retrieve"),
        ("error", "OPERATION_ERROR", True, "source.sop.evaluate"),
        ("rejected", "PERMISSION_DENIED", False, "source.sop.missing"),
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
        row = dev30_cli._final_only_result(attempt, (None, False))
        assert row["source_tool_failure"] == expected
        updates = []
        memory = _AttemptMemory.__new__(_AttemptMemory)
        memory._last = None
        memory._update = updates.append
        memory._pending = SimpleNamespace(
            action_trace=attempt.action_trace,
            execution=SimpleNamespace(tools=attempt.tools, call_prefix=(), acceptance=None),
        )
        memory.notify("reasoning")
        assert updates[0].source_failure == expected
        assert "private" not in json.dumps(row)
