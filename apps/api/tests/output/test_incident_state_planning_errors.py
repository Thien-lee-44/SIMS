"""Check that B2 saves invalid output before verification or later role records."""

import json
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import cast
from unittest.mock import AsyncMock

import pytest
from test_inference_port import make_port, make_request
from test_run_output_source_checks import setup
from workflow_plan_setup import ROOT

from incident_platform.contracts.baselines import B2
from incident_platform.contracts.reply_check_codes import MODEL_ROLE_RESPONSE_INVALID
from incident_platform.experiments.commands.campaign_reports import build_case_result
from incident_platform.experiments.inputs import build_plan as planner
from incident_platform.experiments.inputs.comparison_profile import make_responses_defaults_template
from incident_platform.experiments.inputs.paired_plan import ReservedAttempt
from incident_platform.experiments.runs import run_case as observed_attempt_runner
from incident_platform.experiments.runs.case_workflow import choose_case_workflow
from incident_platform.experiments.runs.run_case import _CaseRun, run_observed_attempt
from incident_platform.experiments.runs.run_dependencies import ObservedAttemptEnvironment
from incident_platform.experiments.storage.archive import (
    UnfinishedCaseAttempt,
    observed_usage,
)
from incident_platform.experiments.storage.run_records import RUN_FAILED
from incident_platform.inference import FakeInferenceAdapter, FakeReply
from incident_platform.inference.model import CALL_COMPLETED
from incident_platform.output.output_with_source_findings import parse_observed_output


async def test_invalid_plan_reports_the_missing_field_without_saving_a_plan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = planner.load_comparison_cases(ROOT)[0]
    monkeypatch.setattr(planner, "load_comparison_cases", lambda _root: (case,))
    pair = planner.build_observed_plans(ROOT, make_responses_defaults_template(ROOT, "gpt-6-luna"))
    config = next(cfg for cfg in pair[0].configs if cfg.configuration == B2)
    candidate, context, _, _ = setup(raw=False)
    # Use a valid output with only the assessment removed.
    document = parse_observed_output(candidate).model_dump(mode="json")
    document.pop("assessment")
    request = make_request()
    response = await make_port(FakeInferenceAdapter((FakeReply(completion_text=json.dumps(document)),))).invoke(request)
    assert response.status == CALL_COMPLETED

    clock = datetime(2026, 11, 21, tzinfo=UTC)
    unfinished_attempt = UnfinishedCaseAttempt(
        reservation=ReservedAttempt(config_id=config.config_id, run_id=context.run_id, trace_id="b2-action",
                                    retry_of_run_id=None, usage=observed_usage((), ())),
        incident_id=context.incident_id, ingestion_trace_id="b2-ingest", execution_id="b2-role",
        started_at="2026-11-21T00:00:00.000Z", scenario=case.scenario, stage="reserved",
        initial_saved_state_id=None, current_basis=None, execution=None, action_trace=None, ingestion_trace=None,
        inputs={}, role_history_files={}, decision_files={}, completed_attempt=None,
    )
    env = cast(ObservedAttemptEnvironment, SimpleNamespace(
        monotonic=lambda: 0.0, clock=lambda: clock, new_id=lambda: "b2-call", sources_for=lambda *_: None,
        workflow_for=choose_case_workflow,
    ))
    role_store = SimpleNamespace(start_role=AsyncMock(), consume_response=AsyncMock())
    source = SimpleNamespace(
        basis=context.basis, evidence_sources=context.evidence_sources,
        verified_state=AsyncMock(), source_receipts=(),
    )
    calls = SimpleNamespace(prefix=(), invoke=AsyncMock(return_value=response), settled=True, tools=(), saved_inputs={})

    async def installed(case_run: _CaseRun) -> None:
        case_run.sources, case_run.calls, case_run.role_history_store = source, calls, role_store
        case_run.current_basis = context.basis

    monkeypatch.setattr(_CaseRun, "ingest", installed)
    monkeypatch.setattr(_CaseRun, "save_role_history", AsyncMock())
    monkeypatch.setattr(_CaseRun, "refresh_sources", AsyncMock())
    monkeypatch.setattr(observed_attempt_runner, "build_reasoning_request", AsyncMock(return_value=(request, None)))
    verifier = AsyncMock()
    monkeypatch.setattr(_CaseRun, "verify", verifier)

    result = await run_observed_attempt(config, unfinished_attempt, env, publish=AsyncMock())
    assert result.record.execution_status == RUN_FAILED and result.record.failure_class == "invalid_output"
    assert result.record.failure_details == {
        "stage": "reasoning", "code": MODEL_ROLE_RESPONSE_INVALID,
        "planning_rejection": {"reason": "schema_missing_field", "path": "assessment"},
    }
    assert build_case_result(result, (None, False))["planning_rejection"] == {
        "reason": "schema_missing_field", "path": ["assessment"],
    }
    role_store.start_role.assert_awaited_once_with("b2-role", None)
    role_store.consume_response.assert_not_awaited()
    verifier.assert_not_awaited()
