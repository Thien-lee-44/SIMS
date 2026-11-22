"""B2 bad single-agent output settles before any mocked journal write or verifier."""

import json
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import cast
from unittest.mock import AsyncMock

import pytest
from observed_native_fixtures import ROOT
from test_inference_port import make_port, make_request
from test_observed_output import setup

from incident_platform.experiments import observed_attempt_runner
from incident_platform.experiments import observed_native_plan as planner
from incident_platform.experiments.dev30_cli import _final_only_result
from incident_platform.experiments.dev30_profile import openai_defaults_template
from incident_platform.experiments.observed_attempt_runner import _Attempt, run_observed_attempt
from incident_platform.experiments.observed_native_archive import (
    ObservedPendingAttempt,
    observed_usage,
)
from incident_platform.experiments.observed_runtime_types import ObservedAttemptEnvironment
from incident_platform.experiments.paired_plan import ReservedAttempt
from incident_platform.inference import FakeInferenceAdapter, FakeReply
from incident_platform.output.observed_model import parse_observed_output


async def test_b2_invalid_planning_settles_with_redacted_field_and_no_journal_consumption(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = planner.load_dev30_catalog(ROOT)[0]
    monkeypatch.setattr(planner, "load_dev30_catalog", lambda _root: (case,))
    pair = planner.build_observed_plans(ROOT, openai_defaults_template(ROOT, "gpt-6-luna"))
    config = next(cfg for cfg in pair[0].configs if cfg.configuration == "B2")
    candidate, context, _, _ = setup(raw=False)
    # JSON-safe typed structures from the real State fixture, with exactly one missing field.
    document = parse_observed_output(candidate).model_dump(mode="json")
    document.pop("assessment")
    request = make_request()
    response = await make_port(FakeInferenceAdapter((FakeReply(completion_text=json.dumps(document)),))).invoke(request)
    assert response.status == "completed"

    clock = datetime(2026, 11, 21, tzinfo=UTC)
    pending = ObservedPendingAttempt(
        reservation=ReservedAttempt(config_id=config.config_id, run_id=context.run_id, trace_id="b2-action",
                                    retry_of_run_id=None, usage=observed_usage((), ())),
        incident_id=context.incident_id, ingestion_trace_id="b2-ingest", execution_id="b2-role",
        reference_b3_run_id=None, started_at="2026-11-21T00:00:00.000Z", scenario=case.scenario, stage="reserved",
        initial_snapshot_id=None, current_basis=None, execution=None, action_trace=None, ingestion_trace=None,
        inputs={}, journals={}, terminal_artifacts={}, completed_attempt=None,
    )
    env = cast(ObservedAttemptEnvironment, SimpleNamespace(
        monotonic=lambda: 0.0, clock=lambda: clock, new_id=lambda: "b2-call", sources_for=lambda *_: None,
    ))
    journal = SimpleNamespace(start_role=AsyncMock(), consume_response=AsyncMock())
    source = SimpleNamespace(basis=context.basis, verified_state=AsyncMock(), source_receipts=())
    calls = SimpleNamespace(prefix=(), invoke=AsyncMock(return_value=response), settled=True, tools=(), retained_inputs={})

    async def installed(owner: _Attempt) -> None:
        owner.sources, owner.calls, owner.journal = source, calls, journal
        owner.current_basis = context.basis

    monkeypatch.setattr(_Attempt, "ingest", installed)
    monkeypatch.setattr(_Attempt, "capture_journal", AsyncMock())
    monkeypatch.setattr(_Attempt, "refresh_sources", AsyncMock())
    monkeypatch.setattr(observed_attempt_runner, "reasoning_request", AsyncMock(return_value=(request, None)))
    verifier = AsyncMock()
    monkeypatch.setattr(_Attempt, "verify", verifier)

    result = await run_observed_attempt(config, pending, env, publish=AsyncMock())
    assert result.record.execution_status == "failed" and result.record.failure_class == "invalid_output"
    assert result.record.failure_details == {
        "stage": "reasoning", "code": "MODEL_ROLE_RESPONSE_INVALID",
        "planning_rejection": {"reason": "schema_missing_field", "path": "assessment"},
    }
    assert _final_only_result(result, (None, False))["planning_rejection"] == {
        "reason": "schema_missing_field", "path": ["assessment"],
    }
    journal.start_role.assert_awaited_once_with("b2-role", None)
    journal.consume_response.assert_not_awaited()
    verifier.assert_not_awaited()
