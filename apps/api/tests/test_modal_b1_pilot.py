"""Offline checks for the opt-in Modal B1 DEV8 live profile."""

import json

import pytest
from pydantic import SecretStr

from incident_platform.experiments.modal_b1_dev8 import (
    EXPECTED_CALLS,
    INFERENCE_LIMITS,
    MAX_OUTPUT_TOKENS,
    PROMPT,
    TIMEOUT_MS,
    build_adapter,
    environment_profile,
    live_plan,
)


def test_profile_freezes_all_48_b1_cells_without_retry_or_seed() -> None:
    adapter, settings, model = build_adapter(
        endpoint_url="http://localhost:20128/v1",
        api_key=SecretStr("synthetic-test-key"),
        model_id="cx/gpt-6-luna",
    )
    plan = live_plan("synthetic-batch", model=model, settings=settings)

    assert len(plan.instances) == EXPECTED_CALLS
    assert len({(item.scenario_id, item.evidence_variant) for item in plan.instances}) == 48
    assert plan.seeds == (None,)
    assert plan.declared_seed_support == "unsupported"
    assert plan.common_factors.inference.retry.max_attempts == 1
    assert plan.common_factors.inference.retry.retry_on == ()
    assert plan.common_factors.inference.timeout_ms == TIMEOUT_MS
    assert plan.common_factors.inference.limits == INFERENCE_LIMITS
    assert settings.temperature == 0.0
    assert settings.top_p is None
    assert settings.seed is None
    assert settings.max_output_tokens == MAX_OUTPUT_TOKENS
    assert settings.settings_version == adapter.settings_version(settings)
    assert plan.prompt.prompt_version == "r2"


def test_prompt_r2_declares_typed_unresolved_items() -> None:
    assert '"conflict_id":"conflict-1"' in PROMPT.system_text
    assert '"propositions":["TEXT","TEXT"]' in PROMPT.system_text
    assert '"missing_information_id":"missing-1"' in PROMPT.system_text
    assert '"question":"TEXT","required_by":"TEXT"' in PROMPT.system_text
    assert "Never put a string directly" in PROMPT.system_text


def test_transport_identity_never_contains_credential() -> None:
    secret = "synthetic-secret-must-not-be-retained"
    adapter, settings, _ = build_adapter(
        endpoint_url="http://localhost:20128/v1",
        api_key=SecretStr(secret),
        model_id="cx/gpt-6-luna",
    )

    assert secret not in json.dumps(adapter.transport_identity(settings))


def test_environment_rejects_model_drift(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MODAL_ENDPOINT_URL", "http://localhost:20128/v1")
    monkeypatch.setenv("MODAL_BEARER_TOKEN", "synthetic-secret")
    monkeypatch.setenv("MODAL_MODEL_ID", "different/model")

    with pytest.raises(ValueError, match="frozen profile"):
        environment_profile()
